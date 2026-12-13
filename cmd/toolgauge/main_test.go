package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const suite = "../../examples/github-issues/suite.yaml"
const vague = "../../examples/github-issues/descriptions-vague.yaml"

func cli(t *testing.T, args ...string) (int, string) {
	t.Helper()
	var out, errOut strings.Builder
	code := run(context.Background(), args, &out, &errOut)
	return code, out.String() + errOut.String()
}

// TestEndToEnd is the demo from the README: a baseline, a rerun with another
// seed that must not be flagged, and a run with vague descriptions that must.
func TestEndToEnd(t *testing.T) {
	dir := t.TempDir()
	base, rerun, bad := filepath.Join(dir, "base.json"), filepath.Join(dir, "rerun.json"), filepath.Join(dir, "bad.json")

	if code, out := cli(t, "validate", suite); code != exitOK {
		t.Fatalf("validate: %d\n%s", code, out)
	}
	if code, out := cli(t, "run", "--out", base, suite); code != exitOK {
		t.Fatalf("run: %d\n%s", code, out)
	}
	if code, out := cli(t, "run", "--seed", "7", "--out", rerun, suite); code != exitOK {
		t.Fatalf("rerun: %d\n%s", code, out)
	}
	if code, out := cli(t, "run", "--descriptions", vague, "--out", bad, suite); code != exitOK {
		t.Fatalf("vague run: %d\n%s", code, out)
	}
	if code, out := cli(t, "compare", base, rerun); code != exitOK {
		t.Errorf("rerun with another seed should not be a regression:\n%s", out)
	}
	code, out := cli(t, "compare", base, bad)
	if code != exitRegression || !strings.Contains(out, "REGRESSED") {
		t.Errorf("vague descriptions should be a regression, got %d:\n%s", code, out)
	}
	if !strings.Contains(out, "tool definitions or system prompt differ") {
		t.Errorf("compare should note that descriptions changed:\n%s", out)
	}
}

func TestUsageErrors(t *testing.T) {
	for _, args := range [][]string{
		{},
		{"bogus"},
		{"run"},
		{"run", "--provider", "nope", suite},
		{"run", "--runs", "0", suite},
		{"run", "--retries", "-1", suite},
		{"run", "--concurrency", "-2", suite},
		{"compare", "only-one.json"},
		{"validate", "missing.yaml"},
	} {
		if code, _ := cli(t, args...); code != exitError {
			t.Errorf("%v: got exit %d, want %d", args, code, exitError)
		}
	}
}

const variants = "../../examples/github-issues/variants.yaml"

// TestTuneEndToEnd runs the example variants on the mock provider: the
// "concise" wording loses clearly on both sides of the split, and the
// result is saved as JSON.
func TestTuneEndToEnd(t *testing.T) {
	out := filepath.Join(t.TempDir(), "tune.json")
	code, text := cli(t, "tune", "--variants", variants, "--runs", "10", "--out", out, suite)
	if code != exitOK {
		t.Fatalf("tune: %d\n%s", code, text)
	}
	for _, want := range []string{"for ranking", "held out", "baseline", "concise", "with-synonyms", "with-examples", "worse"} {
		if !strings.Contains(text, want) {
			t.Errorf("output missing %q:\n%s", want, text)
		}
	}
	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var saved struct {
		Split    struct{ Train, Holdout []string }
		Analysis struct {
			Rows           []struct{ Variant struct{ Name string } }
			Recommendation string
		}
	}
	if err := json.Unmarshal(data, &saved); err != nil {
		t.Fatal(err)
	}
	if len(saved.Analysis.Rows) != 4 || saved.Analysis.Rows[0].Variant.Name != "baseline" ||
		len(saved.Split.Holdout) == 0 || saved.Analysis.Recommendation == "" {
		t.Errorf("saved result incomplete: %+v", saved)
	}
	// Same seed, same answer.
	_, first := cli(t, "tune", "--variants", variants, "--runs", "10", suite)
	_, second := cli(t, "tune", "--variants", variants, "--runs", "10", suite)
	if first != second {
		t.Errorf("same seed gave different output:\n%s\n---\n%s", first, second)
	}
}

func TestTuneStoppedEarlyGivesNoRecommendation(t *testing.T) {
	out := filepath.Join(t.TempDir(), "tune.json")
	// 10 scenarios x 10 runs: the budget covers the baseline and part of the
	// first variant.
	code, text := cli(t, "tune", "--variants", variants, "--runs", "10", "--max-requests", "150", "--out", out, suite)
	if code != exitError {
		t.Fatalf("got exit %d, want %d\n%s", code, exitError, text)
	}
	if !strings.Contains(text, "INCOMPLETE") || !strings.Contains(text, "No recommendation") ||
		strings.Contains(text, "Keep the current") {
		t.Errorf("unexpected output:\n%s", text)
	}
	data, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"incomplete": true`) {
		t.Errorf("saved result not marked incomplete:\n%s", data)
	}
}

func TestTuneErrors(t *testing.T) {
	dir := t.TempDir()
	badTool := filepath.Join(dir, "bad.yaml")
	os.WriteFile(badTool, []byte("v:\n  no_such_tool: x\n"), 0o644)
	for name, args := range map[string][]string{
		"no variants flag":     {"tune", suite},
		"missing variants":     {"tune", "--variants", "missing.yaml", suite},
		"unknown tool":         {"tune", "--variants", badTool, suite},
		"holdout out of range": {"tune", "--variants", variants, "--holdout", "1", suite},
		"negative holdout":     {"tune", "--variants", variants, "--holdout", "-0.1", suite},
		"no suite":             {"tune", "--variants", variants},
		"invalid runs":         {"tune", "--variants", variants, "--runs", "0", suite},
	} {
		if code, out := cli(t, args...); code != exitError {
			t.Errorf("%s: got exit %d, want %d\n%s", name, code, exitError, out)
		}
	}
}

func TestTuneNeedsScenariosToHoldOut(t *testing.T) {
	dir := t.TempDir()
	one := filepath.Join(dir, "suite.yaml")
	os.WriteFile(one, []byte(`
name: tiny
tools: [{name: a, description: Do a}, {name: b, description: Do b}]
scenarios:
  - {id: x, prompt: do a, expect: {tool: a}}
  - {id: y, prompt: do b, expect: {tool: b}}
`), 0o644)
	v := filepath.Join(dir, "v.yaml")
	os.WriteFile(v, []byte("v:\n  a: Do the a thing\n"), 0o644)
	code, out := cli(t, "tune", "--variants", v, one)
	if code != exitError || !strings.Contains(out, "held out") {
		t.Fatalf("want a clear error when nothing can be held out, got %d\n%s", code, out)
	}
	// Opting out works and says so.
	code, out = cli(t, "tune", "--variants", v, "--holdout", "0", "--runs", "5", one)
	if code != exitOK || !strings.Contains(out, "no held-out set") && !strings.Contains(out, "Keep the current") {
		t.Fatalf("--holdout 0 should run: %d\n%s", code, out)
	}
}
