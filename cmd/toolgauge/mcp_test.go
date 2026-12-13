package main

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/quentinpopp/toolgauge/internal/mcp"
	"github.com/quentinpopp/toolgauge/internal/spec"
	"github.com/quentinpopp/toolgauge/internal/tune"
)

// mcpRoot is a temporary server root holding a copy of the example suite.
func mcpRoot(t *testing.T) (*mcpServer, string) {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(suite)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "suite.yaml"), data, 0o644); err != nil {
		t.Fatal(err)
	}
	m := &mcpServer{root: root, providers: []string{"mock"}, stacks: map[string]*stack{}}
	m.flags.cfg.Concurrency = 8
	return m, root
}

// call runs a tool handler with arguments given as Go values.
func call(t *testing.T, h func(context.Context, json.RawMessage) (mcp.Result, error), args any) (mcp.Result, error) {
	t.Helper()
	raw, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	return h(context.Background(), raw)
}

func TestMCPWorkflowFindsRegression(t *testing.T) {
	m, root := mcpRoot(t)
	vague, err := spec.LoadDescriptions("../../examples/github-issues/descriptions-vague.yaml")
	if err != nil {
		t.Fatal(err)
	}
	res, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "save_as": "base.json"})
	if err != nil || res.IsError {
		t.Fatalf("baseline: %v %+v", err, res)
	}
	if !strings.Contains(res.Text, "TOTAL") || !strings.Contains(res.Text, "report written to base.json") {
		t.Errorf("baseline text:\n%s", res.Text)
	}
	if _, err := os.Stat(filepath.Join(root, "base.json")); err != nil {
		t.Fatal(err)
	}
	// The model tries vague descriptions without touching the suite file.
	if _, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "descriptions": vague, "save_as": "cur.json"}); err != nil {
		t.Fatal(err)
	}
	res, err = call(t, m.compare, map[string]any{"baseline": "base.json", "current": "cur.json"})
	if err != nil {
		t.Fatal(err)
	}
	st := res.Structured.(map[string]any)
	if st["regressed"] != true || st["tools_changed"] != true || !strings.Contains(res.Text, "regression detected") {
		t.Errorf("want a regression, got %v\n%s", st, res.Text)
	}
	// Same descriptions, same seed: no regression.
	call(t, m.run, map[string]any{"suite": "suite.yaml", "save_as": "again.json"})
	res, _ = call(t, m.compare, map[string]any{"baseline": "base.json", "current": "again.json"})
	if res.Structured.(map[string]any)["regressed"] != false {
		t.Errorf("identical rerun flagged:\n%s", res.Text)
	}
}

func TestMCPTune(t *testing.T) {
	m, _ := mcpRoot(t)
	vs, err := tune.LoadVariants(variants)
	if err != nil {
		t.Fatal(err)
	}
	res, err := call(t, m.tune, map[string]any{"suite": "suite.yaml", "variants": vs})
	if err != nil {
		t.Fatal(err)
	}
	st := res.Structured.(map[string]any)
	if rows := st["rows"].([]map[string]any); len(rows) != 4 || rows[1]["verdict"] != tune.Worse {
		t.Errorf("rows = %v", rows)
	}
	if st["best_on_train"] != "baseline" || !strings.Contains(res.Text, "Keep the current descriptions") {
		t.Errorf("got %v\n%s", st, res.Text)
	}
	for name, args := range map[string]map[string]any{
		"no variants":   {"suite": "suite.yaml", "variants": []any{}},
		"baseline name": {"suite": "suite.yaml", "variants": []any{map[string]any{"name": "baseline", "descriptions": map[string]string{"create_issue": "x"}}}},
		"unknown tool":  {"suite": "suite.yaml", "variants": []any{map[string]any{"name": "v", "descriptions": map[string]string{"nope": "x"}}}},
		"bad holdout":   {"suite": "suite.yaml", "variants": vs, "holdout": 1},
	} {
		if _, err := call(t, m.tune, args); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestMCPArgumentErrors(t *testing.T) {
	m, root := mcpRoot(t)
	outside := t.TempDir()
	os.WriteFile(filepath.Join(outside, "secret.yaml"), []byte("x"), 0o644)
	if err := os.Symlink(outside, filepath.Join(root, "link")); err != nil {
		t.Fatal(err)
	}
	for name, args := range map[string]map[string]any{
		"parent dir":         {"suite": "../suite.yaml"},
		"absolute outside":   {"suite": filepath.Join(outside, "secret.yaml")},
		"symlink read":       {"suite": "link/secret.yaml"},
		"symlink write":      {"suite": "suite.yaml", "save_as": "link/out.json"},
		"not json":           {"suite": "suite.yaml", "save_as": "suite.yaml"},
		"too many runs":      {"suite": "suite.yaml", "runs": maxRunsPerCall + 1},
		"misspelt argument":  {"suite": "suite.yaml", "run": 5},
		"provider not on":    {"suite": "suite.yaml", "provider": "cohere"},
		"unknown tool in d.": {"suite": "suite.yaml", "descriptions": map[string]string{"nope": "x"}},
	} {
		if _, err := call(t, m.run, args); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
	if _, err := os.Stat(filepath.Join(outside, "out.json")); err == nil {
		t.Error("wrote through a symlink out of the root")
	}
}

// TestMCPCommand drives the real command over pipes, as an MCP host does.
func TestMCPCommand(t *testing.T) {
	_, root := mcpRoot(t)
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	done := make(chan error, 1)
	go func() {
		done <- cmdMCP(context.Background(), []string{"--root", root}, inR, outW, io.Discard)
		outW.Close()
	}()
	sc := bufio.NewScanner(outR)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	// io.Pipe has no buffer, unlike real stdio: write from another
	// goroutine so the server can answer while requests are still coming.
	go io.WriteString(inW, `{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}`+"\n"+
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`+"\n"+
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"validate_suite","arguments":{"suite":"suite.yaml"}}}`+"\n")
	var names []string
	var validated string
	for len(names) == 0 || validated == "" {
		if !sc.Scan() {
			t.Fatal("server output ended early")
		}
		var m struct {
			ID     int
			Result struct {
				Tools   []struct{ Name string }
				Content []struct{ Text string }
			}
		}
		if err := json.Unmarshal(sc.Bytes(), &m); err != nil {
			t.Fatalf("not JSON on stdout: %q", sc.Text())
		}
		switch m.ID {
		case 2:
			for _, tl := range m.Result.Tools {
				names = append(names, tl.Name)
			}
		case 3:
			validated = m.Result.Content[0].Text
		}
	}
	if strings.Join(names, ",") != "validate_suite,run_suite,compare_reports,tune_descriptions" {
		t.Errorf("tools = %v", names)
	}
	if !strings.HasPrefix(validated, "ok: github-issues") {
		t.Errorf("validate: %q", validated)
	}
	inW.Close()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("server did not stop when its input closed")
	}
}

func TestMCPCommandFlags(t *testing.T) {
	for name, args := range map[string][]string{
		"unknown provider": {"--providers", "openai"},
		"no providers":     {"--providers", ""},
		"negative budget":  {"--max-requests", "-1"},
		"missing root":     {"--root", "/does/not/exist"},
		"stray argument":   {"suite.yaml"},
	} {
		if err := cmdMCP(context.Background(), args, strings.NewReader(""), io.Discard, io.Discard); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}
