package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/quentinpopp/toolgauge/internal/mcp"
	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/provider/cache"
	"github.com/quentinpopp/toolgauge/internal/provider/limit"
	"github.com/quentinpopp/toolgauge/internal/runner"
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

func TestMCPSaveAsOnlyReplacesReports(t *testing.T) {
	m, root := mcpRoot(t)
	pkg := `{"name":"app","scripts":{"build":"go build"}}`
	for _, name := range []string{"package.json", ".mcp.json"} {
		os.WriteFile(filepath.Join(root, name), []byte(pkg), 0o644)
		res, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "runs": 1, "save_as": name})
		if err == nil || !strings.Contains(err.Error(), "not a toolgauge report") {
			t.Errorf("%s: got %v %+v", name, err, res)
		}
		if data, _ := os.ReadFile(filepath.Join(root, name)); string(data) != pkg {
			t.Errorf("%s was changed: %s", name, data)
		}
	}
	// An earlier report may be replaced, and a new file may be created.
	for i := 0; i < 2; i++ {
		if _, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "runs": 1, "save_as": "base.json"}); err != nil {
			t.Fatalf("write %d: %v", i, err)
		}
	}
}

func TestMCPCancelledRunWritesNothing(t *testing.T) {
	m, root := mcpRoot(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	raw, _ := json.Marshal(map[string]any{"suite": "suite.yaml", "save_as": "base.json"})
	res, err := m.run(ctx, raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "base.json")); err == nil {
		t.Error("a cancelled run wrote its report")
	}
	if !strings.Contains(res.Text, "not written") {
		t.Errorf("text:\n%s", res.Text)
	}
}

// paid is a fake paid provider: it answers like a perfect model and counts
// the requests that reach it.
type paid struct{ calls atomic.Int64 }

func (p *paid) Name() string { return "paid" }

func (p *paid) Complete(_ context.Context, req provider.Request) (provider.Response, error) {
	p.calls.Add(1)
	if req.Oracle == nil {
		return provider.Response{Text: "ok"}, nil
	}
	return provider.Response{ToolCalls: []provider.ToolCall{*req.Oracle}}, nil
}

func TestMCPBudgetIsSharedAcrossCalls(t *testing.T) {
	m, root := mcpRoot(t)
	m.providers = []string{"paid"}
	api := &paid{}
	m.build = func(f providerFlags) (*stack, error) {
		lim := limit.Wrap(api, 0, 15)
		c, err := cache.Wrap(lim, filepath.Join(root, "cache"))
		if err != nil {
			return nil, err
		}
		return &stack{p: c, limited: lim, cached: c, cfg: f.cfg, real: true}, nil
	}
	m.flags.maxRequests = 15
	// 10 scenarios x 1 run: the first call fits the budget of 15.
	first, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "runs": 1})
	if err != nil || first.Structured.(map[string]any)["incomplete"] != false {
		t.Fatalf("first call: %v %v", err, first.Text)
	}
	// Another seed: 10 new requests, only 5 left.
	second, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "runs": 1, "seed": 2})
	if err != nil {
		t.Fatal(err)
	}
	if second.Structured.(map[string]any)["incomplete"] != true || !strings.Contains(second.Text, "15 of 15 requests used") {
		t.Errorf("second call must stop at the session budget:\n%s", second.Text)
	}
	if n := api.calls.Load(); n != 15 {
		t.Errorf("API saw %d requests, budget is 15", n)
	}
	// The first call again: all from cache, so the spent budget does not matter.
	third, err := call(t, m.run, map[string]any{"suite": "suite.yaml", "runs": 1})
	if err != nil || third.Structured.(map[string]any)["incomplete"] != false || api.calls.Load() != 15 {
		t.Errorf("cached rerun: %v, API calls %d\n%s", err, api.calls.Load(), third.Text)
	}
}

func TestMCPCacheDirIsUnderRoot(t *testing.T) {
	m, root := mcpRoot(t)
	t.Setenv("COHERE_API_KEY", "test-key-not-used")
	m.providers = []string{"cohere"}
	m.flags.cacheDir = ".toolgauge-cache"
	if _, err := m.stackFor("cohere"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, ".toolgauge-cache")); err != nil {
		t.Errorf("cache not created under the root: %v", err)
	}
}

func TestMCPInterruptIsNotAnError(t *testing.T) {
	_, root := mcpRoot(t)
	ctx, cancel := context.WithCancel(context.Background())
	inR, inW := io.Pipe() // input that never ends, like an idle client
	defer inW.Close()
	done := make(chan error, 1)
	go func() { done <- cmdMCP(ctx, []string{"--root", root}, inR, io.Discard, io.Discard) }()
	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("interrupt returned %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("server did not stop on interrupt")
	}
}

// flaky fails every other request with a retryable error. With one worker,
// that is the first attempt of every trial.
type flaky struct {
	paid
	n atomic.Int64
}

func (f *flaky) Complete(ctx context.Context, req provider.Request) (provider.Response, error) {
	if f.n.Add(1)%2 == 1 {
		return provider.Response{}, provider.Retryable(errors.New("503"))
	}
	return f.paid.Complete(ctx, req)
}

func TestProgressCountsTrialsNotRetries(t *testing.T) {
	m, _ := mcpRoot(t)
	s, err := m.loadSuite("suite.yaml")
	if err != nil {
		t.Fatal(err)
	}
	w := &withProgress{Provider: &flaky{}, ctx: context.Background(), total: 1000}
	// Every trial fails once and then succeeds.
	trials, err := runner.Run(context.Background(), w, s, runner.Config{Runs: 3, Concurrency: 1, MaxRetries: 2, BaseBackoff: time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if w.done != float64(len(trials)) {
		t.Errorf("progress counted %v, want one per trial (%d)", w.done, len(trials))
	}
}
