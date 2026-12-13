package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/quentinpopp/toolgauge/internal/mcp"
	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/provider/mock"
	"github.com/quentinpopp/toolgauge/internal/report"
	"github.com/quentinpopp/toolgauge/internal/runner"
	"github.com/quentinpopp/toolgauge/internal/spec"
	"github.com/quentinpopp/toolgauge/internal/tune"
)

// maxRunsPerCall caps runs per scenario in one tool call, so a model cannot
// ask for a run that takes hours.
const maxRunsPerCall = 100

const mcpInstructions = `toolgauge measures how reliably a model picks the right tool with the right
arguments, using a suite file (YAML) of tools and scenarios.

Typical loop when editing tool descriptions:
1. validate_suite to check the suite.
2. run_suite with save_as to record a baseline.
3. run_suite with "descriptions" to try new wordings without editing files,
   then compare_reports against the baseline, or use tune_descriptions to
   compare several wordings at once with a held-out check.

Results are pass rates over repeated trials; small differences are often
noise, so rely on the significance verdicts, not on raw percentages. The
"mock" provider is a word-overlap simulation for trying the workflow, not a
language model: do not tune descriptions to please it.`

// mcpServer holds what lives for the whole session: the allowed providers,
// their stacks (so pacing, cache and the request budget are shared by all
// calls) and the root that file paths are confined to.
type mcpServer struct {
	root      string
	providers []string
	flags     providerFlags

	// build makes the provider stack; tests replace it to stand in for a
	// paid provider.
	build func(providerFlags) (*stack, error)

	mu     sync.Mutex
	stacks map[string]*stack
}

func cmdMCP(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("mcp", flag.ContinueOnError)
	fs.SetOutput(stderr)
	root := fs.String("root", ".", "directory that suite, report and variant paths must stay inside")
	providers := fs.String("providers", "mock", "comma-separated providers the model may use (mock, cohere)")
	maxRequests := fs.Int("max-requests", 200, "API requests to paid providers allowed for the whole session, retries included (0: no limit)")
	var srv mcpServer
	fs.StringVar(&srv.flags.cfg.Model, "model", "", "model name passed to the provider")
	fs.Float64Var(&srv.flags.rateLimit, "rate-limit", -1, "max requests per minute (default: 20 for cohere)")
	fs.StringVar(&srv.flags.cacheDir, "cache-dir", ".toolgauge-cache", "cache responses of paid providers here")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("mcp takes no arguments; it talks MCP over stdin and stdout")
	}
	if *maxRequests < 0 {
		return errors.New("max-requests must not be negative")
	}
	abs, err := filepath.Abs(*root)
	if err != nil {
		return err
	}
	if srv.root, err = filepath.EvalSymlinks(abs); err != nil {
		return fmt.Errorf("root: %w", err)
	}
	for _, p := range strings.Split(*providers, ",") {
		switch p = strings.TrimSpace(p); p {
		case "mock", "cohere":
			srv.providers = append(srv.providers, p)
		case "":
		default:
			return fmt.Errorf("unknown provider %q (available: mock, cohere)", p)
		}
	}
	if len(srv.providers) == 0 {
		return errors.New("providers: allow at least one")
	}
	srv.flags.maxRequests = *maxRequests
	srv.flags.cfg.Concurrency = 8
	srv.flags.cfg.Timeout = 60 * time.Second
	srv.flags.cfg.MaxRetries = 3
	srv.stacks = map[string]*stack{}

	fmt.Fprintf(stderr, "toolgauge mcp: root %s, providers %s, budget %d requests\n",
		srv.root, strings.Join(srv.providers, ","), *maxRequests)
	s := &mcp.Server{Name: "toolgauge", Version: version, Instructions: mcpInstructions}
	srv.register(s)
	err = s.Serve(ctx, stdin, stdout)
	if errors.Is(err, context.Canceled) && ctx.Err() != nil {
		fmt.Fprintln(stderr, "toolgauge mcp: stopped")
		return nil // interrupted on purpose: not an error
	}
	return err
}

// stackFor returns the session's stack for a provider, building it on first
// use, so a missing API key only matters once that provider is asked for.
func (m *mcpServer) stackFor(name string) (*stack, error) {
	if name == "" {
		name = m.providers[0]
	}
	allowed := false
	for _, p := range m.providers {
		allowed = allowed || p == name
	}
	if !allowed {
		return nil, fmt.Errorf("provider %q is not enabled for this server (enabled: %s); "+
			"the server is started with --providers to allow more", name, strings.Join(m.providers, ", "))
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if st, ok := m.stacks[name]; ok {
		return st, nil
	}
	f := m.flags
	f.providerName = name
	if f.cacheDir != "" && !filepath.IsAbs(f.cacheDir) {
		// Relative to the project, not to wherever the client started us.
		f.cacheDir = filepath.Join(m.root, f.cacheDir)
	}
	f.mock = mock.DefaultConfig()
	if name == "mock" {
		f.maxRequests = 0 // the budget protects money; the mock costs none
	}
	build := m.build
	if build == nil {
		build = func(f providerFlags) (*stack, error) { return f.build() }
	}
	st, err := build(f)
	if err != nil {
		return nil, err
	}
	m.stacks[name] = st
	return st, nil
}

// path resolves a path from a tool call against the root and refuses
// anything outside it, symlinks included. The model chooses these paths, and
// a tool that reads or writes files should not reach beyond the project.
func (m *mcpServer) path(p string, write bool) (string, error) {
	if p == "" {
		return "", errors.New("path is empty")
	}
	if !filepath.IsAbs(p) {
		p = filepath.Join(m.root, p)
	}
	p = filepath.Clean(p)
	check := p
	if write {
		check = filepath.Dir(p) // the file itself may not exist yet
	}
	real, err := filepath.EvalSymlinks(check)
	if err != nil {
		return "", err
	}
	if rel, err := filepath.Rel(m.root, real); err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("%s is outside the server root %s", p, m.root)
	}
	if write {
		if fi, err := os.Lstat(p); err == nil && fi.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("%s is a symlink; refusing to write through it", p)
		}
	}
	return p, nil
}

// budgetNote says how much of the session's request budget is used.
func (m *mcpServer) budgetNote(st *stack) string {
	if !st.real {
		return ""
	}
	used := st.limited.Sent()
	if m.flags.maxRequests == 0 {
		return fmt.Sprintf("session: %d requests sent to %s, %d answers from cache", used, st.p.Name(), st.cacheHits())
	}
	return fmt.Sprintf("session budget: %d of %d requests used, %d answers from cache",
		used, m.flags.maxRequests, st.cacheHits())
}

// withProgress counts finished requests and reports them as MCP progress,
// so a client can show how far a long run is.
type withProgress struct {
	provider.Provider
	ctx   context.Context
	total float64
	label string

	mu   sync.Mutex
	done float64
}

func (w *withProgress) Complete(ctx context.Context, req provider.Request) (provider.Response, error) {
	resp, err := w.Provider.Complete(ctx, req)
	if err != nil && (provider.IsRetryable(err) || errors.Is(err, context.DeadlineExceeded)) {
		return resp, err // a retry follows; count the trial when it ends
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.done < w.total { // a trial whose retries ran out ends with a retryable error and is not counted
		w.done++
		mcp.Progress(w.ctx, w.done, w.total, w.label)
	}
	return resp, err
}

func clampRuns(runs, def int) (int, error) {
	switch {
	case runs == 0:
		return def, nil
	case runs < 0 || runs > maxRunsPerCall:
		return 0, fmt.Errorf("runs must be between 1 and %d", maxRunsPerCall)
	}
	return runs, nil
}

func (m *mcpServer) register(s *mcp.Server) {
	providerProp := map[string]any{
		"type": "string", "enum": m.providers,
		"description": "Model provider. Defaults to " + m.providers[0] + ".",
	}
	readOnly := map[string]any{"readOnlyHint": true, "openWorldHint": false}
	runs := func(def int) map[string]any {
		return map[string]any{"type": "integer", "minimum": 1, "maximum": maxRunsPerCall,
			"description": fmt.Sprintf("Repetitions per scenario (default %d). More runs give tighter estimates and cost more.", def)}
	}
	descriptionsProp := map[string]any{
		"type": "object", "additionalProperties": map[string]any{"type": "string"},
		"description": "Replacement descriptions, tool name to new description. Tools not listed keep the suite's description. The suite file is not changed.",
	}
	openWorld := len(m.providers) > 1 || m.providers[0] != "mock"
	// run_suite can replace an earlier report through save_as, which is a
	// destructive update in the protocol's sense; tune writes nothing.
	runHints := map[string]any{"readOnlyHint": false, "destructiveHint": true, "idempotentHint": false,
		"openWorldHint": openWorld}
	tuneHints := map[string]any{"readOnlyHint": true, "openWorldHint": openWorld}

	s.Add(mcp.Tool{
		Name:  "validate_suite",
		Title: "Validate a toolgauge suite",
		Description: "Check a suite file for errors (unknown tools, arguments the tool does not have, duplicate IDs, " +
			"typos in field names or matchers) and list its tools and scenarios. Costs nothing.",
		InputSchema: object(map[string]any{
			"suite": map[string]any{"type": "string", "description": "Path to the suite YAML, relative to the server root."},
		}, "suite"),
		Annotations: readOnly,
		Handler:     m.validate,
	})
	s.Add(mcp.Tool{
		Name:  "run_suite",
		Title: "Run a toolgauge suite",
		Description: "Run every scenario of a suite several times against a model and report pass rates with 95% " +
			"confidence intervals and failures by cause (wrong_tool, no_call, unexpected_call, bad_args). Use " +
			"\"descriptions\" to try other tool descriptions without editing the suite, and \"save_as\" to keep the " +
			"report as a baseline for compare_reports. Calls to paid providers count against the session budget.",
		InputSchema: object(map[string]any{
			"suite":        map[string]any{"type": "string", "description": "Path to the suite YAML, relative to the server root."},
			"descriptions": descriptionsProp,
			"runs":         runs(10),
			"seed":         map[string]any{"type": "integer", "minimum": 0, "description": "Seed for reproducible runs (default 1)."},
			"provider":     providerProp,
			"save_as":      map[string]any{"type": "string", "description": "Write the report as JSON to this path (must end in .json). An existing file is only replaced if it is a toolgauge report."},
		}, "suite"),
		Annotations: runHints,
		Handler:     m.run,
	})
	s.Add(mcp.Tool{
		Name:  "compare_reports",
		Title: "Compare two toolgauge reports",
		Description: "Compare a current report with a baseline per scenario using Fisher's exact test with Holm " +
			"correction, and say whether anything regressed. Scenarios whose prompt or expectation changed are " +
			"not compared. Costs nothing.",
		InputSchema: object(map[string]any{
			"baseline":  map[string]any{"type": "string", "description": "Path to the baseline report JSON."},
			"current":   map[string]any{"type": "string", "description": "Path to the current report JSON."},
			"alpha":     map[string]any{"type": "number", "exclusiveMinimum": 0, "maximum": 1, "description": "Significance level after Holm correction (default 0.05)."},
			"min_delta": map[string]any{"type": "number", "minimum": 0, "maximum": 1, "description": "Ignore changes smaller than this fraction (default 0.05)."},
		}, "baseline", "current"),
		Annotations: readOnly,
		Handler:     m.compare,
	})
	s.Add(mcp.Tool{
		Name:  "tune_descriptions",
		Title: "Compare wordings of tool descriptions",
		Description: "Run the suite unchanged and with each variant of tool descriptions, rank the variants on " +
			"training scenarios and confirm the best on held-out scenarios (Fisher's exact test, Holm-corrected " +
			"across variants). Returns a recommendation. Costs (variants + 1) x scenarios x runs requests.",
		InputSchema: object(map[string]any{
			"suite": map[string]any{"type": "string", "description": "Path to the suite YAML, relative to the server root."},
			"variants": map[string]any{
				"type": "array", "minItems": 1,
				"description": "Variants to try, in order. The suite as written is the baseline.",
				"items": object(map[string]any{
					"name":         map[string]any{"type": "string", "description": "Short name, not \"baseline\"."},
					"descriptions": descriptionsProp,
				}, "name", "descriptions"),
			},
			"runs":      runs(10),
			"holdout":   map[string]any{"type": "number", "minimum": 0, "exclusiveMaximum": 1, "description": "Fraction of scenarios held out for confirmation (default 0.3; small groups round up)."},
			"seed":      map[string]any{"type": "integer", "minimum": 0, "description": "Seed for runs and split (default 1)."},
			"provider":  providerProp,
			"min_delta": map[string]any{"type": "number", "minimum": 0, "maximum": 1, "description": "Smallest difference that counts (default 0.05)."},
		}, "suite", "variants"),
		Annotations: tuneHints,
		Handler:     m.tune,
	})
}

func object(props map[string]any, required ...string) map[string]any {
	o := map[string]any{"type": "object", "properties": props, "additionalProperties": false}
	if len(required) > 0 {
		o["required"] = required
	}
	return o
}

func (m *mcpServer) loadSuite(p string) (*spec.Suite, error) {
	path, err := m.path(p, false)
	if err != nil {
		return nil, err
	}
	return spec.Load(path)
}

func (m *mcpServer) validate(_ context.Context, raw json.RawMessage) (mcp.Result, error) {
	var a struct {
		Suite string `json:"suite"`
	}
	if err := mcp.DecodeArgs(raw, &a); err != nil {
		return mcp.Result{}, err
	}
	s, err := m.loadSuite(a.Suite)
	if err != nil {
		return mcp.Result{}, err
	}
	tools := make([]string, len(s.Tools))
	for i, t := range s.Tools {
		tools[i] = t.Name
	}
	ids := make([]string, len(s.Scenarios))
	for i, sc := range s.Scenarios {
		ids[i] = sc.ID
	}
	return mcp.Result{
		Text: fmt.Sprintf("ok: %s, %d tools (%s), %d scenarios", s.Name, len(s.Tools),
			strings.Join(tools, ", "), len(s.Scenarios)),
		Structured: map[string]any{"suite": s.Name, "tools": tools, "scenarios": ids},
	}, nil
}

func (m *mcpServer) run(ctx context.Context, raw json.RawMessage) (mcp.Result, error) {
	var a struct {
		Suite        string            `json:"suite"`
		Descriptions map[string]string `json:"descriptions"`
		Runs         int               `json:"runs"`
		Seed         *uint64           `json:"seed"`
		Provider     string            `json:"provider"`
		SaveAs       string            `json:"save_as"`
	}
	if err := mcp.DecodeArgs(raw, &a); err != nil {
		return mcp.Result{}, err
	}
	runs, err := clampRuns(a.Runs, 10)
	if err != nil {
		return mcp.Result{}, err
	}
	s, err := m.loadSuite(a.Suite)
	if err != nil {
		return mcp.Result{}, err
	}
	if len(a.Descriptions) > 0 {
		if s, err = s.WithDescriptions(a.Descriptions); err != nil {
			return mcp.Result{}, err
		}
	}
	var out string
	if a.SaveAs != "" {
		if !strings.HasSuffix(a.SaveAs, ".json") {
			return mcp.Result{}, errors.New("save_as must end in .json")
		}
		if out, err = m.path(a.SaveAs, true); err != nil {
			return mcp.Result{}, err
		}
		if err := replaceableReport(out); err != nil {
			return mcp.Result{}, err
		}
	}
	st, err := m.stackFor(a.Provider)
	if err != nil {
		return mcp.Result{}, err
	}
	cfg := runConfig(st, runs, a.Seed)
	planned := len(s.Scenarios) * runs
	p := &withProgress{Provider: st.p, ctx: ctx, total: float64(planned), label: "trials"}

	trials, runErr := runner.Run(ctx, p, s, cfg)
	if runErr != nil && ctx.Err() == nil && !errors.Is(runErr, provider.ErrBudgetExhausted) {
		return mcp.Result{}, runErr
	}
	r := newReport(s, st, cfg, trials, runErr)
	var b strings.Builder
	if runErr != nil {
		fmt.Fprintf(&b, "INCOMPLETE: stopped after %d of %d trials (%v)\n\n", len(trials), planned, runErr)
	}
	r.WriteText(&b)
	switch {
	case out == "":
	case ctx.Err() != nil:
		// A cancelled call gets no answer, so nobody would learn that a file
		// was written; an incomplete baseline in its place would mislead.
		fmt.Fprintf(&b, "\nreport not written to %s: the call was cancelled\n", a.SaveAs)
	default:
		if err := r.Save(out); err != nil {
			return mcp.Result{}, err
		}
		fmt.Fprintf(&b, "\nreport written to %s\n", a.SaveAs)
	}
	if note := m.budgetNote(st); note != "" {
		fmt.Fprintf(&b, "\n%s\n", note)
	}
	return mcp.Result{
		Text: b.String(),
		Structured: map[string]any{
			"suite": r.Suite, "provider": r.Provider, "model": r.Model, "runs": r.Runs,
			"incomplete": r.Incomplete, "total": r.Total, "scenarios": r.Scenarios,
		},
	}, nil
}

func (m *mcpServer) compare(_ context.Context, raw json.RawMessage) (mcp.Result, error) {
	var a struct {
		Baseline string   `json:"baseline"`
		Current  string   `json:"current"`
		Alpha    *float64 `json:"alpha"`
		MinDelta *float64 `json:"min_delta"`
	}
	if err := mcp.DecodeArgs(raw, &a); err != nil {
		return mcp.Result{}, err
	}
	opt := report.CompareOptions{Alpha: 0.05, MinDelta: 0.05}
	if a.Alpha != nil {
		opt.Alpha = *a.Alpha
	}
	if a.MinDelta != nil {
		opt.MinDelta = *a.MinDelta
	}
	if opt.Alpha <= 0 || opt.Alpha > 1 || opt.MinDelta < 0 || opt.MinDelta > 1 {
		return mcp.Result{}, errors.New("alpha must be in (0, 1] and min_delta in [0, 1]")
	}
	var reps [2]*report.Report
	for i, p := range []string{a.Baseline, a.Current} {
		path, err := m.path(p, false)
		if err != nil {
			return mcp.Result{}, err
		}
		if reps[i], err = report.Load(path); err != nil {
			return mcp.Result{}, err
		}
	}
	c := report.Compare(reps[0], reps[1], opt)
	var b strings.Builder
	if reps[0].Suite != reps[1].Suite {
		fmt.Fprintf(&b, "warning: comparing different suites (%s vs %s)\n\n", reps[0].Suite, reps[1].Suite)
	}
	c.WriteText(&b)
	if c.Regressed() {
		b.WriteString("\nregression detected\n")
	} else {
		b.WriteString("\nno regression\n")
	}
	diff := func(d report.Diff) map[string]any {
		return map[string]any{"id": d.ID, "status": d.Status, "delta": d.Delta, "p": d.PValue}
	}
	scen := make([]map[string]any, len(c.Diffs))
	for i, d := range c.Diffs {
		scen[i] = diff(d)
	}
	total := diff(c.Total)
	delete(total, "id")
	return mcp.Result{
		Text: b.String(),
		Structured: map[string]any{
			"regressed": c.Regressed(), "tools_changed": c.ToolsChanged, "incomplete": c.Incomplete,
			"total": total, "scenarios": scen,
		},
	}, nil
}

func (m *mcpServer) tune(ctx context.Context, raw json.RawMessage) (mcp.Result, error) {
	var a struct {
		Suite    string         `json:"suite"`
		Variants []tune.Variant `json:"variants"`
		Runs     int            `json:"runs"`
		Holdout  *float64       `json:"holdout"`
		Seed     *uint64        `json:"seed"`
		Provider string         `json:"provider"`
		MinDelta *float64       `json:"min_delta"`
	}
	if err := mcp.DecodeArgs(raw, &a); err != nil {
		return mcp.Result{}, err
	}
	runs, err := clampRuns(a.Runs, 10)
	if err != nil {
		return mcp.Result{}, err
	}
	holdout := 0.3
	if a.Holdout != nil {
		holdout = *a.Holdout
	}
	if holdout < 0 || holdout >= 1 {
		return mcp.Result{}, errors.New("holdout must be at least 0 and below 1")
	}
	opt := tune.Options{Alpha: 0.05, MinDelta: 0.05}
	if a.MinDelta != nil {
		if opt.MinDelta = *a.MinDelta; opt.MinDelta < 0 || opt.MinDelta > 1 {
			return mcp.Result{}, errors.New("min_delta must be in [0, 1]")
		}
	}
	if err := tune.CheckVariants(a.Variants); err != nil {
		return mcp.Result{}, err
	}
	s, err := m.loadSuite(a.Suite)
	if err != nil {
		return mcp.Result{}, err
	}
	for _, v := range a.Variants {
		if _, err := s.WithDescriptions(v.Descriptions); err != nil {
			return mcp.Result{}, fmt.Errorf("variant %q: %w", v.Name, err)
		}
	}
	st, err := m.stackFor(a.Provider)
	if err != nil {
		return mcp.Result{}, err
	}
	cfg := runConfig(st, runs, a.Seed)
	split := tune.SplitScenarios(s, holdout, cfg.Seed)
	if holdout > 0 && len(split.Holdout) == 0 {
		return mcp.Result{}, errors.New("no scenarios can be held out: it takes at least two scenarios that " +
			"expect the same tool; add scenarios or pass holdout 0 and accept that the result is not protected " +
			"against overfitting")
	}
	total := len(a.Variants) + 1
	p := &withProgress{Provider: st.p, ctx: ctx, total: float64(total * len(s.Scenarios) * runs), label: "trials"}

	results, runErr := tune.Evaluate(ctx, p, s, a.Variants, split, cfg)
	if runErr != nil && ctx.Err() == nil && !errors.Is(runErr, provider.ErrBudgetExhausted) {
		return mcp.Result{}, runErr
	}
	if len(results) == 0 {
		return mcp.Result{}, fmt.Errorf("stopped before the baseline finished: %w", runErr)
	}
	an := tune.Analyze(results, opt)
	var b strings.Builder
	if runErr != nil {
		an.MarkIncomplete(len(results), total)
		fmt.Fprintf(&b, "INCOMPLETE: stopped after %d of %d runs (%v)\n\n", len(results), total, runErr)
	}
	an.WriteText(&b, split)
	if note := m.budgetNote(st); note != "" {
		fmt.Fprintf(&b, "\n%s\n", note)
	}
	rows := make([]map[string]any, len(an.Rows))
	for i, r := range an.Rows {
		rows[i] = map[string]any{
			"variant": r.Variant.Name, "train": r.Train, "holdout": r.Holdout,
			"train_delta": r.TrainDelta, "holdout_delta": r.HoldoutDelta, "p": r.P,
			"verdict": r.Verdict, "train_gain_only": r.TrainOnly,
		}
	}
	return mcp.Result{
		Text: b.String(),
		Structured: map[string]any{
			"split": split, "rows": rows, "best_on_train": an.BestOnTrain, "confirmed": an.Confirmed,
			"recommendation": an.Recommendation, "incomplete": an.Incomplete,
		},
	}, nil
}

// runConfig is the runner configuration for one tool call: the session's
// settings with the call's runs and seed.
func runConfig(st *stack, runs int, seed *uint64) runner.Config {
	cfg := st.cfg
	cfg.Runs = runs
	cfg.Seed = 1
	if seed != nil {
		cfg.Seed = *seed
	}
	return cfg
}

// replaceableReport refuses to overwrite a file that is not a toolgauge
// report. Restricting save_as to .json is not enough on its own: package.json,
// tsconfig.json and .mcp.json are JSON too, and the model picks the name.
func replaceableReport(path string) error {
	if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
		return nil
	}
	r, err := report.Load(path)
	if err != nil || r.Suite == "" {
		return fmt.Errorf("refusing to overwrite %s: it exists and is not a toolgauge report", filepath.Base(path))
	}
	return nil
}
