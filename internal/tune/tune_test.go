package tune

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/report"
	"github.com/quentinpopp/toolgauge/internal/runner"
	"github.com/quentinpopp/toolgauge/internal/spec"
	"github.com/quentinpopp/toolgauge/internal/stats"
)

func TestParseVariants(t *testing.T) {
	vs, err := ParseVariants([]byte(`
zeta:
  a: first
alpha:
  a: second
  b: third
`))
	if err != nil {
		t.Fatal(err)
	}
	if len(vs) != 2 || vs[0].Name != "zeta" || vs[1].Name != "alpha" {
		t.Fatalf("variants must keep file order, got %+v", vs)
	}
	if vs[1].Descriptions["b"] != "third" {
		t.Errorf("descriptions = %v", vs[1].Descriptions)
	}
}

func TestParseVariantsErrors(t *testing.T) {
	for name, in := range map[string]string{
		"reserved name": "baseline:\n  a: x\n",
		"duplicate":     "v:\n  a: x\nv:\n  a: y\n",
		"empty variant": "v: {}\n",
		"not a map":     "- a\n- b\n",
		"empty file":    "",
		"bad value":     "v:\n  a: [1, 2]\n",
	} {
		if _, err := ParseVariants([]byte(in)); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

// suiteOf builds a suite whose scenarios expect the given tools, in order.
// An empty string means "no tool".
func suiteOf(t *testing.T, expects ...string) *spec.Suite {
	t.Helper()
	var b strings.Builder
	b.WriteString("name: s\ntools:\n  - {name: ta, description: Tool a}\n  - {name: tb, description: Tool b}\nscenarios:\n")
	for i, e := range expects {
		exp := "{tool: " + e + "}"
		if e == "" {
			exp = "{no_tool: true}"
		}
		fmt.Fprintf(&b, "  - {id: s%02d, prompt: p%d, expect: %s}\n", i, i, exp)
	}
	s, err := spec.Parse([]byte(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestSplitIsStratified(t *testing.T) {
	// ta x5, tb x3, no_tool x2, and a single scenario that must stay in training.
	s := suiteOf(t, "ta", "ta", "ta", "ta", "ta", "tb", "tb", "tb", "", "")
	s.Tools = append(s.Tools, spec.Tool{Name: "tc", Description: "Tool c"})
	s.Scenarios = append(s.Scenarios, spec.Scenario{ID: "lonely", Prompt: "p", Expect: spec.Expectation{Tool: "tc"}})
	sp := SplitScenarios(s, 0.3, 1)

	held := map[string]bool{}
	for _, id := range sp.Holdout {
		held[id] = true
	}
	if held["lonely"] {
		t.Error("a group with one scenario cannot be split and must stay in training")
	}
	groups := map[string][2]int{} // tool -> {train, holdout}
	for _, sc := range s.Scenarios {
		key := sc.Expect.Tool
		if sc.Expect.NoTool {
			key = "none"
		}
		c := groups[key]
		if held[sc.ID] {
			c[1]++
		} else {
			c[0]++
		}
		groups[key] = c
	}
	for _, key := range []string{"ta", "tb", "none"} {
		if c := groups[key]; c[0] < 1 || c[1] < 1 {
			t.Errorf("group %s has %d train and %d held-out, want at least one of each", key, c[0], c[1])
		}
	}
	if len(sp.Train)+len(sp.Holdout) != len(s.Scenarios) {
		t.Fatalf("every scenario must land on exactly one side: %+v", sp)
	}
}

func TestSplitIsStableAndSeeded(t *testing.T) {
	s := suiteOf(t, "ta", "ta", "ta", "ta", "ta", "ta", "tb", "tb", "tb", "tb")
	a, b := SplitScenarios(s, 0.4, 1), SplitScenarios(s, 0.4, 1)
	if !reflect.DeepEqual(a, b) {
		t.Fatal("same input must give the same split")
	}
	differs := false
	for seed := uint64(2); seed < 12; seed++ {
		if !reflect.DeepEqual(a, SplitScenarios(s, 0.4, seed)) {
			differs = true
		}
	}
	if !differs {
		t.Error("the seed should change the split")
	}

	// Adding a scenario to a group must not move the existing ones around
	// more than the group's new size requires: the new member can only
	// displace, not reshuffle. With the same group size the split is identical.
	more := suiteOf(t, "ta", "ta", "ta", "ta", "ta", "ta", "tb", "tb", "tb", "tb", "")
	c := SplitScenarios(more, 0.4, 1)
	heldA := map[string]bool{}
	for _, id := range a.Holdout {
		heldA[id] = true
	}
	for _, id := range c.Holdout {
		if !heldA[id] {
			t.Errorf("adding a scenario of another group moved %s into the held-out set", id)
		}
	}
}

func TestSplitWithoutHoldout(t *testing.T) {
	s := suiteOf(t, "ta", "ta", "tb", "tb")
	if sp := SplitScenarios(s, 0, 1); len(sp.Holdout) != 0 || len(sp.Train) != 4 {
		t.Fatalf("holdout 0 must keep everything in training: %+v", sp)
	}
}

// sum builds a Summary with the given passes out of n trials.
func sum(passes, n int) report.Summary {
	s := report.Summary{Trials: n, Passes: passes}
	if n > 0 {
		s.PassRate = float64(passes) / float64(n)
	}
	return s
}

func res(name string, trainPasses, holdPasses int) Result {
	return Result{Variant: Variant{Name: name}, Train: sum(trainPasses, 100), Holdout: sum(holdPasses, 100)}
}

var opts = Options{Alpha: 0.05, MinDelta: 0.05}

func TestAnalyzeConfirmedWinner(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 50, 50), res("good", 80, 78)}, opts)
	r := a.Rows[1]
	if r.Verdict != Better || r.TrainOnly || !a.Confirmed || a.BestOnTrain != "good" {
		t.Fatalf("got %+v / %+v", r, a)
	}
	if !strings.HasPrefix(a.Recommendation, "Use good") {
		t.Errorf("recommendation = %q", a.Recommendation)
	}
}

func TestAnalyzeOverfitting(t *testing.T) {
	// Wins on the scenarios it was ranked on, no better on the held-out ones.
	a := Analyze([]Result{res(BaselineName, 50, 50), res("lucky", 80, 51)}, opts)
	r := a.Rows[1]
	if r.Verdict == Better || !r.TrainOnly || a.Confirmed {
		t.Fatalf("a train-only gain must not be confirmed: %+v", r)
	}
	if !strings.Contains(a.Recommendation, "do not confirm") || a.BestOnTrain != "lucky" {
		t.Errorf("recommendation = %q", a.Recommendation)
	}
}

func TestAnalyzeIgnoresGainsBelowMinDelta(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 90, 90), res("tiny", 92, 92)}, opts)
	if a.BestOnTrain != BaselineName || a.Confirmed || !strings.Contains(a.Recommendation, "Keep the current") {
		t.Fatalf("a 2 pp gain is noise, got %+v", a)
	}
}

func TestAnalyzeTiesGoToBaseline(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 70, 70), res("same", 70, 70)}, opts)
	if a.BestOnTrain != BaselineName {
		t.Fatalf("ties must go to the baseline, got %s", a.BestOnTrain)
	}
}

func TestAnalyzeWorse(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 90, 90), res("concise", 40, 45)}, opts)
	if r := a.Rows[1]; r.Verdict != Worse || r.HoldoutDelta > -0.4 {
		t.Fatalf("got %+v", r)
	}
}

func TestAnalyzeHolmCorrectsAcrossVariants(t *testing.T) {
	// 20 variants, each 18/30 against a baseline of 10/30 on held-out (raw p = 0.035, Holm x20 = 0.69). Taken
	// alone each looks significant; among 20 tries one of them would by luck.
	base := Result{Variant: Variant{Name: BaselineName}, Train: sum(50, 100), Holdout: sum(10, 30)}
	rs := []Result{base}
	for i := range 20 {
		rs = append(rs, Result{Variant: Variant{Name: fmt.Sprintf("v%d", i)}, Train: sum(70, 100), Holdout: sum(18, 30)})
	}
	if raw := stats.FisherGreater(10, 30, 18, 30); raw >= opts.Alpha {
		t.Fatalf("test setup: raw p = %.3f should be significant on its own", raw)
	}
	a := Analyze(rs, opts)
	for _, r := range a.Rows[1:] {
		if r.Verdict == Better {
			t.Fatalf("%s: Holm correction over 20 variants must remove this verdict (p = %.3f)", r.Variant.Name, r.P)
		}
	}
	if a.Confirmed {
		t.Error("nothing should be confirmed")
	}
	// The same result with a single variant is significant.
	if one := Analyze(rs[:2], opts); one.Rows[1].Verdict != Better {
		t.Errorf("with one variant the same numbers should be better, got %+v", one.Rows[1])
	}
}

func TestAnalyzeWithoutHoldout(t *testing.T) {
	b := Result{Variant: Variant{Name: BaselineName}, Train: sum(50, 100)}
	v := Result{Variant: Variant{Name: "v"}, Train: sum(80, 100)}
	a := Analyze([]Result{b, v}, opts)
	if a.Rows[1].Verdict != NoHoldout || a.Confirmed || a.Rows[1].TrainOnly {
		t.Fatalf("got %+v", a.Rows[1])
	}
	if !strings.Contains(a.Recommendation, "no held-out set") {
		t.Errorf("recommendation = %q", a.Recommendation)
	}
}

func TestWriteText(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 50, 50), res("lucky", 80, 51)}, opts)
	var b strings.Builder
	a.WriteText(&b, Split{Train: []string{"a", "b"}, Holdout: []string{"c"}})
	for _, want := range []string{"2 for ranking, 1 held out", "(c)", "lucky", "train gain only", "baseline"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("output missing %q:\n%s", want, b.String())
		}
	}
	// 100 held-out trials: no small-sample note.
	if strings.Contains(b.String(), "note:") {
		t.Errorf("unexpected note:\n%s", b.String())
	}
	small := Analyze([]Result{
		{Variant: Variant{Name: BaselineName}, Train: sum(5, 10), Holdout: sum(5, 10)},
		{Variant: Variant{Name: "v"}, Train: sum(5, 10), Holdout: sum(5, 10)},
	}, opts)
	b.Reset()
	small.WriteText(&b, Split{})
	if !strings.Contains(b.String(), "only 10 trials") {
		t.Errorf("missing small-sample note:\n%s", b.String())
	}
}

// seen records which description of tool "ta" each request carried.
type seen struct {
	mu     sync.Mutex
	byDesc map[string]int
	calls  atomic.Int32
	budget int32 // refuse requests beyond this many, 0 for no limit
}

func (s *seen) Name() string { return "seen" }

func (s *seen) Complete(_ context.Context, req provider.Request) (provider.Response, error) {
	if n := s.calls.Add(1); s.budget > 0 && n > s.budget {
		return provider.Response{}, provider.ErrBudgetExhausted
	}
	s.mu.Lock()
	s.byDesc[req.Tools[0].Description]++
	s.mu.Unlock()
	if req.Oracle == nil {
		return provider.Response{Text: "ok"}, nil
	}
	return provider.Response{ToolCalls: []provider.ToolCall{*req.Oracle}}, nil
}

func TestEvaluateAppliesVariantsAndSplits(t *testing.T) {
	s := suiteOf(t, "ta", "ta", "tb", "tb")
	sp := SplitScenarios(s, 0.5, 1)
	p := &seen{byDesc: map[string]int{}}
	variants := []Variant{{Name: "reworded", Descriptions: map[string]string{"ta": "Reworded a"}}}
	rs, err := Evaluate(context.Background(), p, s, variants, sp, runner.Config{Runs: 3})
	if err != nil {
		t.Fatal(err)
	}
	if len(rs) != 2 || rs[0].Variant.Name != BaselineName || rs[1].Variant.Name != "reworded" {
		t.Fatalf("baseline must come first: %+v", rs)
	}
	if p.byDesc["Tool a"] != 12 || p.byDesc["Reworded a"] != 12 {
		t.Errorf("each run sends all 4 scenarios x 3 runs with its own description, got %v", p.byDesc)
	}
	for _, r := range rs {
		if r.Train.Trials != len(sp.Train)*3 || r.Holdout.Trials != len(sp.Holdout)*3 {
			t.Errorf("%s: %d train and %d held-out trials, want %d and %d", r.Variant.Name,
				r.Train.Trials, r.Holdout.Trials, len(sp.Train)*3, len(sp.Holdout)*3)
		}
		if len(r.Scenarios) != 4 {
			t.Errorf("%s: %d scenario summaries, want 4", r.Variant.Name, len(r.Scenarios))
		}
	}
}

func TestEvaluateUnknownToolInVariant(t *testing.T) {
	s := suiteOf(t, "ta", "ta")
	p := &seen{byDesc: map[string]int{}}
	_, err := Evaluate(context.Background(), p, s, []Variant{{Name: "bad", Descriptions: map[string]string{"nope": "x"}}},
		Split{}, runner.Config{Runs: 1})
	if err == nil || !strings.Contains(err.Error(), "bad") {
		t.Fatalf("want an error naming the variant, got %v", err)
	}
}

func TestEvaluateDropsVariantCutShortByBudget(t *testing.T) {
	s := suiteOf(t, "ta", "ta", "tb", "tb") // 4 scenarios x 5 runs = 20 requests per variant
	p := &seen{byDesc: map[string]int{}, budget: 30}
	variants := []Variant{{Name: "v1", Descriptions: map[string]string{"ta": "x"}}, {Name: "v2", Descriptions: map[string]string{"ta": "y"}}}
	rs, err := Evaluate(context.Background(), p, s, variants, SplitScenarios(s, 0.5, 1), runner.Config{Runs: 5})
	if !errors.Is(err, provider.ErrBudgetExhausted) {
		t.Fatalf("want ErrBudgetExhausted, got %v", err)
	}
	if len(rs) != 1 || rs[0].Variant.Name != BaselineName {
		t.Fatalf("only the finished baseline may be returned, a half-run variant is not comparable: %+v", rs)
	}
}

func TestMarkIncompleteWithdrawsRecommendation(t *testing.T) {
	a := Analyze([]Result{res(BaselineName, 50, 50)}, opts)
	a.MarkIncomplete(1, 4)
	if !a.Incomplete || a.Confirmed || strings.Contains(a.Recommendation, "Keep the current") ||
		!strings.Contains(a.Recommendation, "0 of 3 variants") {
		t.Errorf("got %+v", a)
	}
}

func TestWriteTextWithoutHoldout(t *testing.T) {
	b0 := Result{Variant: Variant{Name: BaselineName}, Train: sum(50, 100)}
	v := Result{Variant: Variant{Name: "v"}, Train: sum(51, 100)}
	a := Analyze([]Result{b0, v}, opts)
	var b strings.Builder
	a.WriteText(&b, Split{Train: []string{"a"}})
	out := b.String()
	if strings.Contains(out, "+0 pp") || strings.Contains(out, "1.000") {
		t.Errorf("held-out columns must be empty without a held-out set:\n%s", out)
	}
	if !strings.Contains(out, "not protected against overfitting") {
		t.Errorf("missing overfitting warning:\n%s", out)
	}
	(Analysis{}).WriteText(&b, Split{}) // must not panic
}
