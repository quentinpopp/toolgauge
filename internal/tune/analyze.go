package tune

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"text/tabwriter"

	"github.com/quentinpopp/toolgauge/internal/report"
	"github.com/quentinpopp/toolgauge/internal/stats"
)

// Options decide what counts as a real difference. They mean the same as the
// options of compare.
type Options struct {
	Alpha    float64
	MinDelta float64
}

// Verdict is the held-out verdict for one variant against the baseline.
type Verdict string

const (
	Better Verdict = "better"
	Same   Verdict = "same"
	Worse  Verdict = "worse"
	// NoHoldout means there was no held-out set to judge on.
	NoHoldout Verdict = "n/a"
)

// eps absorbs float rounding in pass-rate differences (0.95-0.90 is
// 0.04999999999999993), as in compare.
const eps = 1e-9

// Row is one variant with its comparison against the baseline.
type Row struct {
	Result
	// TrainDelta and HoldoutDelta are pass-rate differences to the baseline,
	// as fractions. Both are zero for the baseline itself.
	TrainDelta   float64 `json:"train_delta"`
	HoldoutDelta float64 `json:"holdout_delta"`
	// P is the Holm-adjusted p-value of the held-out difference, one-sided in
	// the direction of HoldoutDelta, over all variants.
	P       float64 `json:"p"`
	Verdict Verdict `json:"verdict"`
	// TrainOnly is set when the variant gained on the training scenarios but
	// the gain did not show up on the held-out ones: the signature of
	// overfitting or luck.
	TrainOnly bool `json:"train_only,omitempty"`
}

// Analysis is the outcome of a tuning run.
type Analysis struct {
	Rows []Row `json:"rows"`
	// BestOnTrain is the variant with the highest training pass rate, provided
	// it beats the baseline by at least MinDelta; otherwise it is the baseline.
	// Ties go to the earlier variant, so the baseline wins ties.
	BestOnTrain string `json:"best_on_train"`
	// Confirmed is true when BestOnTrain is not the baseline and the held-out
	// scenarios confirm that it is better.
	Confirmed      bool   `json:"confirmed"`
	Recommendation string `json:"recommendation"`
	// Incomplete is set by MarkIncomplete when not every variant was run.
	Incomplete bool `json:"incomplete,omitempty"`
}

// MarkIncomplete records that the run stopped after ran of total runs
// (baseline included). A ranking of the variants that did run says nothing
// about the ones that did not, so the recommendation is withdrawn.
func (a *Analysis) MarkIncomplete(ran, total int) {
	a.Incomplete = true
	a.Confirmed = false
	a.Recommendation = fmt.Sprintf("Stopped after %d of %d runs (%d of %d variants evaluated). No recommendation: "+
		"the variants that were not run could change the result. Run again to finish; cached answers are not "+
		"sent again.", ran, total, max(ran-1, 0), total-1)
}

// Analyze compares every variant with the first result, the baseline.
//
// Variants are ranked on the training scenarios. The held-out scenarios then
// decide whether a gain is real: each variant gets a one-sided Fisher exact
// test against the baseline, with Holm correction across all variants, since
// trying more variants raises the chance that one looks better by luck.
func Analyze(rs []Result, opt Options) Analysis {
	if len(rs) == 0 {
		return Analysis{}
	}
	base := rs[0]
	rows := make([]Row, len(rs))
	var greater, less []float64
	for i, r := range rs {
		rows[i] = Row{Result: r, Verdict: Same}
		if i == 0 {
			continue
		}
		rows[i].TrainDelta = r.Train.PassRate - base.Train.PassRate
		rows[i].HoldoutDelta = r.Holdout.PassRate - base.Holdout.PassRate
		b, h := base.Holdout, r.Holdout
		greater = append(greater, stats.FisherGreater(b.Passes, b.Trials, h.Passes, h.Trials))
		less = append(less, stats.FisherLess(b.Passes, b.Trials, h.Passes, h.Trials))
	}
	adjGreater, adjLess := stats.Holm(greater), stats.Holm(less)
	for i := 1; i < len(rows); i++ {
		r := &rows[i]
		switch {
		case r.Holdout.Trials == 0 || base.Holdout.Trials == 0:
			r.Verdict = NoHoldout
			r.P = 1
		case adjGreater[i-1] < opt.Alpha && r.HoldoutDelta >= opt.MinDelta-eps:
			r.Verdict, r.P = Better, adjGreater[i-1]
		case adjLess[i-1] < opt.Alpha && -r.HoldoutDelta >= opt.MinDelta-eps:
			r.Verdict, r.P = Worse, adjLess[i-1]
		case r.HoldoutDelta >= 0:
			r.P = adjGreater[i-1]
		default:
			r.P = adjLess[i-1]
		}
		r.TrainOnly = r.TrainDelta >= opt.MinDelta-eps && r.Verdict != Better && r.Verdict != NoHoldout
	}

	best := 0
	for i := range rows {
		if rows[i].Train.PassRate > rows[best].Train.PassRate+eps {
			best = i
		}
	}
	// A variant only becomes a candidate if it beats the baseline by the
	// minimum difference; a gain of a point or two is noise at these sizes.
	if best > 0 && rows[best].TrainDelta < opt.MinDelta-eps {
		best = 0
	}
	a := Analysis{Rows: rows, BestOnTrain: rows[best].Variant.Name}
	a.Confirmed = best > 0 && rows[best].Verdict == Better
	a.Recommendation = recommend(rows, best, opt.MinDelta)
	return a
}

func recommend(rows []Row, best int, minDelta float64) string {
	r := rows[best]
	switch {
	case best == 0:
		s := fmt.Sprintf("No variant beat the baseline by at least %.0f pp on the training scenarios. "+
			"Keep the current descriptions.", minDelta*100)
		if r.Holdout.Trials == 0 {
			s += " There is no held-out set, so this ranking is not protected against overfitting."
		}
		return s
	case r.Verdict == NoHoldout:
		return fmt.Sprintf("%s is best on the training scenarios (%+.0f pp), but there is no held-out set, "+
			"so nothing protects this result against overfitting.", r.Variant.Name, r.TrainDelta*100)
	case r.Verdict == Better:
		return fmt.Sprintf("Use %s: %+.0f pp on the training scenarios, confirmed on held-out scenarios "+
			"(%+.0f pp, p = %s).", r.Variant.Name, r.TrainDelta*100, r.HoldoutDelta*100, pstr(r.P))
	default:
		return fmt.Sprintf("%s is best on the training scenarios (%+.0f pp), but the held-out scenarios do not "+
			"confirm it (%+.0f pp, p = %s). Treat the gain as overfitting or noise, or collect more trials.",
			r.Variant.Name, r.TrainDelta*100, r.HoldoutDelta*100, pstr(r.P))
	}
}

// minHoldoutTrials is the held-out size below which a warning is printed.
// With fewer trials even a large real gain rarely reaches significance.
const minHoldoutTrials = 30

// WriteText prints the split, one row per variant and the recommendation.
func (a Analysis) WriteText(w io.Writer, sp Split) {
	fmt.Fprintf(w, "scenarios: %d for ranking, %d held out for confirmation", len(sp.Train), len(sp.Holdout))
	if n := len(sp.Train) + len(sp.Holdout); len(sp.Holdout) > 0 {
		// Small groups round up (one scenario per side at least), so the
		// actual fraction can differ from --holdout.
		fmt.Fprintf(w, ", %.0f%% (%s)", 100*float64(len(sp.Holdout))/float64(n), join(sp.Holdout))
	}
	fmt.Fprint(w, "\n\n")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "VARIANT\tTRAIN\tΔ TRAIN\tHELD-OUT\tΔ HELD-OUT\tP (HOLM)\tVERDICT")
	for i, r := range a.Rows {
		if i == 0 {
			fmt.Fprintf(tw, "%s\t%s\t–\t%s\t–\t–\t–\n", r.Variant.Name, rate(r.Train), rate(r.Holdout))
			continue
		}
		verdict := string(r.Verdict)
		if r.TrainOnly {
			verdict += " (train gain only)"
		}
		holdDelta, p := fmt.Sprintf("%+.0f pp", r.HoldoutDelta*100), pstr(r.P)
		if r.Verdict == NoHoldout {
			holdDelta, p = "–", "–"
		}
		fmt.Fprintf(tw, "%s\t%s\t%+.0f pp\t%s\t%s\t%s\t%s\n", r.Variant.Name, rate(r.Train),
			r.TrainDelta*100, rate(r.Holdout), holdDelta, p, verdict)
	}
	tw.Flush()
	fmt.Fprintf(w, "\n%s\n", a.Recommendation)
	if len(a.Rows) == 0 {
		return
	}
	if n := a.Rows[0].Holdout.Trials; n > 0 && n < minHoldoutTrials {
		fmt.Fprintf(w, "\nnote: the held-out set has only %d trials per variant. Differences need to be large to\n"+
			"reach significance; raise --runs or add scenarios before trusting a \"same\" verdict.\n", n)
	}
}

func rate(s report.Summary) string {
	if s.Trials == 0 {
		return "–"
	}
	return fmt.Sprintf("%.0f%% (%d/%d)", s.PassRate*100, s.Passes, s.Trials)
}

func pstr(p float64) string {
	if p < 0.001 {
		return "<0.001"
	}
	return fmt.Sprintf("%.3f", p)
}

func join(ids []string) string {
	s := ""
	for i, id := range ids {
		if i > 0 {
			s += ", "
		}
		s += id
	}
	return s
}

// Output is the saved form of a tuning run.
type Output struct {
	Suite    string   `json:"suite"`
	Provider string   `json:"provider"`
	Model    string   `json:"model,omitempty"`
	Runs     int      `json:"runs"`
	Seed     uint64   `json:"seed"`
	Split    Split    `json:"split"`
	Analysis Analysis `json:"analysis"`
	// Incomplete is set when the run stopped before every variant finished.
	Incomplete bool  `json:"incomplete,omitempty"`
	Requests   int64 `json:"requests"`
	CacheHits  int64 `json:"cache_hits,omitempty"`
}

// Save writes the output as indented JSON.
func (o Output) Save(path string) error {
	b, err := json.MarshalIndent(o, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}
