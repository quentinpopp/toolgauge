// Command toolgauge tests whether AI agents use their tools correctly.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"time"

	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/report"
	"github.com/quentinpopp/toolgauge/internal/runner"
	"github.com/quentinpopp/toolgauge/internal/spec"
	"github.com/quentinpopp/toolgauge/internal/tune"
)

// Exit codes. CI treats 1 as "quality got worse" and 2 as "toolgauge or its
// input is broken", so the two can be told apart.
const (
	exitOK         = 0
	exitRegression = 1
	exitError      = 2
)

var version = "dev"

const usage = `toolgauge tests whether AI agents use their tools correctly.

Usage:
  toolgauge validate <suite.yaml>
  toolgauge run [flags] <suite.yaml>
  toolgauge tune --variants <variants.yaml> [flags] <suite.yaml>
  toolgauge compare [flags] <baseline.json> <current.json>
  toolgauge mcp [flags]          serve the commands as an MCP server on stdio
  toolgauge version

Run "toolgauge <command> -h" for the flags of a command.
`

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	os.Exit(run(ctx, os.Args[1:], os.Stdout, os.Stderr))
}

func run(ctx context.Context, args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return exitError
	}
	var err error
	code := exitOK
	switch args[0] {
	case "validate":
		err = cmdValidate(args[1:], stdout, stderr)
	case "run":
		err = cmdRun(ctx, args[1:], stdout, stderr)
	case "mcp":
		err = cmdMCP(ctx, args[1:], os.Stdin, stdout, stderr)
	case "tune":
		err = cmdTune(ctx, args[1:], stdout, stderr)
	case "compare":
		code, err = cmdCompare(args[1:], stdout, stderr)
	case "version":
		fmt.Fprintln(stdout, version)
	case "-h", "--help", "help":
		fmt.Fprint(stdout, usage)
	default:
		err = fmt.Errorf("unknown command %q\n\n%s", args[0], usage)
	}
	if err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stderr, "error:", err)
		}
		return exitError
	}
	return code
}

func cmdValidate(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("validate needs exactly one suite file")
	}
	s, err := spec.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "ok: %s, %d tools, %d scenarios\n", s.Name, len(s.Tools), len(s.Scenarios))
	return nil
}

func cmdRun(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var pf providerFlags
	pf.register(fs, 20)
	descriptions := fs.String("descriptions", "", "YAML file mapping tool names to alternative descriptions")
	out := fs.String("out", "", "write the full report as JSON to this file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("run needs exactly one suite file")
	}
	if err := pf.validate(); err != nil {
		return err
	}
	s, err := spec.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	if *descriptions != "" {
		d, err := spec.LoadDescriptions(*descriptions)
		if err != nil {
			return err
		}
		if s, err = s.WithDescriptions(d); err != nil {
			return err
		}
	}
	st, err := pf.build()
	if err != nil {
		return err
	}

	planned := len(s.Scenarios) * st.cfg.Runs
	st.announce(stdout, planned)

	trials, runErr := runner.Run(ctx, st.p, s, st.cfg)
	stopped := ctx.Err() != nil || errors.Is(runErr, provider.ErrBudgetExhausted)
	if runErr != nil && !stopped {
		return runErr
	}
	// A stopped run still produces a report of the trials that finished,
	// so tokens already paid for are not thrown away.
	r := newReport(s, st, st.cfg, trials, runErr)
	r.WriteText(stdout)
	if *out != "" {
		if err := r.Save(*out); err != nil {
			return err
		}
		fmt.Fprintf(stdout, "\nreport written to %s\n", *out)
	}
	if runErr != nil {
		return fmt.Errorf("run stopped after %d of %d trials: %w", len(trials), planned, runErr)
	}
	return nil
}

func cmdTune(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("tune", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var pf providerFlags
	pf.register(fs, 10)
	variantsFile := fs.String("variants", "", "YAML file with the description variants to try (required)")
	holdout := fs.Float64("holdout", 0.3, "fraction of scenarios held out to confirm the winner (0 disables)")
	out := fs.String("out", "", "write the full result as JSON to this file")
	var opt tune.Options
	fs.Float64Var(&opt.Alpha, "alpha", 0.05, "significance level after Holm correction")
	fs.Float64Var(&opt.MinDelta, "min-delta", 0.05, "ignore held-out differences smaller than this fraction")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("tune needs exactly one suite file")
	}
	if *variantsFile == "" {
		return errors.New("tune needs --variants")
	}
	if *holdout < 0 || *holdout >= 1 {
		return errors.New("holdout must be at least 0 and below 1")
	}
	if err := pf.validate(); err != nil {
		return err
	}
	s, err := spec.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	variants, err := tune.LoadVariants(*variantsFile)
	if err != nil {
		return err
	}
	// Fail before spending anything if a variant names a tool that is not there.
	for _, v := range variants {
		if _, err := s.WithDescriptions(v.Descriptions); err != nil {
			return fmt.Errorf("variant %q: %w", v.Name, err)
		}
	}
	split := tune.SplitScenarios(s, *holdout, pf.cfg.Seed)
	if *holdout > 0 && len(split.Holdout) == 0 {
		return errors.New("no scenarios can be held out: it takes at least two scenarios that expect the same tool; " +
			"add scenarios or use --holdout 0 and accept that the result is not protected against overfitting")
	}
	st, err := pf.build()
	if err != nil {
		return err
	}

	planned := (len(variants) + 1) * len(s.Scenarios) * st.cfg.Runs
	st.announce(stdout, planned)

	results, runErr := tune.Evaluate(ctx, st.p, s, variants, split, st.cfg)
	stopped := ctx.Err() != nil || errors.Is(runErr, provider.ErrBudgetExhausted)
	if runErr != nil && !stopped {
		return runErr
	}
	if len(results) == 0 {
		return fmt.Errorf("stopped before the baseline finished: %w", runErr)
	}
	a := tune.Analyze(results, opt)
	if runErr != nil {
		a.MarkIncomplete(len(results), len(variants)+1)
	}
	o := tune.Output{
		Suite: s.Name, Provider: st.p.Name(), Model: st.cfg.Model, Runs: st.cfg.Runs, Seed: st.cfg.Seed,
		Split: split, Analysis: a, Incomplete: runErr != nil,
		Requests: st.limited.Sent(), CacheHits: st.cacheHits(),
	}
	fmt.Fprintf(stdout, "suite %s · provider %s · %d runs per scenario\n\n", s.Name, st.p.Name(), st.cfg.Runs)
	if runErr != nil {
		fmt.Fprintf(stdout, "INCOMPLETE: stopped after %d of %d runs (baseline included), the rest were not run\n\n",
			len(results), len(variants)+1)
	}
	a.WriteText(stdout, split)
	if st.real {
		fmt.Fprintf(stdout, "\nrequests: %d sent, %d from cache\n", o.Requests, o.CacheHits)
	}
	if *out != "" {
		if err := o.Save(*out); err != nil {
			return err
		}
		fmt.Fprintf(stdout, "\nresult written to %s\n", *out)
	}
	if runErr != nil {
		return fmt.Errorf("tune stopped: %w", runErr)
	}
	return nil
}

func cmdCompare(args []string, stdout, stderr io.Writer) (int, error) {
	fs := flag.NewFlagSet("compare", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var opt report.CompareOptions
	fs.Float64Var(&opt.Alpha, "alpha", 0.05, "significance level after Holm correction")
	fs.Float64Var(&opt.MinDelta, "min-delta", 0.05, "ignore changes smaller than this fraction")
	if err := fs.Parse(args); err != nil {
		return exitError, err
	}
	if fs.NArg() != 2 {
		return exitError, errors.New("compare needs a baseline and a current report")
	}
	base, err := report.Load(fs.Arg(0))
	if err != nil {
		return exitError, err
	}
	cur, err := report.Load(fs.Arg(1))
	if err != nil {
		return exitError, err
	}
	if base.Suite != cur.Suite {
		fmt.Fprintf(stderr, "warning: comparing different suites (%s vs %s)\n", base.Suite, cur.Suite)
	}
	c := report.Compare(base, cur, opt)
	c.WriteText(stdout)
	if c.Regressed() {
		fmt.Fprintln(stdout, "\nregression detected")
		return exitRegression, nil
	}
	fmt.Fprintln(stdout, "\nno regression")
	return exitOK, nil
}

// newReport builds the report of a run, complete or not.
func newReport(s *spec.Suite, st *stack, cfg runner.Config, trials []runner.Trial, runErr error) *report.Report {
	r := &report.Report{
		Suite: s.Name, Provider: st.p.Name(), Model: cfg.Model, Runs: cfg.Runs,
		Seed: cfg.Seed, CreatedAt: time.Now().UTC(), Trials: trials,
		Incomplete: runErr != nil, Requests: st.limited.Sent(), CacheHits: st.cacheHits(),
	}
	r.Total, r.Scenarios = report.Build(trials)
	r.AddFingerprints(s)
	return r
}
