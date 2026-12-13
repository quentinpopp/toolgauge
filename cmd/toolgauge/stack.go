package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"time"

	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/provider/cache"
	"github.com/quentinpopp/toolgauge/internal/provider/cohere"
	"github.com/quentinpopp/toolgauge/internal/provider/limit"
	"github.com/quentinpopp/toolgauge/internal/provider/mock"
	"github.com/quentinpopp/toolgauge/internal/runner"
)

// providerFlags are the flags that choose and configure the model provider.
// run and tune share them, so both behave the same way.
type providerFlags struct {
	cfg          runner.Config
	providerName string
	rateLimit    float64
	maxRequests  int
	cacheDir     string
	noCache      bool
	mock         mock.Config
}

func (f *providerFlags) register(fs *flag.FlagSet, defaultRuns int) {
	f.mock = mock.DefaultConfig()
	fs.StringVar(&f.providerName, "provider", "mock", "model provider: mock or cohere")
	fs.StringVar(&f.cfg.Model, "model", "", "model name passed to the provider")
	fs.IntVar(&f.cfg.Runs, "runs", defaultRuns, "repetitions per scenario")
	fs.IntVar(&f.cfg.Concurrency, "concurrency", 8, "parallel requests")
	fs.DurationVar(&f.cfg.Timeout, "timeout", 60*time.Second, "timeout per attempt")
	fs.IntVar(&f.cfg.MaxRetries, "retries", 3, "retries for retryable errors and timeouts")
	fs.Uint64Var(&f.cfg.Seed, "seed", 1, "seed for reproducible runs")
	fs.Float64Var(&f.rateLimit, "rate-limit", -1, "max requests per minute (default: 20 for cohere, none for mock; 0 disables)")
	fs.IntVar(&f.maxRequests, "max-requests", 0, "stop after this many API requests, retries included (0: no limit)")
	fs.StringVar(&f.cacheDir, "cache-dir", ".toolgauge-cache", "cache responses of real providers here")
	fs.BoolVar(&f.noCache, "no-cache", false, "always call the provider, ignoring the cache")
	fs.Float64Var(&f.mock.Temperature, "mock-temperature", f.mock.Temperature, "mock: softmax temperature")
	fs.Float64Var(&f.mock.ArgErrorRate, "mock-arg-error-rate", f.mock.ArgErrorRate, "mock: chance each argument is wrong")
	fs.Float64Var(&f.mock.FailureRate, "mock-failure-rate", f.mock.FailureRate, "mock: chance a request fails transiently")
	fs.DurationVar(&f.mock.Latency, "mock-latency", 0, "mock: simulated latency per request")
}

func (f *providerFlags) validate() error {
	if err := f.cfg.Validate(); err != nil {
		return err
	}
	if f.maxRequests < 0 {
		return errors.New("max-requests must not be negative")
	}
	return nil
}

// stack is the provider as the runner sees it, with the layers it was built
// from, so callers can read request and cache counts afterwards.
type stack struct {
	p         provider.Provider
	limited   *limit.Provider
	cached    *cache.Provider // nil when caching is off
	cfg       runner.Config
	perMinute float64
	real      bool // talks to a paid API
}

// build assembles the provider stack, from the outside in: cache, then rate
// limit and budget, then the API. Cached answers skip the limits and cost
// nothing.
func (f *providerFlags) build() (*stack, error) {
	st := &stack{cfg: f.cfg, perMinute: f.rateLimit}
	var base provider.Provider
	switch f.providerName {
	case "mock":
		base = mock.New(f.mock)
		if st.perMinute < 0 {
			st.perMinute = 0
		}
	case "cohere":
		c, err := cohere.New(cohere.Config{APIKey: os.Getenv("COHERE_API_KEY")})
		if err != nil {
			return nil, err
		}
		base, st.real = c, true
		if st.cfg.Model == "" {
			st.cfg.Model = cohere.DefaultModel
		}
		if st.perMinute < 0 {
			st.perMinute = 20 // Cohere's trial limit for chat models
		}
	default:
		return nil, fmt.Errorf("unknown provider %q (available: mock, cohere)", f.providerName)
	}
	st.limited = limit.Wrap(base, st.perMinute, f.maxRequests)
	st.p = st.limited
	if st.real && !f.noCache && f.cacheDir != "" {
		c, err := cache.Wrap(st.limited, f.cacheDir)
		if err != nil {
			return nil, err
		}
		st.cached, st.p = c, c
	}
	return st, nil
}

// announce prints what a run against a paid API is about to do, including
// the worst-case duration, before the first request is sent.
func (st *stack) announce(w io.Writer, trials int) {
	if !st.real {
		return
	}
	fmt.Fprintf(w, "%s · model %s · %d trials", st.p.Name(), st.cfg.Model, trials)
	if st.perMinute > 0 {
		d := time.Duration(float64(trials) / st.perMinute * float64(time.Minute))
		fmt.Fprintf(w, " · at most %.0f requests/min, so up to %s if nothing is cached", st.perMinute, d.Round(time.Second))
	}
	fmt.Fprint(w, "\n\n")
}

// cacheHits returns how many answers came from the cache.
func (st *stack) cacheHits() int64 {
	if st.cached == nil {
		return 0
	}
	h, _ := st.cached.Stats()
	return h
}
