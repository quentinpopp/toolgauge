// Package tune compares alternative wordings of tool descriptions.
//
// Picking the best of several wordings on the same scenarios that were used
// to compare them is a recipe for overfitting: with enough variants one of
// them looks good by luck. tune therefore splits the scenarios into a
// training set, on which variants are ranked, and a held-out set, which is
// only used to check whether the winner's gain is real.
package tune

import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"os"
	"sort"

	"gopkg.in/yaml.v3"

	"github.com/quentinpopp/toolgauge/internal/provider"
	"github.com/quentinpopp/toolgauge/internal/report"
	"github.com/quentinpopp/toolgauge/internal/runner"
	"github.com/quentinpopp/toolgauge/internal/spec"
)

// BaselineName is the name of the unchanged suite, which every variant is
// compared against.
const BaselineName = "baseline"

// Variant is a named set of replacement tool descriptions. Tools it does not
// mention keep the description from the suite.
type Variant struct {
	Name         string            `json:"name"`
	Descriptions map[string]string `json:"descriptions,omitempty"`
}

// LoadVariants reads a YAML file of the form
//
//	concise:
//	  create_issue: Create an issue.
//	detailed:
//	  create_issue: Create an issue ...
//
// and returns the variants in file order.
func LoadVariants(path string) ([]Variant, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return ParseVariants(data)
}

// ParseVariants parses the variants format. See LoadVariants.
func ParseVariants(data []byte) ([]Variant, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("parse variants: %w", err)
	}
	if len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return nil, errors.New("variants: expected a mapping of variant name to tool descriptions")
	}
	m := doc.Content[0]
	var out []Variant
	for i := 0; i+1 < len(m.Content); i += 2 {
		name := m.Content[i].Value
		var d map[string]string
		if err := m.Content[i+1].Decode(&d); err != nil {
			return nil, fmt.Errorf("variants: %q must map tool names to descriptions: %w", name, err)
		}
		out = append(out, Variant{Name: name, Descriptions: d})
	}
	if err := CheckVariants(out); err != nil {
		return nil, err
	}
	return out, nil
}

// CheckVariants rejects variant lists that cannot be compared: none at all,
// a variant named like the baseline, duplicate or empty names, and variants
// that change nothing. Tool names are checked against the suite by
// spec.Suite.WithDescriptions.
func CheckVariants(vs []Variant) error {
	if len(vs) == 0 {
		return errors.New("variants: no variants defined")
	}
	seen := map[string]bool{}
	for _, v := range vs {
		switch {
		case v.Name == "":
			return errors.New("variants: a variant has no name")
		case v.Name == BaselineName:
			return fmt.Errorf("variants: %q is reserved for the unchanged suite", BaselineName)
		case seen[v.Name]:
			return fmt.Errorf("variants: %q is defined twice", v.Name)
		case len(v.Descriptions) == 0:
			return fmt.Errorf("variants: %q changes no descriptions", v.Name)
		}
		seen[v.Name] = true
	}
	return nil
}

// Split divides scenario IDs into a training and a held-out set.
type Split struct {
	Train   []string `json:"train"`
	Holdout []string `json:"holdout"`
}

// SplitScenarios holds out roughly the given fraction of scenarios.
//
// Scenarios are grouped by the tool they expect (calls where no tool is the
// right answer form their own group) and every group is split on its own, so
// the held-out set covers the same tools as the training set instead of
// whatever a random split happens to leave. A group with a single scenario
// stays in training. Within a group the choice depends only on the scenario
// ID and the seed, so adding a scenario does not reshuffle the others.
func SplitScenarios(s *spec.Suite, holdout float64, seed uint64) Split {
	var order []string
	groups := map[string][]string{}
	for _, sc := range s.Scenarios {
		key := sc.Expect.Tool
		if sc.Expect.NoTool {
			key = "\x00no_tool"
		}
		if _, ok := groups[key]; !ok {
			order = append(order, key)
		}
		groups[key] = append(groups[key], sc.ID)
	}
	held := map[string]bool{}
	for _, key := range order {
		ids := append([]string(nil), groups[key]...)
		n := len(ids)
		if n < 2 || holdout <= 0 {
			continue
		}
		sort.Slice(ids, func(i, j int) bool { return hash(seed, ids[i]) < hash(seed, ids[j]) })
		k := int(math.Round(float64(n) * holdout))
		k = min(max(k, 1), n-1) // at least one on each side
		for _, id := range ids[:k] {
			held[id] = true
		}
	}
	var sp Split
	for _, sc := range s.Scenarios {
		if held[sc.ID] {
			sp.Holdout = append(sp.Holdout, sc.ID)
		} else {
			sp.Train = append(sp.Train, sc.ID)
		}
	}
	return sp
}

func hash(seed uint64, id string) uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "%d/%s", seed, id)
	return h.Sum64()
}

// Result is how one variant did on each side of the split.
type Result struct {
	Variant Variant        `json:"variant"`
	Train   report.Summary `json:"train"`
	Holdout report.Summary `json:"holdout"`
	// Scenarios lists every scenario of the variant, for diagnosing a loss.
	Scenarios []report.ScenarioSummary `json:"scenarios"`
}

// Evaluate runs the unchanged suite and then every variant, and returns one
// Result per run, baseline first. All runs use the same seed.
//
// If the run is stopped (cancelled, or out of request budget), Evaluate
// returns the variants completed so far together with the reason. A variant
// that was cut short is dropped: its pass rate would not be comparable.
func Evaluate(ctx context.Context, p provider.Provider, s *spec.Suite, variants []Variant, split Split, cfg runner.Config) ([]Result, error) {
	held := map[string]bool{}
	for _, id := range split.Holdout {
		held[id] = true
	}
	all := append([]Variant{{Name: BaselineName}}, variants...)
	var results []Result
	for _, v := range all {
		vs, err := s.WithDescriptions(v.Descriptions)
		if err != nil {
			return results, fmt.Errorf("variant %q: %w", v.Name, err)
		}
		trials, runErr := runner.Run(ctx, p, vs, cfg)
		if runErr != nil {
			return results, runErr
		}
		var train, hold []runner.Trial
		for _, t := range trials {
			if held[t.Scenario] {
				hold = append(hold, t)
			} else {
				train = append(train, t)
			}
		}
		r := Result{Variant: v}
		r.Train, _ = report.Build(train)
		r.Holdout, _ = report.Build(hold)
		_, r.Scenarios = report.Build(trials)
		results = append(results, r)
	}
	return results, nil
}
