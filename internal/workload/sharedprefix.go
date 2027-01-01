package workload

import (
	"fmt"
	"math/rand/v2"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

// SharedPrefix simulates many agents, each with its own long system prompt, answering one-off questions: lots of sharing across sessions, none within one.
type SharedPrefix struct {
	cfg     Config
	prompts []string // one system prompt per agent; agent 0 is the most popular when Zipf is set
}

// NewSharedPrefix returns a shared-system-prompt workload with cfg.Agents agents.
func NewSharedPrefix(cfg Config) (*SharedPrefix, error) {
	if cfg.Agents < 1 {
		return nil, fmt.Errorf("shared-prefix: need at least 1 agent, got %d", cfg.Agents)
	}
	if err := checkZipf(cfg.Zipf); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(3, 4)) // fixed seed: every run gets the same agents
	prompts := make([]string, cfg.Agents)
	for i := range prompts {
		// the agent number comes first, so two agents' prompts share nothing a cache could reuse
		prompts[i] = fmt.Sprintf("You are agent %d. ", i) + Text(rng, cfg.SystemTokens)
	}
	return &SharedPrefix{cfg: cfg, prompts: prompts}, nil
}

func (w *SharedPrefix) Name() string { return "shared-prefix" }

// NewSession is one question to one agent, picked by popularity.
func (w *SharedPrefix) NewSession(_ int, rng *rand.Rand) Session {
	agent := pick(rng, len(w.prompts), w.cfg.Zipf)
	return OneShot([]openai.Message{
		{Role: "system", Content: openai.Content(w.prompts[agent])},
		{Role: "user", Content: openai.Content(Text(rng, w.cfg.UserTokens))},
	})
}

// checkZipf accepts 0 (every item equally popular) or an exponent above 1, which rand.NewZipf requires.
func checkZipf(s float64) error {
	if s != 0 && s <= 1 {
		return fmt.Errorf("zipf exponent must be 0 (uniform) or above 1, got %v", s)
	}
	return nil
}

// pick returns an index below n: uniform when s is 0, else Zipf-distributed so index 0 is the most popular.
func pick(rng *rand.Rand, n int, s float64) int {
	if s == 0 || n == 1 {
		return rng.IntN(n)
	}
	return int(rand.NewZipf(rng, s, 1, uint64(n-1)).Uint64())
}
