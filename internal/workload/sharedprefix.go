package workload

import "math/rand/v2"

// SharedPrefix simulates agents with long system prompts and no session ID. TODO(week 2): see TODO.md.
type SharedPrefix struct{}

// NewSharedPrefix returns a shared-system-prompt workload.
func NewSharedPrefix(cfg Config) (*SharedPrefix, error) {
	return nil, notImplemented("shared-prefix", "internal/workload/sharedprefix.go")
}

func (w *SharedPrefix) Name() string { return "shared-prefix" }

func (w *SharedPrefix) NewSession(id int, rng *rand.Rand) Session {
	return nil // TODO(week 2)
}
