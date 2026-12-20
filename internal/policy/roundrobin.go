package policy

import (
	"sync/atomic"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// RoundRobin cycles through the backends in order: the baseline to beat, and a template for new policies.
type RoundRobin struct {
	next atomic.Uint64
}

// NewRoundRobin returns a round-robin policy.
func NewRoundRobin() *RoundRobin { return &RoundRobin{} }

func (p *RoundRobin) Name() string { return "round-robin" }

func (p *RoundRobin) Pick(_ *Request, backends []*backend.Backend) *backend.Backend {
	// Add returns the new value; subtract 1 so the first request goes to backend 0.
	i := p.next.Add(1) - 1
	return backends[i%uint64(len(backends))]
}

func (p *RoundRobin) Observe(*Request, *backend.Backend, *Result) {}
