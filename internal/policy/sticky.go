package policy

import "github.com/brandonviaje/bvLLM/internal/backend"

// Sticky sends every request in a session (X-Session-ID) to the same backend. TODO(week 1): see TODO.md.
type Sticky struct{}

// NewSticky returns a sticky-session policy.
func NewSticky() (*Sticky, error) {
	return nil, notImplemented("sticky", "internal/policy/sticky.go")
}

func (p *Sticky) Name() string { return "sticky" }

func (p *Sticky) Pick(req *Request, backends []*backend.Backend) *backend.Backend {
	return nil // TODO(week 1)
}

func (p *Sticky) Observe(*Request, *backend.Backend, *Result) {}
