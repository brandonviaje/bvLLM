package policy

import "github.com/brandonviaje/bvLLM/internal/backend"

// LeastLoaded sends each request to the backend with the least work outstanding. TODO(week 1): see TODO.md.
type LeastLoaded struct{}

// NewLeastLoaded returns a least-loaded policy.
func NewLeastLoaded() (*LeastLoaded, error) {
	return nil, notImplemented("least-loaded", "internal/policy/leastloaded.go")
}

func (p *LeastLoaded) Name() string { return "least-loaded" }

func (p *LeastLoaded) Pick(req *Request, backends []*backend.Backend) *backend.Backend {
	return nil // TODO(week 1)
}

func (p *LeastLoaded) Observe(*Request, *backend.Backend, *Result) {}
