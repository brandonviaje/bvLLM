package policy

import (
	"hash/fnv"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// Sticky sends every request in a session (X-Session-ID) to the same backend
type Sticky struct {
	fallback *RoundRobin
}

// NewSticky returns a sticky-session policy.
func NewSticky() (*Sticky, error) {
	return &Sticky{fallback: NewRoundRobin()}, nil
}

func (p *Sticky) Name() string { return "sticky" }

func (p *Sticky) Pick(req *Request, backends []*backend.Backend) *backend.Backend {

	sessionID := req.SessionID

	// if no SessionID, fall back to round-robin
	if sessionID == "" {
		return p.fallback.Pick(req, backends)
	}

	// hash sessionID
	hash := fnv.New64a()
	hash.Write([]byte(sessionID))
	return backends[hash.Sum64()%uint64(len(backends))]
}

func (p *Sticky) Observe(*Request, *backend.Backend, *Result) {}
