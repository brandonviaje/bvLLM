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
	var bestBackend *backend.Backend
	var score uint64
	var highScore uint64

	// if no SessionID, fall back to round-robin
	if sessionID == "" {
		return p.fallback.Pick(req, backends)
	}

	// rendezvous hashing
	for _, b := range backends {
		hash := fnv.New64a()
		hash.Write([]byte(sessionID))
		hash.Write([]byte{0})
		hash.Write([]byte(b.Name))
		score = mix64(hash.Sum64())

		// keep track of highest score
		if score > highScore {
			bestBackend = b
			highScore = score
		}
	}

	return bestBackend
}

func (p *Sticky) Observe(*Request, *backend.Backend, *Result) {}

// mix64 scrambles x so every input bit affects every output bit
func mix64(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return x
}
