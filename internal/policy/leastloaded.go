package policy

import (
	"math"
	"math/rand/v2"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// LeastLoaded picks backend w the fewest queued prefill tokens, then the fewest requests in flight
type LeastLoaded struct {
}

// NewLeastLoaded returns a least-loaded policy
func NewLeastLoaded() (*LeastLoaded, error) {
	return &LeastLoaded{}, nil
}

func (p *LeastLoaded) Name() string { return "least-loaded" }

func (p *LeastLoaded) Pick(req *Request, backends []*backend.Backend) *backend.Backend {

	var ties []*backend.Backend
	minTokens := int64(math.MaxInt64)
	minInFlight := int64(math.MaxInt64)

	for _, b := range backends {

		tokens := b.QueuedPrefillTokens()
		inFlight := b.InFlight()

		// strictly better than the best so far: start new tie group
		if tokens < minTokens || (tokens == minTokens && inFlight < minInFlight) {
			minTokens, minInFlight = tokens, inFlight
			ties = ties[:0]
			ties = append(ties, b)
		} else if tokens == minTokens && inFlight == minInFlight {
			// equal on both signals: tie
			ties = append(ties, b)
		}
	}
	return ties[rand.IntN(len(ties))] // select random backend from ties
}

func (p *LeastLoaded) Observe(*Request, *backend.Backend, *Result) {}
