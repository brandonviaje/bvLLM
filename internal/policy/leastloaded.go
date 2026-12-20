package policy

import (
	"math"
	"math/rand/v2"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// LeastLoaded sends each request to the backend with the least work outstanding
type LeastLoaded struct {
}

// NewLeastLoaded returns a least-loaded policy
func NewLeastLoaded() (*LeastLoaded, error) {
	return &LeastLoaded{}, nil
}

func (p *LeastLoaded) Name() string { return "least-loaded" }

func (p *LeastLoaded) Pick(req *Request, backends []*backend.Backend) *backend.Backend {

	var ties []*backend.Backend
	currMin := int64(math.MaxInt64)

	for _, value := range backends {

		n := value.InFlight()

		// check if n is tied w currMin, add to arr
		if n == currMin {
			ties = append(ties, value)
		} else if n < currMin { // if new min, reset ties arr, set currMin
			currMin = n
			ties = ties[:0]
			ties = append(ties, value)
		}
	}
	return ties[rand.IntN(len(ties))] // choose random backend from arr
}

func (p *LeastLoaded) Observe(*Request, *backend.Backend, *Result) {}
