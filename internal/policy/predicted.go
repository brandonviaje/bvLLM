package policy

import (
	"math"
	"math/rand/v2"
	"sync"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/index"
)

const defaultCostMs = 1.0

// PredictedTTFT picks the backend with lowest predicted TTFT
type PredictedTTFT struct {
	mu    sync.Mutex         // mutex
	ix    *index.Index       // index
	costs map[string]float64 // backend name -> learned ms per uncached token
}

// NewPredictedTTFT returns a predicted TTFT policy
func NewPredictedTTFT() (*PredictedTTFT, error) {
	return &PredictedTTFT{
		ix:    index.New(2000),
		costs: make(map[string]float64),
	}, nil
}

func (p *PredictedTTFT) Name() string { return "predicted-ttft" }

// Pick selects the backend with the lowest predicted TTFT
func (p *PredictedTTFT) Pick(req *Request, backends []*backend.Backend) *backend.Backend {
	hashes := index.BlockHashes(req.Prompt) // compute chained hashes for each full prompt block
	matched := p.ix.Match(hashes)           // how many leading blocks each backend already has cached

	// track lowest predicted TTFT & all backends tied for it
	lowest := math.MaxFloat64
	var ties []*backend.Backend

	for _, b := range backends {
		cached := cachedTokens(req, matched, b.Name) // tokens of this prompt that b probably holds
		uncached := int64(req.PromptTokens - cached) // # of tokens still needin to be processed

		// get this backends learned processing cost
		p.mu.Lock()
		cost, ok := p.costs[b.Name]
		p.mu.Unlock()

		// use default estimate until enough observations are available
		if !ok {
			cost = defaultCostMs
		}

		// predict TTFT: (queued prefill tokens + uncached prompt tokens) * estimated processing cost per token
		predicted := float64(b.QueuedPrefillTokens()+uncached) * cost

		// new lowest predicted TTFT: start fresh tie group
		if predicted < lowest {
			lowest = predicted
			ties = append(ties[:0], b)
		} else if predicted == lowest { // predicted TTFT matches current lowest, add to tied candidates
			ties = append(ties, b)
		}
	}

	best := ties[rand.IntN(len(ties))] // select random backend from those with lowest predicted TTFT

	// queue only what best has to compute, so a backend holding the prefix doesn't look busier than it is
	req.PrefillTokens = req.PromptTokens - cachedTokens(req, matched, best.Name)

	p.ix.Insert(best.Name, hashes) // record prompt blocks as cached for future routing decisions

	return best
}

// cachedTokens estimates how many of req's prompt tokens a backend holds: 16 per matched block, capped at the prompt size
func cachedTokens(req *Request, matched map[string]int, name string) int {
	return min(matched[name]*index.BlockSize/4, req.PromptTokens)
}

// Observe updates backends estimated processing cost using prefill performance
func (p *PredictedTTFT) Observe(req *Request, chosen *backend.Backend, res *Result) {
	uncached := res.PromptTokens - res.CachedTokens

	// skip observations w invalid cache counts, negative prefill time or no uncached tokens
	if res.CachedTokens < 0 || res.PrefillMs <= 0 || uncached <= 0 {
		return // backend didn't report enough to learn from
	}

	sample := res.PrefillMs / float64(uncached) // get observed milliseconds per uncached prompt token

	// update the backend's learned cost using an exponential moving avg
	p.mu.Lock()
	defer p.mu.Unlock()
	cost, ok := p.costs[chosen.Name]

	if !ok {
		cost = defaultCostMs
	}

	p.costs[chosen.Name] = 0.9*cost + 0.1*sample // weigh prev estimate at 90% and new observation at 10% to smooth out fluctuations between individual requests
}
