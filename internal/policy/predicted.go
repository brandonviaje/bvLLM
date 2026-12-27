package policy

import (
	"math"
	"math/rand/v2"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/index"
)

// PredictedTTFT picks the backend with the lowest predicted time to first token. TODO(week 2): see TODO.md.
type PredictedTTFT struct {
	ix     *index.Index
	costMs float64
}

// NewPredictedTTFT returns a predicted-TTFT policy
func NewPredictedTTFT() (*PredictedTTFT, error) {
	return &PredictedTTFT{
		ix:     index.New(2000),
		costMs: 1.0,
	}, nil
}

func (p *PredictedTTFT) Name() string { return "predicted-ttft" }

func (p *PredictedTTFT) Pick(req *Request, backends []*backend.Backend) *backend.Backend {
	hashes := index.BlockHashes(req.Prompt) // compute chained hashes for each full prompt block
	matched := p.ix.Match(hashes)           // how many leading blocks each backend already has cached

	// track lowest predicted TTFT & all backends tied for it
	lowest := math.MaxFloat64
	var ties []*backend.Backend

	for _, b := range backends {

		cached := min(matched[b.Name]*index.BlockSize/4, req.PromptTokens) // cap cached tokens at total prompt tokens (prevents negative uncached vals)
		uncached := int64(req.PromptTokens - cached)                       // # of tokens still needin to be processed

		// predict TTFT: (queued prefill tokens + uncached prompt tokens) * estimated processing cost per token
		predicted := float64(b.QueuedPrefillTokens()+uncached) * p.costMs

		// new minimum: start fresh tie group
		if predicted < lowest {
			lowest = predicted
			ties = append(ties[:0], b)
		} else if predicted == lowest { // predicted TTFT matches current lowest, add to tied candidates
			ties = append(ties, b)
		}
	}

	best := ties[rand.IntN(len(ties))] // select random backend from those with lowest predicted TTFT
	p.ix.Insert(best.Name, hashes)     // record prompt blocks as cached for future routing decisions

	return best
}

func (p *PredictedTTFT) Observe(req *Request, chosen *backend.Backend, res *Result) {
	// TODO(week 2)
}
