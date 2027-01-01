package policy

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/index"
)

const defaultCostMs = 1.0       // ms to prefill one token: fakellm computes 1,000 tokens/s
const defaultIndexBlocks = 2000 // about 32k tokens per backend when Options.IndexBlocks is 0
const defaultReplyMs = 620.0    // ms a request holds its slot after the first token: fakellm's 32-token reply at 50 tokens/s

// PredictedTTFT picks the backend with lowest predicted TTFT
type PredictedTTFT struct {
	mu    sync.Mutex         // mutex
	ix    *index.Index       // index
	costs map[string]float64 // backend name -> learned ms per uncached token
	reply map[string]float64 // backend name -> learned ms from first token to last, how long a reply holds a slot
	slots int                // requests each backend runs at once; 0 if unknown
}

// NewPredictedTTFT returns a predicted TTFT policy sized by opts: slots per backend (0 if unknown) and index blocks (0 for the default)
func NewPredictedTTFT(opts Options) (*PredictedTTFT, error) {
	if opts.Slots < 0 {
		return nil, fmt.Errorf("predicted-ttft: slots must be 0 or more, got %d", opts.Slots)
	}
	if opts.IndexBlocks < 0 {
		return nil, fmt.Errorf("predicted-ttft: index blocks must be 0 or more, got %d", opts.IndexBlocks)
	}
	blocks := opts.IndexBlocks
	if blocks == 0 {
		blocks = defaultIndexBlocks
	}
	return &PredictedTTFT{
		ix:    index.New(blocks),
		costs: make(map[string]float64),
		reply: make(map[string]float64),
		slots: opts.Slots,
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

		// get this backends learned processing cost and reply time
		p.mu.Lock()
		cost, ok := p.costs[b.Name]
		replyMs, replyOK := p.reply[b.Name]
		p.mu.Unlock()

		// use default estimate until enough observations available
		if !ok {
			cost = defaultCostMs
		}
		if !replyOK {
			replyMs = defaultReplyMs
		}

		// predict TTFT: (queued prefill tokens + uncached prompt tokens) * estimated processing cost per token
		predicted := float64(b.QueuedPrefillTokens()+uncached) * cost

		// wait for enough running replies to finish that one frees up for this request
		predicted += slotWaitMs(b.InFlight(), p.slots, replyMs)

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

// slotWaitMs estimates how long a new request waits for a free slot on a backend
func slotWaitMs(inFlight int64, slots int, replyMs float64) float64 {
	if slots <= 0 || inFlight < int64(slots) {
		return 0
	}
	ahead := inFlight - int64(slots) + 1 // replies that must finish before this request gets a slot
	return float64(ahead) * replyMs / float64(slots)
}

// cachedTokens estimates how many of req's prompt tokens a backend holds: 16 per matched block, capped at the prompt size
func cachedTokens(req *Request, matched map[string]int, name string) int {
	return min(matched[name]*index.BlockSize/4, req.PromptTokens)
}

// Observe updates backends estimated processing cost using prefill performance
func (p *PredictedTTFT) Observe(req *Request, chosen *backend.Backend, res *Result) {
	p.observeReply(chosen.Name, res)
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

// observeReply learns how long a reply holds its slot after the first token, from streamed replies that finished
func (p *PredictedTTFT) observeReply(name string, res *Result) {
	if res.Status != 200 || res.TTFT <= 0 || res.Latency <= res.TTFT {
		return // not streamed, failed, or no time after the first token to learn from
	}
	sample := float64(res.Latency-res.TTFT) / float64(time.Millisecond)

	p.mu.Lock()
	defer p.mu.Unlock()
	replyMs, ok := p.reply[name]
	if !ok {
		replyMs = defaultReplyMs
	}
	p.reply[name] = 0.9*replyMs + 0.1*sample // same 90/10 moving average as the prefill cost
}
