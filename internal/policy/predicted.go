package policy

import "github.com/brandonviaje/bvLLM/internal/backend"

// PredictedTTFT picks the backend with the lowest predicted time to first token. TODO(week 2): see TODO.md.
type PredictedTTFT struct{}

// NewPredictedTTFT returns a predicted-TTFT policy; change its signature as you need.
func NewPredictedTTFT() (*PredictedTTFT, error) {
	return nil, notImplemented("predicted-ttft", "internal/policy/predicted.go")
}

func (p *PredictedTTFT) Name() string { return "predicted-ttft" }

func (p *PredictedTTFT) Pick(req *Request, backends []*backend.Backend) *backend.Backend {
	return nil // TODO(week 2)
}

func (p *PredictedTTFT) Observe(req *Request, chosen *backend.Backend, res *Result) {
	// TODO(week 2)
}
