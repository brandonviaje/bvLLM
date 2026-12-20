package workload

import "math/rand/v2"

// RAG simulates questions about Zipf-popular documents: the hotspot case. TODO(week 2): see TODO.md.
type RAG struct{}

// NewRAG returns a retrieval-augmented-generation workload.
func NewRAG(cfg Config) (*RAG, error) {
	return nil, notImplemented("rag", "internal/workload/rag.go")
}

func (w *RAG) Name() string { return "rag" }

func (w *RAG) NewSession(id int, rng *rand.Rand) Session {
	return nil // TODO(week 2)
}
