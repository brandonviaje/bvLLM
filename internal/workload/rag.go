package workload

import (
	"fmt"
	"math/rand/v2"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

// ragInstructions opens every prompt so the document that follows is the only part that differs before the question
const ragInstructions = "Answer the question using only the document below. If the document does not say, reply that you don't know.\n\nDocument:\n"

// RAG simulates one-off questions about Zipf-popular documents: a few hot documents get most of the traffic, the hotspot case
type RAG struct {
	cfg  Config
	docs []string // document 0 is the most popular when Zipf is set
}

// NewRAG returns a retrieval-augmented-generation workload over cfg.Docs documents of cfg.DocTokens tokens.
func NewRAG(cfg Config) (*RAG, error) {
	if cfg.Docs < 1 || cfg.DocTokens < 1 {
		return nil, fmt.Errorf("rag: need at least 1 document of at least 1 token, got %d of %d", cfg.Docs, cfg.DocTokens)
	}
	if err := checkZipf(cfg.Zipf); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(5, 6)) // fixed seed: every run gets the same documents
	docs := make([]string, cfg.Docs)
	for i := range docs {
		docs[i] = fmt.Sprintf("[doc %d] ", i) + Text(rng, cfg.DocTokens)
	}
	return &RAG{cfg: cfg, docs: docs}, nil
}

func (w *RAG) Name() string { return "rag" }

// NewSession is one question about one document; the document comes before the question so it can be a cached prefix.
func (w *RAG) NewSession(_ int, rng *rand.Rand) Session {
	doc := pick(rng, len(w.docs), w.cfg.Zipf)
	return OneShot([]openai.Message{
		{Role: "system", Content: openai.Content(ragInstructions + w.docs[doc])},
		{Role: "user", Content: openai.Content("Question: " + Text(rng, w.cfg.UserTokens))},
	})
}
