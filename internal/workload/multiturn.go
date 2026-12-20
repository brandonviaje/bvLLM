package workload

import (
	"math/rand/v2"
	"slices"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

// MultiTurn simulates chat users who share a system prompt and resend the whole history every turn.
type MultiTurn struct {
	cfg    Config
	system string
}

// NewMultiTurn returns a multi-turn chat workload.
func NewMultiTurn(cfg Config) *MultiTurn {
	rng := rand.New(rand.NewPCG(1, 2)) // fixed seed: every run gets the same system prompt
	return &MultiTurn{cfg: cfg, system: "You are a helpful assistant. " + Text(rng, cfg.SystemTokens)}
}

func (w *MultiTurn) Name() string { return "multiturn" }

func (w *MultiTurn) NewSession(_ int, rng *rand.Rand) Session {
	return &chatSession{
		turns: w.cfg.Turns, userTokens: w.cfg.UserTokens, rng: rng,
		msgs: []openai.Message{{Role: "system", Content: openai.Content(w.system)}},
	}
}

type chatSession struct {
	turns, userTokens int
	rng               *rand.Rand
	msgs              []openai.Message
	sent              int
}

func (s *chatSession) Next(prevReply string) ([]openai.Message, bool) {
	if s.sent > 0 {
		s.msgs = append(s.msgs, openai.Message{Role: "assistant", Content: openai.Content(prevReply)})
	}
	if s.sent == s.turns {
		return nil, false
	}
	s.sent++
	s.msgs = append(s.msgs, openai.Message{Role: "user", Content: openai.Content(Text(s.rng, s.userTokens))})
	return slices.Clone(s.msgs), true
}
