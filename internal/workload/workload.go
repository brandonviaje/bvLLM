// Package workload generates the traffic loadgen sends.

// A workload produces sessions: requests sent in order, each waiting for the previous reply.
package workload

import (
	"fmt"
	"math/rand/v2"
	"strings"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

// creates sessions.
type Workload interface {
	Name() string
	// NewSession starts session id; rng belongs to the session, so a seed always gives the same traffic.
	NewSession(id int, rng *rand.Rand) Session
}

// produces one session's requests in order.
type Session interface {
	// Next returns the next request's messages given the previous reply; ok is false once the session ends.
	Next(prevReply string) (msgs []openai.Message, ok bool)
}

// holds the knobs the workloads share.
type Config struct {
	Turns        int     // requests per session (multiturn)
	SystemTokens int     // length of system prompts
	UserTokens   int     // length of each user message
	Agents       int     // distinct agents, each with its own system prompt (shared-prefix)
	Docs         int     // documents to ask about (rag)
	DocTokens    int     // length of each document (rag)
	Zipf         float64 // popularity skew of agents and documents: 0 for uniform, else an exponent above 1
}

// lists the workloads.
var Names = []string{"multiturn", "shared-prefix", "rag"}

// returns the named workload.
func New(name string, cfg Config) (Workload, error) {
	var (
		w   Workload
		err error
	)
	switch name {
	case "multiturn":
		w = NewMultiTurn(cfg)
	case "shared-prefix":
		w, err = NewSharedPrefix(cfg)
	case "rag":
		w, err = NewRAG(cfg)
	default:
		return nil, fmt.Errorf("unknown workload %q (want one of %s)", name, strings.Join(Names, ", "))
	}
	if err != nil {
		return nil, err
	}
	return w, nil
}

// returns a session made of a single request.
func OneShot(msgs []openai.Message) Session { return &oneShot{msgs: msgs} }

type oneShot struct {
	msgs []openai.Message
	done bool
}

func (s *oneShot) Next(string) ([]openai.Message, bool) {
	if s.done {
		return nil, false
	}
	s.done = true
	return s.msgs, true
}

var vocab = strings.Fields(`time person year way day thing world life hand part child eye place
work week case point company number group problem fact make know take see come think look want
give use find tell ask seem feel try leave call good new first last long great little own other
old right big high different small large next early young important few public bad same able
system cache memory request answer question data model network server service query table row
column index value result report team project plan design build test ship measure improve`)

// returns random words adding up to about the given number of tokens
func Text(rng *rand.Rand, tokens int) string {
	var sb strings.Builder
	for sb.Len() < tokens*4 {
		if sb.Len() > 0 {
			sb.WriteByte(' ')
		}
		sb.WriteString(vocab[rng.IntN(len(vocab))])
	}
	return sb.String()
}
