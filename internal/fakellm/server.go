// Package fakellm simulates an OpenAI-compatible model server with a prefix cache and llama.cpp-style timings.
package fakellm

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

// Config sets a simulated server's capacity and speed.
type Config struct {
	Name         string  // appears in response IDs
	Slots        int     // requests processed at once; more wait in a queue
	CacheEntries int     // conversations kept in the prefix cache
	PrefillTPS   float64 // prompt tokens computed per second, one prefill at a time
	DecodeTPS    float64 // output tokens per second, per request
	MaxTokens    int     // reply length when a request doesn't set max_tokens
}

// Server is one simulated model replica.
type Server struct {
	cfg     Config
	slots   chan struct{} // one token per request in progress
	prefill sync.Mutex    // held while a prompt is being "computed"
	seq     atomic.Int64

	mu    sync.Mutex // guards cache
	cache []entry
}

type entry struct {
	text string
	used time.Time
}

// New returns a server, filling in defaults for unset fields.
func New(cfg Config) *Server {
	cfg.Slots = max(cfg.Slots, 1)
	cfg.CacheEntries = max(cfg.CacheEntries, 1)
	cfg.MaxTokens = max(cfg.MaxTokens, 1)
	if cfg.PrefillTPS <= 0 {
		cfg.PrefillTPS = 1000
	}
	if cfg.DecodeTPS <= 0 {
		cfg.DecodeTPS = 50
	}
	return &Server{cfg: cfg, slots: make(chan struct{}, cfg.Slots)}
}

// Handler returns the server's routes: the chat endpoint and llama.cpp's /health.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"status":"ok"}`+"\n")
	})
	return mux
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	var req openai.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid request: "+err.Error(), http.StatusBadRequest)
		return
	}
	ctx := r.Context()
	prompt := openai.RenderPrompt(req.Messages)
	n := req.MaxTokens
	if n <= 0 {
		n = s.cfg.MaxTokens
	}

	// Wait for a free slot, like a real server's request queue.
	select {
	case s.slots <- struct{}{}:
	case <-ctx.Done():
		return
	}
	defer func() { <-s.slots }()

	promptTokens := openai.EstimateTokens(prompt)
	// A real server always recomputes at least the last prompt token, to get its logits.
	cached := max(min(s.lookup(prompt)/4, promptTokens-1), 0)

	s.prefill.Lock()
	prefillStart := time.Now()
	ok := sleep(ctx, perToken(promptTokens-cached, s.cfg.PrefillTPS))
	prefillMs := msSince(prefillStart)
	s.prefill.Unlock()
	if !ok {
		return // client gone
	}

	rep := report{promptTokens: promptTokens, cached: cached, prefillMs: prefillMs, decodeStart: time.Now()}
	tokens := replyTokens(prompt, n)
	id := fmt.Sprintf("chatcmpl-%s-%d", s.cfg.Name, s.seq.Add(1))
	if req.Stream {
		ok = s.stream(ctx, w, id, tokens, rep)
	} else {
		ok = s.complete(ctx, w, id, tokens, rep)
	}
	if ok {
		s.store(prompt + openai.RenderMessage("assistant", strings.Join(tokens, "")))
	} else {
		s.store(prompt)
	}
}

// report carries what's needed for the usage and timings fields.
type report struct {
	promptTokens, cached int
	prefillMs            float64
	decodeStart          time.Time
}

func (rep report) stats(outputTokens int) (*openai.Usage, *openai.Timings) {
	cached := rep.cached
	return &openai.Usage{
		PromptTokens:        rep.promptTokens,
		CompletionTokens:    outputTokens,
		TotalTokens:         rep.promptTokens + outputTokens,
		PromptTokensDetails: &openai.PromptTokensDetails{CachedTokens: cached},
	}, &openai.Timings{
		CacheN:      &cached,
		PromptN:     rep.promptTokens - cached,
		PromptMs:    rep.prefillMs,
		PredictedN:  outputTokens,
		PredictedMs: msSince(rep.decodeStart),
	}
}

func (s *Server) stream(ctx context.Context, w http.ResponseWriter, id string, tokens []string, rep report) bool {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	flusher, _ := w.(http.Flusher)
	send := func(v any) {
		b, _ := json.Marshal(v)
		fmt.Fprintf(w, "data: %s\n\n", b)
		if flusher != nil {
			flusher.Flush()
		}
	}

	// The first token comes out of prefill; each one after it takes a decode step.
	for i, tok := range tokens {
		if i > 0 && !sleep(ctx, perToken(1, s.cfg.DecodeTPS)) {
			return false
		}
		d := delta{Content: tok}
		if i == 0 {
			d.Role = "assistant"
		}
		send(chunk{ID: id, Object: "chat.completion.chunk", Created: time.Now().Unix(), Model: "fakellm",
			Choices: []chunkChoice{{Delta: d}}})
	}
	usage, timings := rep.stats(len(tokens))
	finish := "length"
	send(chunk{ID: id, Object: "chat.completion.chunk", Created: time.Now().Unix(), Model: "fakellm",
		Choices: []chunkChoice{{FinishReason: &finish}}, Usage: usage, Timings: timings})
	io.WriteString(w, "data: [DONE]\n\n")
	if flusher != nil {
		flusher.Flush()
	}
	return true
}

func (s *Server) complete(ctx context.Context, w http.ResponseWriter, id string, tokens []string, rep report) bool {
	if !sleep(ctx, perToken(len(tokens)-1, s.cfg.DecodeTPS)) {
		return false
	}
	usage, timings := rep.stats(len(tokens))
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(completion{
		ID: id, Object: "chat.completion", Created: time.Now().Unix(), Model: "fakellm",
		Choices: []completionChoice{{Message: message{Role: "assistant", Content: strings.Join(tokens, "")}, FinishReason: "length"}},
		Usage:   usage, Timings: timings,
	})
	return true
}

// lookup returns how many leading bytes of prompt are already cached.
func (s *Server) lookup(prompt string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	best, bestIdx := 0, -1
	for i, e := range s.cache {
		if n := commonPrefixLen(e.text, prompt); n > best {
			best, bestIdx = n, i
		}
	}
	if bestIdx >= 0 {
		s.cache[bestIdx].used = time.Now() // don't evict what we're about to use
	}
	return best
}

// store caches a prompt plus its reply, replacing entries it extends and evicting the least recently used.
func (s *Server) store(text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := s.cache[:0]
	for _, e := range s.cache {
		if !strings.HasPrefix(text, e.text) {
			kept = append(kept, e)
		}
	}
	s.cache = append(kept, entry{text: text, used: time.Now()})
	for len(s.cache) > s.cfg.CacheEntries {
		oldest := 0
		for i, e := range s.cache {
			if e.used.Before(s.cache[oldest].used) {
				oldest = i
			}
		}
		s.cache = append(s.cache[:oldest], s.cache[oldest+1:]...)
	}
}

func commonPrefixLen(a, b string) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

var vocab = strings.Fields(`the a model cache token prefix replica router request latency batch
memory compute prompt answer system user context layer kernel tensor queue stream reply fast slow
warm cold hit miss block hash index policy load throughput budget schedule decode prefill attention`)

// replyTokens makes n fake tokens. They depend only on the prompt, so runs are repeatable.
func replyTokens(prompt string, n int) []string {
	h := fnv.New64a()
	io.WriteString(h, prompt)
	rng := rand.New(rand.NewPCG(h.Sum64(), 0))
	out := make([]string, n)
	for i := range out {
		out[i] = vocab[rng.IntN(len(vocab))] + " "
	}
	return out
}

func perToken(tokens int, perSecond float64) time.Duration {
	return time.Duration(float64(tokens) / perSecond * float64(time.Second))
}

func msSince(t time.Time) float64 {
	return float64(time.Since(t).Microseconds()) / 1000
}

// sleep waits for d, returning false early if ctx is cancelled (the client went away).
func sleep(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}

// Wire types, in the OpenAI format.
type (
	chunk struct {
		ID      string          `json:"id"`
		Object  string          `json:"object"`
		Created int64           `json:"created"`
		Model   string          `json:"model"`
		Choices []chunkChoice   `json:"choices"`
		Usage   *openai.Usage   `json:"usage,omitempty"`
		Timings *openai.Timings `json:"timings,omitempty"`
	}
	chunkChoice struct {
		Index        int     `json:"index"`
		Delta        delta   `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	}
	delta struct {
		Role    string `json:"role,omitempty"`
		Content string `json:"content,omitempty"`
	}
	completion struct {
		ID      string             `json:"id"`
		Object  string             `json:"object"`
		Created int64              `json:"created"`
		Model   string             `json:"model"`
		Choices []completionChoice `json:"choices"`
		Usage   *openai.Usage      `json:"usage"`
		Timings *openai.Timings    `json:"timings"`
	}
	completionChoice struct {
		Index        int     `json:"index"`
		Message      message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	}
	message struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	}
)
