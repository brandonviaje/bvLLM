// Package proxy is bvLLM's front door: an OpenAI-compatible endpoint that routes requests and streams replies.
package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strconv"
	"time"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/metrics"
	"github.com/brandonviaje/bvLLM/internal/openai"
	"github.com/brandonviaje/bvLLM/internal/policy"
)

// maxBodyBytes bounds request bodies: generous for long prompts, but not unlimited.
const maxBodyBytes = 16 << 20

// statusClientClosed is recorded when the client disconnects before the reply is done (nginx's convention).
const statusClientClosed = 499

// Proxy routes chat completion requests to backends.
type Proxy struct {
	backends []*backend.Backend
	policy   policy.Policy
	metrics  *metrics.Metrics
	logger   *slog.Logger
	client   *http.Client
}

// New returns a Proxy that routes across backends using pol.
func New(backends []*backend.Backend, pol policy.Policy, m *metrics.Metrics, logger *slog.Logger) *Proxy {
	return &Proxy{
		backends: backends,
		policy:   pol,
		metrics:  m,
		logger:   logger,
		client: &http.Client{
			// No Timeout: streamed replies can take minutes; each request's context bounds it instead.
			Transport: &http.Transport{
				DialContext:         (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
				MaxIdleConns:        1024,
				MaxIdleConnsPerHost: 256, // the default, 2, would open a new connection for most requests under load
				IdleConnTimeout:     90 * time.Second,
			},
		},
	}
}

// Handler returns bvLLM's HTTP routes.
func (p *Proxy) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", p.chatCompletions)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		io.WriteString(w, "ok\n")
	})
	mux.Handle("GET /metrics", p.metrics.Handler())
	return mux
}

func (p *Proxy) chatCompletions(w http.ResponseWriter, r *http.Request) {
	start := time.Now()

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	if err != nil {
		http.Error(w, "reading request: "+err.Error(), http.StatusBadRequest)
		return
	}
	var req openai.ChatRequest
	if err := json.Unmarshal(body, &req); err != nil {
		http.Error(w, "invalid JSON: "+err.Error(), http.StatusBadRequest)
		return
	}
	if len(req.Messages) == 0 {
		http.Error(w, "messages must not be empty", http.StatusBadRequest)
		return
	}

	prompt := openai.RenderPrompt(req.Messages)
	tokens := openai.EstimateTokens(prompt)
	preq := &policy.Request{
		SessionID:     r.Header.Get("X-Session-ID"),
		Prompt:        prompt,
		PromptTokens:  tokens,
		PrefillTokens: tokens, 
	}
	b := p.policy.Pick(preq, p.backends)
	if b == nil {
		http.Error(w, "policy "+p.policy.Name()+" chose no backend", http.StatusServiceUnavailable)
		return
	}

	res := p.forward(r.Context(), w, b, body, req.Stream, preq.PrefillTokens, start)
	p.policy.Observe(preq, b, res)
	p.record(b, res)
	p.logger.Debug("request",
		"backend", b.Name, "status", res.Status, "prompt_tokens", preq.PromptTokens,
		"cached_tokens", res.CachedTokens, "ttft", res.TTFT, "latency", res.Latency, "err", res.Err)
}

// forward sends the request to b, relays the response to w, and reports what happened.
func (p *Proxy) forward(ctx context.Context, w http.ResponseWriter, b *backend.Backend, body []byte, stream bool, prefillTokens int, start time.Time) *policy.Result {
	res := &policy.Result{CachedTokens: -1}
	ticket := b.Begin(prefillTokens)
	inflight := p.metrics.InFlight.WithLabelValues(b.Name)
	inflight.Inc()
	defer func() {
		ticket.End()
		inflight.Dec()
		res.Latency = time.Since(start)
		if ctx.Err() != nil {
			res.Status = statusClientClosed
		}
	}()

	// Use the client's context, so a disconnect also cancels the backend request.
	up, err := http.NewRequestWithContext(ctx, http.MethodPost, b.URL.String()+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		res.Err, res.Status = err, http.StatusInternalServerError
		http.Error(w, err.Error(), res.Status)
		return res
	}
	up.Header.Set("Content-Type", "application/json")

	resp, err := p.client.Do(up)
	if err != nil {
		res.Err, res.Status = err, http.StatusBadGateway
		http.Error(w, "backend "+b.Name+": "+err.Error(), res.Status)
		return res
	}
	defer resp.Body.Close()

	w.Header().Set("X-Bvllm-Backend", b.Name)
	res.Status = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		res.Err = fmt.Errorf("backend %s returned %s", b.Name, resp.Status)
		if ct := resp.Header.Get("Content-Type"); ct != "" {
			w.Header().Set("Content-Type", ct)
		}
		w.WriteHeader(resp.StatusCode)
		io.Copy(w, resp.Body)
		return res
	}

	var st openai.CacheStats
	if stream {
		st, err = relayStream(w, resp.Body, func() {
			res.TTFT = time.Since(start)
			ticket.FirstToken()
		})
	} else {
		st, err = relayBody(w, resp.Body)
		ticket.FirstToken()
		if err != nil {
			res.Status = http.StatusBadGateway
		}
	}
	res.Err = err
	if st.Known {
		res.PromptTokens, res.CachedTokens, res.PrefillMs = st.PromptTokens, st.CachedTokens, st.PrefillMs
	}
	return res
}

// relayStream copies an SSE stream to w event by event, calls onFirstToken once, and returns cache stats.
func relayStream(w http.ResponseWriter, body io.Reader, onFirstToken func()) (openai.CacheStats, error) {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	var (
		usage   *openai.Usage
		timings *openai.Timings
		first   = true
	)
	sc := bufio.NewScanner(body)
	sc.Buffer(make([]byte, 0, 64<<10), 4<<20) // allow events up to 4 MiB; the default limit is 64 KiB
	for sc.Scan() {
		line := sc.Bytes()
		w.Write(line)
		w.Write([]byte{'\n'})
		if len(line) == 0 {
			// A blank line ends an event: flush it now, since latency matters more than syscalls here.
			if flusher != nil {
				flusher.Flush()
			}
			continue
		}
		data, ok := openai.SSEData(line)
		if !ok || openai.IsDone(data) {
			continue
		}
		var c openai.StreamChunk
		if json.Unmarshal(data, &c) != nil {
			continue
		}
		if first && c.Text() != "" {
			first = false
			onFirstToken()
		}
		if c.Usage != nil {
			usage = c.Usage
		}
		if c.Timings != nil {
			timings = c.Timings
		}
	}
	if flusher != nil {
		flusher.Flush()
	}
	return openai.Stats(usage, timings), sc.Err()
}

// relayBody copies a non-streamed response to w and returns its cache statistics.
func relayBody(w http.ResponseWriter, body io.Reader) (openai.CacheStats, error) {
	b, err := io.ReadAll(body)
	if err != nil {
		http.Error(w, "reading backend response: "+err.Error(), http.StatusBadGateway)
		return openai.CacheStats{}, err
	}
	w.Header().Set("Content-Type", "application/json")
	w.Write(b)
	var c openai.Completion
	if json.Unmarshal(b, &c) != nil {
		return openai.CacheStats{}, nil
	}
	return openai.Stats(c.Usage, c.Timings), nil
}

// record updates the Prometheus metrics for one finished request.
func (p *Proxy) record(b *backend.Backend, res *policy.Result) {
	m := p.metrics
	m.Requests.WithLabelValues(b.Name, strconv.Itoa(res.Status)).Inc()
	m.Latency.WithLabelValues(b.Name).Observe(res.Latency.Seconds())
	if res.TTFT > 0 {
		m.TTFT.WithLabelValues(b.Name).Observe(res.TTFT.Seconds())
	}
	if res.CachedTokens >= 0 {
		m.PromptTokens.WithLabelValues(b.Name).Add(float64(res.PromptTokens))
		m.CachedTokens.WithLabelValues(b.Name).Add(float64(res.CachedTokens))
	}
}
