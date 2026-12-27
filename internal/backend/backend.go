// tracks the model servers bvLLM routes to and how busy each one is.
package backend

import (
	"fmt"
	"net/url"
	"strings"
	"sync/atomic"
)

// Backend is one model server: a llama.cpp, vLLM or fakellm replica

// the proxy updates its counters and policies read them, from many goroutines at once.
type Backend struct {
	Name string // host:port, used in logs, metrics and X-Bvllm-Backend header
	URL  *url.URL

	inFlight      atomic.Int64 // requests sent and not yet finished
	queuedPrefill atomic.Int64 // prompt tokens of requests still waiting for their first token
}

// parses a backend URL such as "http://localhost:9001"
func New(rawURL string) (*Backend, error) {
	u, err := url.Parse(strings.TrimRight(strings.TrimSpace(rawURL), "/"))
	if err != nil {
		return nil, fmt.Errorf("backend %q: %w", rawURL, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("backend %q: want a URL like http://localhost:9001", rawURL)
	}
	return &Backend{Name: u.Host, URL: u}, nil
}

// parses a comma-separated list of backend URLs
func ParseList(list string) ([]*Backend, error) {
	var bs []*Backend
	for _, raw := range strings.Split(list, ",") {
		if strings.TrimSpace(raw) == "" {
			continue
		}
		b, err := New(raw)
		if err != nil {
			return nil, err
		}
		bs = append(bs, b)
	}
	if len(bs) == 0 {
		return nil, fmt.Errorf("no backends in %q", list)
	}
	return bs, nil
}

// number of requests this backend is working on.
func (b *Backend) InFlight() int64 { return b.inFlight.Load() }

// number of prompt tokens this backend is expected to compute for requests that haven't produced a first token yet
func (b *Backend) QueuedPrefillTokens() int64 { return b.queuedPrefill.Load() }

// records that a request expected to compute prefillTokens is being sent to this backend. report its progress through returned Ticket
func (b *Backend) Begin(prefillTokens int) *Ticket {
	b.inFlight.Add(1)
	b.queuedPrefill.Add(int64(prefillTokens))
	return &Ticket{b: b, tokens: int64(prefillTokens)}
}

// tracks one request's share of its backend's counters. only the goroutine handling that request uses it, so needs no locking
type Ticket struct {
	b           *Backend
	tokens      int64
	prefillDone bool
	ended       bool
}

// records that the request's prefill is done.
func (t *Ticket) FirstToken() {
	if !t.prefillDone {
		t.prefillDone = true
		t.b.queuedPrefill.Add(-t.tokens)
	}
}

// records that the request finished, successfully or not.
func (t *Ticket) End() {
	t.FirstToken()
	if !t.ended {
		t.ended = true
		t.b.inFlight.Add(-1)
	}
}
