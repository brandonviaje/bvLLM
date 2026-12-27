package proxy

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/metrics"
	"github.com/brandonviaje/bvLLM/internal/policy"
)

// fakeBackend answers like llama.cpp, reporting 7 of 10 prompt tokens as cached.
func fakeBackend(t *testing.T, name string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if !strings.Contains(string(body), `"stream":true`) {
			w.Header().Set("Content-Type", "application/json")
			io.WriteString(w, `{"choices":[{"message":{"content":"hi from `+name+`"}}],"timings":{"cache_n":7,"prompt_n":3}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		for _, ev := range []string{
			`{"choices":[{"delta":{"role":"assistant","content":null}}]}`,
			`{"choices":[{"delta":{"content":"hi "}}]}`,
			`{"choices":[{"delta":{"content":"from ` + name + `"}}]}`,
			`{"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"cache_n":7,"prompt_n":3,"prompt_ms":1.5}}`,
			`[DONE]`,
		} {
			io.WriteString(w, "data: "+ev+"\n\n")
			w.(http.Flusher).Flush()
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

// recorder is round-robin that also keeps every Result it observes.
type recorder struct {
	*policy.RoundRobin
	mu      sync.Mutex
	results []*policy.Result
}

func (r *recorder) Observe(_ *policy.Request, _ *backend.Backend, res *policy.Result) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.results = append(r.results, res)
}

func newFront(t *testing.T, urls ...string) (*httptest.Server, *recorder) {
	t.Helper()
	bs, err := backend.ParseList(strings.Join(urls, ","))
	if err != nil {
		t.Fatal(err)
	}
	rec := &recorder{RoundRobin: policy.NewRoundRobin()}
	p := New(bs, rec, metrics.New(rec.Name()), slog.New(slog.NewTextHandler(io.Discard, nil)))
	front := httptest.NewServer(p.Handler())
	t.Cleanup(front.Close)
	return front, rec
}

func post(t *testing.T, url, body string) (*http.Response, string) {
	t.Helper()
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

func TestStreamsThroughAndRoundRobins(t *testing.T) {
	front, rec := newFront(t, fakeBackend(t, "b1").URL, fakeBackend(t, "b2").URL)

	var chosen []string
	for range 2 {
		resp, body := post(t, front.URL, `{"messages":[{"role":"user","content":"hello"}],"stream":true}`)
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d: %s", resp.StatusCode, body)
		}
		if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
			t.Errorf("Content-Type = %q, want text/event-stream", ct)
		}
		if !strings.Contains(body, `"content":"hi "`) || !strings.HasSuffix(body, "data: [DONE]\n\n") {
			t.Errorf("stream was not passed through intact:\n%s", body)
		}
		chosen = append(chosen, resp.Header.Get("X-Bvllm-Backend"))
	}
	if chosen[0] == "" || chosen[0] == chosen[1] {
		t.Errorf("X-Bvllm-Backend = %q then %q; want two different backends", chosen[0], chosen[1])
	}

	rec.mu.Lock()
	defer rec.mu.Unlock()
	for _, r := range rec.results {
		if r.Status != 200 || r.TTFT <= 0 || r.PromptTokens != 10 || r.CachedTokens != 7 || r.Err != nil {
			t.Errorf("policy observed %+v; want status 200, TTFT > 0, 7 of 10 prompt tokens cached, no error", r)
		}
	}
}

func TestNonStreaming(t *testing.T) {
	front, rec := newFront(t, fakeBackend(t, "b1").URL)
	resp, body := post(t, front.URL, `{"messages":[{"role":"user","content":"hello"}]}`)
	if resp.StatusCode != http.StatusOK || !strings.Contains(body, "hi from b1") {
		t.Fatalf("status %d, body %s", resp.StatusCode, body)
	}
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if r := rec.results[0]; r.CachedTokens != 7 || r.PromptTokens != 10 {
		t.Errorf("policy observed %+v; want 7 of 10 prompt tokens cached", r)
	}
}

func TestRejectsEmptyMessages(t *testing.T) {
	front, _ := newFront(t, fakeBackend(t, "b1").URL)
	if resp, _ := post(t, front.URL, `{"messages":[]}`); resp.StatusCode != http.StatusBadRequest {
		t.Errorf("status %d, want 400", resp.StatusCode)
	}
}

func TestBackendDownIsBadGateway(t *testing.T) {
	dead := httptest.NewServer(http.NotFoundHandler())
	dead.Close()
	front, _ := newFront(t, dead.URL)
	if resp, _ := post(t, front.URL, `{"messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != http.StatusBadGateway {
		t.Errorf("status %d, want 502", resp.StatusCode)
	}
}

// prefillSetter is round-robin that sets PrefillTokens in Pick, as a cache-aware policy does; -1 leaves it alone.
type prefillSetter struct {
	*policy.RoundRobin
	set          int
	promptTokens int // the proxy's estimate of the whole prompt, as Pick saw it
}

func (s *prefillSetter) Pick(req *policy.Request, bs []*backend.Backend) *backend.Backend {
	s.promptTokens = req.PromptTokens
	if s.set >= 0 {
		req.PrefillTokens = s.set
	}
	return s.RoundRobin.Pick(req, bs)
}

func TestQueueCountsPrefillTokens(t *testing.T) {
	cases := []struct {
		name string
		set  int // what the policy sets PrefillTokens to; -1 leaves it alone
	}{
		{"policy leaves it: the whole prompt is queued", -1},
		{"policy lowers it: only that much is queued", 3},
		{"fully cached: nothing is queued", 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var bs []*backend.Backend
			var queued atomic.Int64
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				queued.Store(bs[0].QueuedPrefillTokens()) // the proxy has called Begin, and no first token has arrived yet
				w.Header().Set("Content-Type", "application/json")
				io.WriteString(w, `{"choices":[{"message":{"content":"hi"}}],"timings":{"cache_n":7,"prompt_n":3}}`)
			}))
			t.Cleanup(srv.Close)
			var err error
			if bs, err = backend.ParseList(srv.URL); err != nil {
				t.Fatal(err)
			}
			pol := &prefillSetter{RoundRobin: policy.NewRoundRobin(), set: tc.set}
			front := httptest.NewServer(New(bs, pol, metrics.New(pol.Name()), slog.New(slog.NewTextHandler(io.Discard, nil))).Handler())
			t.Cleanup(front.Close)

			post(t, front.URL, `{"messages":[{"role":"user","content":"tell me something about prefix caches"}]}`)

			want := int64(tc.set)
			if tc.set < 0 {
				want = int64(pol.promptTokens)
			}
			if got := queued.Load(); got != want {
				t.Errorf("backend had %d prefill tokens queued during the request, want %d", got, want)
			}
			if got := bs[0].QueuedPrefillTokens(); got != 0 {
				t.Errorf("%d prefill tokens still queued after the reply, want 0", got)
			}
		})
	}
}
