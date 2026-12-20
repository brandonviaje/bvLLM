package fakellm

import (
	"bufio"
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

func fastServer(t *testing.T) *httptest.Server {
	t.Helper()
	s := New(Config{Name: "t", Slots: 2, CacheEntries: 4, PrefillTPS: 1e6, DecodeTPS: 1e5, MaxTokens: 4})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv
}

// streamChat sends msgs and returns the reply text and the reported cache statistics.
func streamChat(t *testing.T, url string, msgs []openai.Message) (string, openai.CacheStats) {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"messages": msgs, "stream": true})
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var (
		reply   strings.Builder
		usage   *openai.Usage
		timings *openai.Timings
	)
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		data, ok := openai.SSEData(sc.Bytes())
		if !ok || openai.IsDone(data) {
			continue
		}
		var c openai.StreamChunk
		if err := json.Unmarshal(data, &c); err != nil {
			t.Fatalf("bad chunk %s: %v", data, err)
		}
		reply.WriteString(c.Text())
		if c.Usage != nil {
			usage = c.Usage
		}
		if c.Timings != nil {
			timings = c.Timings
		}
	}
	st := openai.Stats(usage, timings)
	if !st.Known {
		t.Fatal("no usage or timings in the stream")
	}
	return reply.String(), st
}

func TestNextTurnReusesTheConversation(t *testing.T) {
	srv := fastServer(t)
	msgs := []openai.Message{
		{Role: "system", Content: openai.Content(strings.Repeat("You are terse. ", 40))},
		{Role: "user", Content: "first question"},
	}
	reply, st := streamChat(t, srv.URL, msgs)
	if st.CachedTokens != 0 {
		t.Fatalf("first request: %d tokens cached, want 0", st.CachedTokens)
	}

	msgs = append(msgs, openai.Message{Role: "assistant", Content: openai.Content(reply)},
		openai.Message{Role: "user", Content: "second question"})
	_, st = streamChat(t, srv.URL, msgs)
	prev := openai.EstimateTokens(openai.RenderPrompt(msgs[:3])) // first prompt plus its reply
	if st.CachedTokens < prev-1 {
		t.Fatalf("second turn: %d tokens cached, want at least %d (all of turn one and its reply)", st.CachedTokens, prev-1)
	}
}

func TestUnrelatedPromptMisses(t *testing.T) {
	srv := fastServer(t)
	streamChat(t, srv.URL, []openai.Message{{Role: "user", Content: "about cats"}})
	_, st := streamChat(t, srv.URL, []openai.Message{{Role: "system", Content: "about dogs"}})
	if st.CachedTokens > 1 {
		t.Fatalf("unrelated prompt: %d tokens cached, want about 0", st.CachedTokens)
	}
}

func TestNonStreamingReportsTimings(t *testing.T) {
	srv := fastServer(t)
	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json",
		strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var c openai.Completion
	if err := json.NewDecoder(resp.Body).Decode(&c); err != nil {
		t.Fatal(err)
	}
	if st := openai.Stats(c.Usage, c.Timings); !st.Known || st.PromptTokens == 0 {
		t.Fatalf("Stats = %+v, want known prompt tokens", st)
	}
}
