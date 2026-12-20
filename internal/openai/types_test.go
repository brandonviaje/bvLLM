package openai

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestContentAcceptsStringPartsAndNull(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{`"hello"`, "hello"},
		{`[{"type":"text","text":"hel"},{"type":"image_url"},{"type":"text","text":"lo"}]`, "hello"},
		{`null`, ""},
	} {
		var c Content
		if err := json.Unmarshal([]byte(tc.in), &c); err != nil {
			t.Fatalf("Unmarshal(%s): %v", tc.in, err)
		}
		if string(c) != tc.want {
			t.Errorf("Unmarshal(%s) = %q, want %q", tc.in, c, tc.want)
		}
	}
}

func TestRenderPromptIsPrefixPreserving(t *testing.T) {
	a := []Message{{Role: "system", Content: "be brief"}, {Role: "user", Content: "hi"}}
	b := append(a[:len(a):len(a)], Message{Role: "assistant", Content: "hello"}, Message{Role: "user", Content: "bye"})
	if !strings.HasPrefix(RenderPrompt(b), RenderPrompt(a)) {
		t.Fatal("a continued conversation must render with the original as a prefix")
	}
}

func TestStats(t *testing.T) {
	seven := 7
	for _, tc := range []struct {
		name string
		u    *Usage
		t    *Timings
		want CacheStats
	}{
		{"llama.cpp", nil, &Timings{CacheN: &seven, PromptN: 3, PromptMs: 12}, CacheStats{true, 10, 7, 12}},
		{"old llama.cpp", &Usage{PromptTokens: 10}, &Timings{PromptN: 4}, CacheStats{true, 10, 6, 0}},
		{"vLLM", &Usage{PromptTokens: 10, PromptTokensDetails: &PromptTokensDetails{CachedTokens: 8}}, nil, CacheStats{true, 10, 8, 0}},
		{"nothing", &Usage{PromptTokens: 10}, nil, CacheStats{}},
	} {
		if got := Stats(tc.u, tc.t); got != tc.want {
			t.Errorf("%s: Stats = %+v, want %+v", tc.name, got, tc.want)
		}
	}
}
