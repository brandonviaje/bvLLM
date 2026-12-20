package openai

import "bytes"

// Usage is the token accounting a server reports. Not every server fills in every field.
type Usage struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	CompletionTokens    int                  `json:"completion_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
	PromptTokensDetails *PromptTokensDetails `json:"prompt_tokens_details,omitempty"`
}

// PromptTokensDetails breaks down prompt tokens. OpenAI and vLLM report cached tokens here.
type PromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

// Timings is llama.cpp's per-request report: PromptN tokens computed, CacheN tokens reused from the cache.
type Timings struct {
	CacheN      *int    `json:"cache_n,omitempty"`
	PromptN     int     `json:"prompt_n"`
	PromptMs    float64 `json:"prompt_ms"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMs float64 `json:"predicted_ms"`
}

// StreamChunk is one event of a streamed chat completion, reduced to what bvLLM reads.
type StreamChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage   *Usage   `json:"usage,omitempty"`
	Timings *Timings `json:"timings,omitempty"`
}

// Text returns the generated text this chunk carries, if any.
func (c *StreamChunk) Text() string {
	var s string
	for _, ch := range c.Choices {
		s += ch.Delta.ReasoningContent + ch.Delta.Content
	}
	return s
}

// Completion is a non-streamed chat completion, reduced to what bvLLM reads.
type Completion struct {
	Usage   *Usage   `json:"usage,omitempty"`
	Timings *Timings `json:"timings,omitempty"`
}

// CacheStats is what a backend reported doing with one request's prompt.
type CacheStats struct {
	Known        bool    // false if the backend reported nothing usable
	PromptTokens int     // all prompt tokens
	CachedTokens int     // prompt tokens reused from the KV cache
	PrefillMs    float64 // time spent computing the rest; 0 if not reported
}

// Stats works out cache statistics from whichever fields the backend filled in.
func Stats(u *Usage, t *Timings) CacheStats {
	switch {
	case t != nil && t.CacheN != nil: // llama.cpp, fakellm
		return CacheStats{Known: true, PromptTokens: *t.CacheN + t.PromptN, CachedTokens: *t.CacheN, PrefillMs: t.PromptMs}
	case t != nil && u != nil && u.PromptTokens > 0: // older llama.cpp: no cache_n
		return CacheStats{Known: true, PromptTokens: u.PromptTokens, CachedTokens: max(u.PromptTokens-t.PromptN, 0), PrefillMs: t.PromptMs}
	case u != nil && u.PromptTokensDetails != nil: // OpenAI, vLLM
		return CacheStats{Known: true, PromptTokens: u.PromptTokens, CachedTokens: u.PromptTokensDetails.CachedTokens}
	}
	return CacheStats{}
}

// SSEData returns the payload of a server-sent-events "data:" line.
func SSEData(line []byte) ([]byte, bool) {
	rest, ok := bytes.CutPrefix(line, []byte("data:"))
	if !ok {
		return nil, false
	}
	return bytes.TrimSpace(rest), true
}

// IsDone reports whether an SSE payload is the end-of-stream marker.
func IsDone(data []byte) bool {
	return bytes.Equal(data, []byte("[DONE]"))
}
