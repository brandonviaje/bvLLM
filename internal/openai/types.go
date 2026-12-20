// Package openai holds the parts of the OpenAI chat API and llama.cpp's timings that bvLLM reads.
package openai

import (
	"bytes"
	"encoding/json"
	"strings"
)

// ChatRequest is the part of a request body bvLLM reads; the proxy forwards the original bytes untouched.
type ChatRequest struct {
	Model     string    `json:"model,omitempty"`
	Messages  []Message `json:"messages"`
	Stream    bool      `json:"stream,omitempty"`
	MaxTokens int       `json:"max_tokens,omitempty"`
}

// Message is one turn of a conversation.
type Message struct {
	Role    string  `json:"role"`
	Content Content `json:"content"`
}

// Content is a message's text, sent as a string or as an array of typed parts (only text is kept).
type Content string

// UnmarshalJSON accepts both forms of message content.
func (c *Content) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if bytes.Equal(b, []byte("null")) {
		*c = ""
		return nil
	}
	if len(b) > 0 && b[0] == '"' {
		var s string
		if err := json.Unmarshal(b, &s); err != nil {
			return err
		}
		*c = Content(s)
		return nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(b, &parts); err != nil {
		return err
	}
	var sb strings.Builder
	for _, p := range parts {
		if p.Type == "text" {
			sb.WriteString(p.Text)
		}
	}
	*c = Content(sb.String())
	return nil
}

// RenderPrompt renders messages deterministically, so a continued conversation keeps the original as a prefix.
func RenderPrompt(msgs []Message) string {
	var sb strings.Builder
	for _, m := range msgs {
		sb.WriteString(RenderMessage(m.Role, string(m.Content)))
	}
	return sb.String()
}

// RenderMessage renders one turn exactly as RenderPrompt does.
func RenderMessage(role, content string) string {
	return "<|" + role + "|>\n" + content + "\n"
}

// EstimateTokens guesses a text's token count at about 4 bytes per token, close enough for routing.
func EstimateTokens(s string) int {
	return (len(s) + 3) / 4
}
