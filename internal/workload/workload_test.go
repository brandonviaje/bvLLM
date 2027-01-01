package workload

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/openai"
)

var testCfg = Config{Turns: 3, SystemTokens: 200, UserTokens: 20, Agents: 8, Docs: 20, DocTokens: 300, Zipf: 1.1}

// firstRequest returns the messages of a session's first request, as text.
func firstRequest(t *testing.T, w Workload, id int, seed uint64) []string {
	t.Helper()
	msgs, ok := w.NewSession(id, rand.New(rand.NewPCG(seed, uint64(id)))).Next("")
	if !ok {
		t.Fatal("session sent no request")
	}
	out := make([]string, len(msgs))
	for i, m := range msgs {
		out[i] = contentText(m)
	}
	return out
}

func contentText(m openai.Message) string { return string(m.Content) }

func TestNewBuildsEveryWorkload(t *testing.T) {
	for _, name := range Names {
		w, err := New(name, testCfg)
		if err != nil {
			t.Fatalf("New(%q): %v", name, err)
		}
		if w.Name() != name {
			t.Errorf("New(%q).Name() = %q", name, w.Name())
		}
	}
	if _, err := New("coin-flip", testCfg); err == nil {
		t.Error("New accepted an unknown workload")
	}
}

func TestOneShotWorkloads(t *testing.T) {
	for _, name := range []string{"shared-prefix", "rag"} {
		t.Run(name, func(t *testing.T) {
			w, _ := New(name, testCfg)
			a, b := firstRequest(t, w, 7, 1), firstRequest(t, w, 7, 1)
			if !slices.Equal(a, b) {
				t.Error("same seed gave different requests")
			}
			sess := w.NewSession(1, rand.New(rand.NewPCG(1, 1)))
			sess.Next("")
			if _, ok := sess.Next("a reply"); ok {
				t.Error("session sent a second request")
			}
		})
	}
}

func TestSharedPrefixReusesAgentPrompts(t *testing.T) {
	w, _ := NewSharedPrefix(testCfg)
	counts := map[string]int{}
	for id := range 2000 {
		msgs := firstRequest(t, w, id, 1)
		if len(msgs) != 2 {
			t.Fatalf("got %d messages, want system + user", len(msgs))
		}
		counts[msgs[0]]++
	}
	if len(counts) != testCfg.Agents {
		t.Errorf("sessions used %d distinct system prompts, want all %d agents", len(counts), testCfg.Agents)
	}
	// Zipf: agent 0 is the most popular
	top := counts[w.prompts[0]]
	for p, n := range counts {
		if n > top {
			t.Errorf("agent %q got %d sessions, more than agent 0's %d", p[:20], n, top)
		}
	}
}

func TestSharedPrefixUniformWithoutZipf(t *testing.T) {
	cfg := testCfg
	cfg.Zipf = 0
	w, _ := NewSharedPrefix(cfg)
	counts := map[string]int{}
	for id := range 8000 {
		counts[firstRequest(t, w, id, 1)[0]]++
	}
	for _, n := range counts {
		if n < 800 || n > 1200 {
			t.Errorf("an agent got %d of 8000 sessions, want about 1000 with uniform popularity", n)
		}
	}
}

func TestRAGPutsDocumentBeforeQuestion(t *testing.T) {
	w, _ := NewRAG(testCfg)
	msgs := firstRequest(t, w, 3, 1)
	if len(msgs) != 2 || !strings.HasPrefix(msgs[0], ragInstructions+"[doc ") || !strings.HasPrefix(msgs[1], "Question: ") {
		t.Fatalf("want [instructions + document, question], got system %.60q user %.30q", msgs[0], msgs[1])
	}
}

func TestRejectsBadConfig(t *testing.T) {
	bad := []struct {
		name string
		mod  func(*Config)
	}{
		{"shared-prefix", func(c *Config) { c.Agents = 0 }},
		{"shared-prefix", func(c *Config) { c.Zipf = 1 }},
		{"rag", func(c *Config) { c.Docs = 0 }},
		{"rag", func(c *Config) { c.Zipf = 0.5 }},
	}
	for _, tc := range bad {
		cfg := testCfg
		tc.mod(&cfg)
		if _, err := New(tc.name, cfg); err == nil {
			t.Errorf("New(%q, %+v) accepted a bad config", tc.name, cfg)
		}
	}
}
