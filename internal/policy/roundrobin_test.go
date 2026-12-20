package policy

import (
	"fmt"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

func testBackends(t *testing.T, n int) []*backend.Backend {
	t.Helper()
	var bs []*backend.Backend
	for i := range n {
		b, err := backend.New(fmt.Sprintf("http://localhost:%d", 9001+i))
		if err != nil {
			t.Fatal(err)
		}
		bs = append(bs, b)
	}
	return bs
}

func TestRoundRobinSpreadsEvenly(t *testing.T) {
	bs := testBackends(t, 3)
	p := NewRoundRobin()
	counts := map[string]int{}
	for range 300 {
		counts[p.Pick(&Request{}, bs).Name]++
	}
	for _, b := range bs {
		if counts[b.Name] != 100 {
			t.Errorf("%s got %d requests, want 100", b.Name, counts[b.Name])
		}
	}
}

func TestNewRejectsUnknownPolicy(t *testing.T) {
	if _, err := New("coin-flip"); err == nil {
		t.Fatal("want an error for an unknown policy")
	}
}

// TODO(week 1): add table-driven tests for least-loaded and sticky here (see TODO.md).
