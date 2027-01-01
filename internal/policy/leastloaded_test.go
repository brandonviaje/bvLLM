package policy

import (
	"slices"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// loadedBackends returns one backend per entry in loads, each with that many requests in flight.
func loadedBackends(t *testing.T, loads ...int) []*backend.Backend {
	t.Helper()
	bs := testBackends(t, len(loads))
	for i, n := range loads {
		for range n {
			bs[i].Begin(0)
		}
	}
	return bs
}

func newLeastLoaded(t *testing.T) *LeastLoaded {
	t.Helper()
	p, err := NewLeastLoaded()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLeastLoadedPicksIdlestBackend(t *testing.T) {
	cases := []struct {
		name  string
		loads []int // requests in flight on each backend
		want  []int // indexes of the backends Pick may return
	}{
		{"one clear winner", []int{3, 1, 2}, []int{1}},
		{"winner is last", []int{2, 2, 0}, []int{2}},
		{"winner is first", []int{0, 4, 4}, []int{0}},
		{"single backend", []int{7}, []int{0}},
		{"tie at the minimum", []int{2, 0, 2, 0, 1}, []int{1, 3}},
		{"stale ties at a higher load", []int{5, 5, 0, 0}, []int{2, 3}},
		{"everyone busy", []int{9, 6, 8}, []int{1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newLeastLoaded(t)
			bs := loadedBackends(t, tc.loads...)
			// ties are random, pick many times to catch a wrong answer that only shows up sometimes.
			for range 200 {
				got := slices.Index(bs, p.Pick(&Request{}, bs))
				if !slices.Contains(tc.want, got) {
					t.Fatalf("loads %v: picked backend %d, want one of %v", tc.loads, got, tc.want)
				}
			}
		})
	}
}

func TestLeastLoadedSpreadsTiesEvenly(t *testing.T) {
	cases := []struct {
		name  string
		loads []int
	}{
		{"all idle", []int{0, 0, 0}},
		{"all equally busy", []int{4, 4, 4, 4}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newLeastLoaded(t)
			bs := loadedBackends(t, tc.loads...)
			const picks = 3000
			counts := map[*backend.Backend]int{}
			for range picks {
				counts[p.Pick(&Request{}, bs)]++
			}
			// random picks don't split exactly, so allow ±20% around a fair share
			fair := picks / len(bs)
			for i, b := range bs {
				if c := counts[b]; c < fair*8/10 || c > fair*12/10 {
					t.Errorf("backend %d got %d of %d picks, want about %d", i, c, picks, fair)
				}
			}
		})
	}
}

func TestLeastLoadedFollowsLoadChanges(t *testing.T) {
	p := newLeastLoaded(t)
	bs := testBackends(t, 3)
	first := bs[0].Begin(0)
	bs[1].Begin(0)

	// loads are 1, 1, 0: idle backend wins.
	if got := p.Pick(&Request{}, bs); got != bs[2] {
		t.Fatalf("picked %s, want the idle backend %s", got.Name, bs[2].Name)
	}

	// two requests land on backend 2, loads are 1, 1, 2: it must stop winning.
	bs[2].Begin(0)
	bs[2].Begin(0)
	for range 100 {
		if got := p.Pick(&Request{}, bs); got == bs[2] {
			t.Fatalf("picked %s with 2 in flight while the others have 1", got.Name)
		}
	}

	// backend 0's request finishes, so loads are 0, 1, 2: backend 0 wins every time.
	first.End()
	for range 100 {
		if got := p.Pick(&Request{}, bs); got != bs[0] {
			t.Fatalf("picked %s, want %s after its request finished", got.Name, bs[0].Name)
		}
	}
}

// load describes one backend's work: prompts still in prefill, and requests already generating output.
type load struct {
	prefill  []int // prompt tokens of each request still waiting for its first token
	decoding int   // requests past their first token, so they no longer count as queued tokens
}

// backendsWithLoad returns one backend per load, with those requests started on it.
func backendsWithLoad(t *testing.T, loads ...load) []*backend.Backend {
	t.Helper()
	bs := testBackends(t, len(loads))
	for i, l := range loads {
		for _, tokens := range l.prefill {
			bs[i].Begin(tokens)
		}
		// a big prompt that has finished prefill must stop counting, so start each with 1000 tokens
		for range l.decoding {
			bs[i].Begin(1000).FirstToken()
		}
	}
	return bs
}

func TestLeastLoadedWeighsQueuedTokens(t *testing.T) {
	cases := []struct {
		name  string
		loads []load
		want  []int // indexes of the backends Pick may return
	}{
		{"fewer queued tokens beats fewer requests", []load{{prefill: []int{4000}}, {decoding: 3}}, []int{1}},
		{"tokens add up across requests", []load{{prefill: []int{300, 300}}, {prefill: []int{500}}}, []int{1}},
		{"finished prefill no longer counts", []load{{decoding: 2}, {prefill: []int{10}}}, []int{0}},
		{"equal tokens, fewer in flight wins", []load{{prefill: []int{100}, decoding: 2}, {prefill: []int{100}}}, []int{1}},
		{"equal on both is a tie", []load{{prefill: []int{50}}, {prefill: []int{50}}, {prefill: []int{50}, decoding: 1}}, []int{0, 1}},
		{"all idle except one", []load{{}, {prefill: []int{20}}, {}}, []int{0, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newLeastLoaded(t)
			bs := backendsWithLoad(t, tc.loads...)
			for range 200 {
				got := slices.Index(bs, p.Pick(&Request{}, bs))
				if !slices.Contains(tc.want, got) {
					t.Fatalf("picked backend %d, want one of %v", got, tc.want)
				}
			}
		})
	}
}

func TestLeastLoadedFollowsPrefillProgress(t *testing.T) {
	p := newLeastLoaded(t)
	bs := testBackends(t, 2)
	long := bs[0].Begin(4000)
	bs[1].Begin(100)

	// backend 0 has 4000 tokens queued, backend 1 has 100: backend 1 wins.
	if got := p.Pick(&Request{}, bs); got != bs[1] {
		t.Fatalf("picked %s, want %s with fewer queued tokens", got.Name, bs[1].Name)
	}

	// the long prompt's first token arrives, so backend 0 drops to 0 queued tokens and wins.
	long.FirstToken()
	if got := p.Pick(&Request{}, bs); got != bs[0] {
		t.Fatalf("picked %s, want %s after its prefill finished", got.Name, bs[0].Name)
	}
}

func TestNewBuildsLeastLoaded(t *testing.T) {
	p, err := New("least-loaded", Options{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "least-loaded" {
		t.Errorf("Name() = %q, want least-loaded", p.Name())
	}
}
