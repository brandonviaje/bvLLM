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

	// two requests land on backend 2, so loads are 1, 1, 2: it must stop winning.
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

func TestNewBuildsLeastLoaded(t *testing.T) {
	p, err := New("least-loaded")
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "least-loaded" {
		t.Errorf("Name() = %q, want least-loaded", p.Name())
	}
}
