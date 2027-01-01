package policy

import (
	"fmt"
	"slices"
	"testing"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

func newSticky(t *testing.T) *Sticky {
	t.Helper()
	p, err := NewSticky()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// sessionIDs returns n distinct session IDs.
func sessionIDs(n int) []string {
	ids := make([]string, n)
	for i := range ids {
		ids[i] = fmt.Sprintf("session-%d", i)
	}
	return ids
}

// assign records which backend each session is sent to.
func assign(p *Sticky, ids []string, bs []*backend.Backend) map[string]string {
	got := make(map[string]string, len(ids))
	for _, id := range ids {
		got[id] = p.Pick(&Request{SessionID: id}, bs).Name
	}
	return got
}

func TestStickySameSessionSameBackend(t *testing.T) {
	cases := []struct {
		name     string
		backends int
	}{
		{"single backend", 1},
		{"two backends", 2},
		{"four backends", 4},
		{"seven backends", 7},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newSticky(t)
			bs := testBackends(t, tc.backends)
			for _, id := range sessionIDs(50) {
				first := p.Pick(&Request{SessionID: id}, bs)
				for range 20 {
					if got := p.Pick(&Request{SessionID: id}, bs); got != first {
						t.Fatalf("session %q went to %s, then %s", id, first.Name, got.Name)
					}
				}
			}
		})
	}
}

func TestStickyNoSessionFallsBackToRoundRobin(t *testing.T) {
	p := newSticky(t)
	bs := testBackends(t, 3)
	counts := map[string]int{}
	for range 300 {
		counts[p.Pick(&Request{}, bs).Name]++
	}
	for _, b := range bs {
		if counts[b.Name] != 100 {
			t.Errorf("%s got %d of 300 requests without a session, want 100", b.Name, counts[b.Name])
		}
	}
}

func TestStickySpreadsSessionsEvenly(t *testing.T) {
	cases := []struct {
		name     string
		backends int
	}{
		{"two backends", 2},
		{"four backends", 4},
		{"eight backends", 8},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newSticky(t)
			bs := testBackends(t, tc.backends)
			const sessions = 4000
			counts := map[string]int{}
			for _, name := range assign(p, sessionIDs(sessions), bs) {
				counts[name]++
			}
			// hashing doesn't split exactly, so allow ±20% around a fair share
			fair := sessions / len(bs)
			for _, b := range bs {
				if c := counts[b.Name]; c < fair*8/10 || c > fair*12/10 {
					t.Errorf("%s got %d of %d sessions, want about %d", b.Name, c, sessions, fair)
				}
			}
		})
	}
}

// Fails with hash % N, which moves most sessions; passes with rendezvous hashing.
func TestStickyRemovingBackendMovesOnlyItsSessions(t *testing.T) {
	p := newSticky(t)
	bs := testBackends(t, 4)
	ids := sessionIDs(1000)
	before := assign(p, ids, bs)

	// remove a backend from the middle, so code that relies on slice indexes also fails
	removed := bs[1].Name
	after := assign(p, ids, slices.Delete(slices.Clone(bs), 1, 2))

	moved := 0
	for _, id := range ids {
		if before[id] != removed && after[id] != before[id] {
			moved++
		}
	}
	if moved > 0 {
		t.Errorf("removing %s moved %d of %d sessions that were on other backends, want 0", removed, moved, len(ids))
	}
}

// Fails with hash % N, which moves most sessions; passes with rendezvous hashing.
func TestStickyAddingBackendMovesSessionsOnlyToIt(t *testing.T) {
	p := newSticky(t)
	bs := testBackends(t, 5)
	ids := sessionIDs(1000)
	before := assign(p, ids, bs[:4])
	after := assign(p, ids, bs)

	added := bs[4].Name
	toNew, toOld := 0, 0
	for _, id := range ids {
		switch after[id] {
		case before[id]:
		case added:
			toNew++
		default:
			toOld++
		}
	}
	if toOld > 0 {
		t.Errorf("adding %s moved %d sessions between the old backends, want 0", added, toOld)
	}
	// the new backend should take about a fifth of the sessions, allow ±20%
	fair := len(ids) / len(bs)
	if toNew < fair*8/10 || toNew > fair*12/10 {
		t.Errorf("adding %s moved %d sessions to it, want about %d", added, toNew, fair)
	}
}

func TestNewBuildsSticky(t *testing.T) {
	p, err := New("sticky", Options{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "sticky" {
		t.Errorf("Name() = %q, want sticky", p.Name())
	}
}
