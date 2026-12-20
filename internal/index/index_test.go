package index

import (
	"fmt"
	"maps"
	"strings"
	"sync"
	"testing"
)

// Set started to true when you begin Week 2; until then these tests are skipped.
const started = false

func skipUntilStarted(t *testing.T) {
	t.Helper()
	if !started {
		t.Skip("index not implemented yet: set started = true in index_test.go")
	}
}

// blocks returns a prompt of n full blocks; block i is filled with letter seed[i].
func blocks(seed string, n int) string {
	var sb strings.Builder
	for i := range n {
		sb.WriteString(strings.Repeat(string(seed[i%len(seed)]), BlockSize))
	}
	return sb.String()
}

func TestBlockHashesCountsFullBlocksOnly(t *testing.T) {
	skipUntilStarted(t)
	for _, tc := range []struct{ bytes, want int }{
		{0, 0}, {BlockSize - 1, 0}, {BlockSize, 1}, {2*BlockSize + 10, 2},
	} {
		if got := len(BlockHashes(strings.Repeat("x", tc.bytes))); got != tc.want {
			t.Errorf("BlockHashes of %d bytes gave %d hashes, want %d", tc.bytes, got, tc.want)
		}
	}
}

func TestBlockHashesSharedPrefixSharesHashes(t *testing.T) {
	skipUntilStarted(t)
	a := BlockHashes(blocks("abcd", 4))
	b := BlockHashes(blocks("abcz", 4))
	for i := range 3 {
		if a[i] != b[i] {
			t.Fatalf("block %d is the same in both prompts, so its hash should be too", i)
		}
	}
	if a[3] == b[3] {
		t.Fatal("block 3 differs, so its hash should differ")
	}
}

func TestBlockHashesAreChained(t *testing.T) {
	skipUntilStarted(t)
	x := BlockHashes(blocks("ba", 2)) // block 1 is "a" after "b"
	y := BlockHashes(blocks("aa", 2)) // block 1 is "a" after "a"
	if x[1] == y[1] {
		t.Fatal("hashes[i] must depend on every block before i, not just block i")
	}
}

func TestMatchCountsLongestHeldPrefix(t *testing.T) {
	skipUntilStarted(t)
	ix := New(100)
	ix.Insert("r1", BlockHashes(blocks("abcdef", 6)))

	if got := ix.Match(BlockHashes(blocks("abcxyz", 6))); got["r1"] != 3 {
		t.Errorf("Match = %v, want r1: 3 (the prompts share 3 blocks)", got)
	}
	if got := ix.Match(BlockHashes(blocks("zzz", 3))); len(got) != 0 {
		t.Errorf("Match = %v, want nothing: no shared prefix", got)
	}
}

func TestMatchSeveralBackends(t *testing.T) {
	skipUntilStarted(t)
	ix := New(100)
	ix.Insert("r1", BlockHashes(blocks("ab", 2)))
	ix.Insert("r2", BlockHashes(blocks("abcd", 4)))
	got := ix.Match(BlockHashes(blocks("abcd", 4)))
	if want := map[string]int{"r1": 2, "r2": 4}; !maps.Equal(got, want) {
		t.Errorf("Match = %v, want %v", got, want)
	}
}

func TestMatchNeedsAnUnbrokenPrefix(t *testing.T) {
	skipUntilStarted(t)
	ix := New(100)
	h := BlockHashes(blocks("abcd", 4))
	ix.Insert("r1", h[1:]) // everything except the first block
	if got := ix.Match(h); got["r1"] != 0 {
		t.Errorf("Match = %v, want r1 absent: without block 0 nothing after it is usable", got)
	}
}

func TestInsertEvictsLeastRecentlyUsed(t *testing.T) {
	skipUntilStarted(t)
	ix := New(4)
	x := BlockHashes(blocks("abcd", 4))
	y := BlockHashes(blocks("wxyz", 4))
	ix.Insert("r1", x)
	ix.Insert("r1", y)
	if got := ix.Match(x)["r1"]; got != 0 {
		t.Errorf("x should have been evicted to make room for y, but Match(x) = %d", got)
	}
	if got := ix.Match(y)["r1"]; got != 4 {
		t.Errorf("Match(y) = %d, want 4", got)
	}
}

func TestEvictionKeepsPrefixHeads(t *testing.T) {
	skipUntilStarted(t)
	ix := New(4)
	x := BlockHashes(blocks("abcd", 4))
	ix.Insert("r1", x)
	ix.Insert("r1", BlockHashes(blocks("wz", 2))) // needs 2 of x's 4 slots
	if got := ix.Match(x)["r1"]; got != 2 {
		t.Errorf("Match(x) = %d, want 2: evict x's tail (blocks 2, 3) and keep its head (0, 1)", got)
	}
}

func TestReinsertRefreshesRecency(t *testing.T) {
	skipUntilStarted(t)
	ix := New(4)
	x := BlockHashes(blocks("ab", 2))
	y := BlockHashes(blocks("cd", 2))
	ix.Insert("r1", x)
	ix.Insert("r1", y)
	ix.Insert("r1", x)                            // x is now the most recently used
	ix.Insert("r1", BlockHashes(blocks("ef", 2))) // so this evicts y, not x
	if ix.Match(x)["r1"] != 2 || ix.Match(y)["r1"] != 0 {
		t.Errorf("after re-inserting x, Match(x) = %d (want 2) and Match(y) = %d (want 0)",
			ix.Match(x)["r1"], ix.Match(y)["r1"])
	}
}

func TestBackendsHaveSeparateCapacity(t *testing.T) {
	skipUntilStarted(t)
	ix := New(2)
	ab := BlockHashes(blocks("ab", 2))
	ix.Insert("r1", ab)
	ix.Insert("r2", BlockHashes(blocks("cd", 2)))
	if got := ix.Match(ab)["r1"]; got != 2 {
		t.Errorf("filling r2 must not evict from r1, but Match(ab)[r1] = %d", got)
	}
}

// Run with `go test -race ./internal/index` to check your locking.
func TestConcurrentUse(t *testing.T) {
	skipUntilStarted(t)
	ix := New(1000)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 200 {
				h := BlockHashes(blocks(fmt.Sprintf("%c%c", 'a'+g, 'a'+i%26), 3))
				ix.Insert(fmt.Sprintf("r%d", g%3), h)
				ix.Match(h)
			}
		}()
	}
	wg.Wait()
}
