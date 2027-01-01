package policy

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/index"
	"github.com/brandonviaje/bvLLM/internal/openai"
)

// longPrompt is 62 full blocks (992 cached tokens when fully held). its requests claim 1000 tokens.
var longPrompt = strings.Repeat("x", 4000)

const longPromptTokens = 1000

func newPredicted(t *testing.T) *PredictedTTFT {
	t.Helper()
	p, err := NewPredictedTTFT(Options{Slots: 4})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestPredictedTradesCacheAgainstLoad(t *testing.T) {
	cases := []struct {
		name   string
		loads  []load
		holder int   // index of the backend that already holds longPrompt; -1 for none
		want   []int // indexes of the backends Pick may return
	}{
		{"idle holder wins", []load{{}, {}, {}}, 1, []int{1}},
		{"lightly busy holder still wins", []load{{}, {prefill: []int{500}}, {}}, 1, []int{1}},
		{"busy holder loses to an idle cold backend", []load{{}, {prefill: []int{3000}}, {}}, 1, []int{0, 2}},
		{"busy holder loses only to idle backends", []load{{prefill: []int{2000}}, {prefill: []int{3000}}, {}}, 1, []int{2}},
		{"no holder: least queued work wins", []load{{prefill: []int{300}}, {}, {prefill: []int{100}}}, -1, []int{1}},
		{"no holder, all idle: any backend", []load{{}, {}, {}}, -1, []int{0, 1, 2}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bs := backendsWithLoad(t, tc.loads...)
			// Pick inserts into the index, so build a fresh policy each time to keep cases independent
			for range 100 {
				p := newPredicted(t)
				if tc.holder >= 0 {
					p.ix.Insert(bs[tc.holder].Name, index.BlockHashes(longPrompt))
				}
				got := slices.Index(bs, p.Pick(&Request{Prompt: longPrompt, PromptTokens: longPromptTokens}, bs))
				if !slices.Contains(tc.want, got) {
					t.Fatalf("picked backend %d, want one of %v", got, tc.want)
				}
			}
		})
	}
}

func TestPredictedPartialMatchBeatsNone(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	p.ix.Insert(bs[0].Name, index.BlockHashes(longPrompt[:1000])) // the first 15 blocks only
	p.ix.Insert(bs[2].Name, index.BlockHashes(longPrompt[:3000])) // the first 46 blocks
	if got := p.Pick(&Request{Prompt: longPrompt, PromptTokens: longPromptTokens}, bs); got != bs[2] {
		t.Fatalf("picked %s, want %s with the longest cached prefix", got.Name, bs[2].Name)
	}
}

func TestPredictedCapsCachedAtPromptSize(t *testing.T) {
	p := newPredicted(t)
	bs := backendsWithLoad(t, load{prefill: []int{12}}, load{})
	prompt := strings.Repeat("s", index.BlockSize) // one block counts as 16 cached tokens, more than the prompt's 10
	p.ix.Insert(bs[0].Name, index.BlockHashes(prompt))
	// capped: holder 12 queued + 0 uncached = 12 vs idle 10; uncapped, the holder would score 12 - 6 = 6 and win
	if got := p.Pick(&Request{Prompt: prompt, PromptTokens: 10}, bs); got != bs[1] {
		t.Fatalf("picked %s, want %s: a holder can't save more tokens than the prompt has", got.Name, bs[1].Name)
	}
}

// Relies on Insert happening in Pick: move it to Observe and a repeated prompt can land anywhere.
func TestPredictedRepeatedPromptFollowsFirst(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	req := &Request{Prompt: longPrompt, PromptTokens: longPromptTokens}
	first := p.Pick(req, bs)
	for range 50 {
		if got := p.Pick(req, bs); got != first {
			t.Fatalf("repeat went to %s, want %s, which got the prompt first", got.Name, first.Name)
		}
	}
}

func TestPredictedSpreadsColdTiesEvenly(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	const picks = 3000
	counts := map[*backend.Backend]int{}
	for range picks {
		// shorter than one block, so nothing is ever cached and every pick is a three-way tie
		counts[p.Pick(&Request{Prompt: "hi", PromptTokens: 2}, bs)]++
	}
	// random picks don't split exactly, so allow ±20% around a fair share
	fair := picks / len(bs)
	for i, b := range bs {
		if c := counts[b]; c < fair*8/10 || c > fair*12/10 {
			t.Errorf("backend %d got %d of %d picks, want about %d", i, c, picks, fair)
		}
	}
}

func TestPredictedObserveLearnsSlowBackend(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	// backend 0 reports 2 ms per uncached token, twice the default
	for range 30 {
		p.Observe(&Request{}, bs[0], &Result{PromptTokens: 1000, CachedTokens: 0, PrefillMs: 2000})
	}
	for range 200 {
		if got := p.Pick(&Request{Prompt: "hi", PromptTokens: 2}, bs); got == bs[0] {
			t.Fatalf("picked %s, which has learned it is slower than the others", got.Name)
		}
	}
}

func TestPredictedObserveLearnsFastBackend(t *testing.T) {
	p := newPredicted(t)
	bs := backendsWithLoad(t, load{prefill: []int{1000}}, load{prefill: []int{700}}, load{prefill: []int{1000}})
	// backend 2 reports 0.5 ms per uncached token, so its 1000 queued tokens cost 500 ms, less than backend 1's 700
	for range 50 {
		p.Observe(&Request{}, bs[2], &Result{PromptTokens: 1000, CachedTokens: 200, PrefillMs: 400})
	}
	if got := p.Pick(&Request{Prompt: "hi", PromptTokens: 2}, bs); got != bs[2] {
		t.Fatalf("picked %s, want %s: it has more queued tokens but clears them twice as fast", got.Name, bs[2].Name)
	}
}

func TestPredictedObserveIgnoresUnusableResults(t *testing.T) {
	cases := []struct {
		name string
		res  Result
	}{
		{"cached tokens unknown", Result{PromptTokens: 1000, CachedTokens: -1, PrefillMs: 5000}},
		{"no prefill time", Result{PromptTokens: 1000, CachedTokens: 0, PrefillMs: 0}},
		{"everything cached", Result{PromptTokens: 1000, CachedTokens: 1000, PrefillMs: 5}},
		{"more cached than prompt", Result{PromptTokens: 100, CachedTokens: 200, PrefillMs: 5}},
		{"prompt size unknown", Result{PromptTokens: 0, CachedTokens: 0, PrefillMs: 5}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newPredicted(t)
			bs := testBackends(t, 3)
			for range 30 {
				res := tc.res
				p.Observe(&Request{}, bs[0], &res)
			}
			// if the bad result changed backend 0's cost, it would win or lose every tie instead of a third
			counts := map[*backend.Backend]int{}
			for range 900 {
				counts[p.Pick(&Request{Prompt: "hi", PromptTokens: 2}, bs)]++
			}
			for i, b := range bs {
				if c := counts[b]; c < 200 || c > 400 {
					t.Errorf("backend %d got %d of 900 picks, want about 300: the result should have been ignored", i, c)
				}
			}
		})
	}
}

// Run with `go test -race ./internal/policy` to check the locking around costs and the index.
func TestPredictedConcurrentUse(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Go(func() {
			for i := range 200 {
				req := &Request{Prompt: strings.Repeat(string(rune('a'+g)), 640), PromptTokens: 160}
				b := p.Pick(req, bs)
				p.Observe(req, b, &Result{PromptTokens: 160, CachedTokens: i % 100, PrefillMs: 80})
			}
		})
	}
	wg.Wait()
}

func TestNewBuildsPredictedTTFT(t *testing.T) {
	p, err := New("predicted-ttft", Options{Slots: 4})
	if err != nil {
		t.Fatal(err)
	}
	if p.Name() != "predicted-ttft" {
		t.Errorf("Name() = %q, want predicted-ttft", p.Name())
	}
}

func TestPredictedPickSetsPrefillTokens(t *testing.T) {
	cases := []struct {
		name  string
		loads []load
		held  string // the prefix backend 1 already holds
		want  int    // PrefillTokens after Pick: what the chosen backend still has to compute
	}{
		{"idle holder of the whole prompt: only the uncached tail", []load{{}, {}, {}}, longPrompt, longPromptTokens - 992},
		{"idle holder of part of it: the rest of the prompt", []load{{}, {}, {}}, longPrompt[:3000], longPromptTokens - 736},
		{"busy holder skipped: a cold backend computes everything", []load{{}, {prefill: []int{3000}}, {}}, longPrompt, longPromptTokens},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := newPredicted(t)
			bs := backendsWithLoad(t, tc.loads...)
			p.ix.Insert(bs[1].Name, index.BlockHashes(tc.held))
			// the proxy starts PrefillTokens at the whole prompt before calling Pick
			req := &Request{Prompt: longPrompt, PromptTokens: longPromptTokens, PrefillTokens: longPromptTokens}
			got := p.Pick(req, bs)
			if req.PrefillTokens != tc.want {
				t.Fatalf("picked %s, PrefillTokens = %d, want %d", got.Name, req.PrefillTokens, tc.want)
			}
		})
	}
}

// The bug the first benchmark found: queueing whole prompts made a burst on a held prefix spill onto cold backends.
func TestPredictedBurstOnHeldPrefixStaysOnHolder(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 3)
	p.ix.Insert(bs[1].Name, index.BlockHashes(longPrompt))
	for i := range 5 {
		prompt := longPrompt + fmt.Sprintf(" question %d", i) // the same 62-block prefix with a different short tail
		tokens := openai.EstimateTokens(prompt)
		req := &Request{Prompt: prompt, PromptTokens: tokens, PrefillTokens: tokens}
		got := p.Pick(req, bs)
		if got != bs[1] {
			t.Fatalf("request %d went to %s with %d tokens queued on the holder, want the holder %s", i, got.Name, bs[1].QueuedPrefillTokens(), bs[1].Name)
		}
		// queue it the way the proxy does, with no first token yet, so the burst piles up
		got.Begin(req.PrefillTokens)
	}
}

func TestPredictedRejectsNegativeSlots(t *testing.T) {
	if _, err := NewPredictedTTFT(Options{Slots: -1}); err == nil {
		t.Fatal("NewPredictedTTFT with -1 slots returned no error")
	}
	if _, err := NewPredictedTTFT(Options{IndexBlocks: -1}); err == nil {
		t.Fatal("NewPredictedTTFT with -1 index blocks returned no error")
	}
	if _, err := New("predicted-ttft", Options{Slots: -1}); err == nil {
		t.Fatal(`New("predicted-ttft", Options{Slots: -1}) returned no error`)
	}
}

func TestSlotWaitMs(t *testing.T) {
	cases := []struct {
		name     string
		inFlight int64
		slots    int
		want     float64
	}{
		{"a slot is free", 3, 4, 0},
		{"all slots busy: wait for one reply", 4, 4, 155},
		{"two waiting ahead: wait for three replies", 6, 4, 465},
		{"slots unknown", 10, 0, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := slotWaitMs(tc.inFlight, tc.slots, 620); got != tc.want {
				t.Errorf("slotWaitMs(%d, %d, 620) = %v, want %v", tc.inFlight, tc.slots, got, tc.want)
			}
		})
	}
}

func TestPredictedWeighsFullSlots(t *testing.T) {
	cases := []struct {
		name   string
		slots  int
		loads  []load
		holder int   // index of the backend that already holds longPrompt; -1 for none
		want   []int // indexes of the backends Pick may return
	}{
		{"full holder still beats recomputing 992 tokens", 4, []load{{}, {decoding: 4}}, 1, []int{1}},
		{"holder with 6 waiting for a slot loses", 4, []load{{}, {decoding: 10}}, 1, []int{0}},
		{"slot count unknown: in-flight requests are ignored", 0, []load{{}, {decoding: 10}}, 1, []int{1}},
		{"no holder: a free slot beats a full server", 4, []load{{decoding: 4}, {decoding: 3}}, -1, []int{1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			bs := backendsWithLoad(t, tc.loads...)
			for range 100 {
				p, err := NewPredictedTTFT(Options{Slots: tc.slots})
				if err != nil {
					t.Fatal(err)
				}
				if tc.holder >= 0 {
					p.ix.Insert(bs[tc.holder].Name, index.BlockHashes(longPrompt))
				}
				got := slices.Index(bs, p.Pick(&Request{Prompt: longPrompt, PromptTokens: longPromptTokens}, bs))
				if !slices.Contains(tc.want, got) {
					t.Fatalf("picked backend %d, want one of %v", got, tc.want)
				}
			}
		})
	}
}

func TestPredictedObserveLearnsReplyTime(t *testing.T) {
	p := newPredicted(t)
	bs := testBackends(t, 1)
	skipped := []*Result{
		{Status: 502, TTFT: 100 * time.Millisecond, Latency: 1100 * time.Millisecond},
		{Status: 200, TTFT: 0, Latency: 1100 * time.Millisecond},
		{Status: 200, TTFT: 100 * time.Millisecond, Latency: 100 * time.Millisecond},
	}
	for _, res := range skipped {
		p.Observe(&Request{}, bs[0], res)
	}
	if _, ok := p.reply[bs[0].Name]; ok {
		t.Fatalf("learned %v ms from results that should be skipped", p.reply[bs[0].Name])
	}
	p.Observe(&Request{}, bs[0], &Result{Status: 200, TTFT: 100 * time.Millisecond, Latency: 1100 * time.Millisecond, CachedTokens: -1})
	if got, want := p.reply[bs[0].Name], 0.9*defaultReplyMs+0.1*1000; math.Abs(got-want) > 1e-9 {
		t.Errorf("reply time after one 1000 ms sample = %v, want %v", got, want)
	}
}
