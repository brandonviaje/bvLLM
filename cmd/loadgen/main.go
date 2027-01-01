// command loadgen sends chat traffic to bvLLM (or straight to one backend), prints a latency summary, and can write every request to a CSV file for plotting

// Sessions arrive open-loop (Poisson, at -rate per second), so a slow server can't hide its queueing.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math/rand/v2"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/brandonviaje/bvLLM/internal/openai"
	"github.com/brandonviaje/bvLLM/internal/workload"
)

func main() {
	var (
		target    = flag.String("url", "http://localhost:8080", "base URL of bvLLM, or of a single backend")
		wlName    = flag.String("workload", "multiturn", "traffic to send: "+strings.Join(workload.Names, ", "))
		rate      = flag.Float64("rate", 0.5, "new sessions per second (Poisson arrivals)")
		duration  = flag.Duration("duration", time.Minute, "how long to keep starting sessions")
		turns     = flag.Int("turns", 6, "requests per session (multiturn)")
		think     = flag.Duration("think", time.Second, "mean pause between a reply and the next turn")
		sysTokens = flag.Int("system-tokens", 500, "system prompt length, in tokens")
		usrTokens = flag.Int("user-tokens", 60, "user message length, in tokens")
		agents    = flag.Int("agents", 24, "distinct agent system prompts (shared-prefix)")
		docs      = flag.Int("docs", 200, "documents to ask about (rag)")
		docTokens = flag.Int("doc-tokens", 1500, "document length, in tokens (rag)")
		zipf      = flag.Float64("zipf", 1.1, "popularity skew of agents and documents: 0 for uniform, else above 1 (shared-prefix, rag)")
		maxTokens = flag.Int("max-tokens", 32, "reply length to ask for")
		seed      = flag.Uint64("seed", 1, "random seed: the same seed sends the same traffic")
		out       = flag.String("out", "", "write one CSV row per request to this file")
		model     = flag.String("model", "default", "model name to put in requests")
	)
	flag.Parse()
	if *rate <= 0 {
		fatal(errors.New("-rate must be positive"))
	}
	wl, err := workload.New(*wlName, workload.Config{
		Turns: *turns, SystemTokens: *sysTokens, UserTokens: *usrTokens,
		Agents: *agents, Docs: *docs, DocTokens: *docTokens, Zipf: *zipf,
	})
	if err != nil {
		fatal(err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	c := &client{
		url: strings.TrimRight(*target, "/"), model: *model, maxTokens: *maxTokens, t0: time.Now(),
		// The default of 2 idle connections per host would make most requests open a new one.
		http: &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 1024}},
	}
	fmt.Fprintf(os.Stderr, "loadgen: %s, %.2f sessions/s for %s against %s (Ctrl-C stops early)\n",
		wl.Name(), *rate, *duration, c.url)

	recs := run(ctx, c, wl, *rate, *duration, *think, *seed)
	summarize(os.Stdout, recs, time.Since(c.t0))
	if *out != "" {
		if err := writeCSV(*out, recs); err != nil {
			fatal(err)
		}
		fmt.Fprintf(os.Stderr, "loadgen: wrote %d rows to %s\n", len(recs), *out)
	}
}

// record is one request's outcome, and one row of the CSV.
type record struct {
	session, turn int
	start         time.Duration // when it was sent, from start of the run
	ttft, latency time.Duration
	backend       string // from the X-Bvllm-Backend header
	status        int
	promptTokens  int
	cachedTokens  int // -1 if the backend didn't say
	chunks        int // streamed chunks that carried text
	err           string
}

// run starts sessions on a Poisson schedule until duration has passed, waits for them to finish and returns every request's record.
func run(ctx context.Context, c *client, wl workload.Workload, rate float64, duration, think time.Duration, seed uint64) []record {
	results := make(chan record, 256)
	var recs []record
	collected := make(chan struct{})
	go func() {
		for r := range results {
			recs = append(recs, r)
		}
		close(collected)
	}()

	arrivals := rand.New(rand.NewPCG(seed, 0))
	var wg sync.WaitGroup
	next, deadline := c.t0, c.t0.Add(duration)
	for id := 0; ; id++ {
		// exponentially distributed gaps make a Poisson process: arrivals are independent of each other and of how the server is doing.
		next = next.Add(time.Duration(arrivals.ExpFloat64() / rate * float64(time.Second)))
		if next.After(deadline) || !sleepUntil(ctx, next) {
			break
		}
		rng := rand.New(rand.NewPCG(seed, uint64(id)+1))
		sess := wl.NewSession(id, rng)
		wg.Add(1)
		go func() {
			defer wg.Done()
			runSession(ctx, c, sess, id, rng, think, results)
		}()
	}
	wg.Wait()
	close(results)
	<-collected
	return recs
}

// sends a session's requests in order, pausing a random "think time" between a reply and the next message
func runSession(ctx context.Context, c *client, sess workload.Session, id int, rng *rand.Rand, think time.Duration, out chan<- record) {
	reply := ""
	for turn := 1; ; turn++ {
		msgs, ok := sess.Next(reply)
		if !ok {
			return
		}
		rec, text := c.send(ctx, msgs, fmt.Sprintf("session-%d", id))
		rec.session, rec.turn = id, turn
		out <- rec
		if rec.err != "" {
			return // the conversation can't go on without a reply
		}
		reply = text
		if think > 0 && !sleepUntil(ctx, time.Now().Add(time.Duration(rng.ExpFloat64()*float64(think)))) {
			return
		}
	}
}

type client struct {
	url       string
	model     string
	maxTokens int
	t0        time.Time
	http      *http.Client
}

// send makes one streamed chat request and returns its record and the reply text.
func (c *client) send(ctx context.Context, msgs []openai.Message, sessionID string) (record, string) {
	body, err := json.Marshal(map[string]any{
		"model": c.model, "messages": msgs, "stream": true, "max_tokens": c.maxTokens,
	})
	if err != nil {
		return record{err: err.Error()}, ""
	}
	start := time.Now()
	rec := record{start: start.Sub(c.t0), cachedTokens: -1}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		rec.err = err.Error()
		return rec, ""
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Session-ID", sessionID)

	resp, err := c.http.Do(req)
	if err != nil {
		rec.err, rec.latency = err.Error(), time.Since(start)
		return rec, ""
	}
	defer resp.Body.Close()
	rec.status, rec.backend = resp.StatusCode, resp.Header.Get("X-Bvllm-Backend")
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		rec.err = fmt.Sprintf("status %d: %s", resp.StatusCode, bytes.TrimSpace(msg))
		rec.latency = time.Since(start)
		return rec, ""
	}

	var (
		reply   strings.Builder
		usage   *openai.Usage
		timings *openai.Timings
	)
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 64<<10), 4<<20)
	for sc.Scan() {
		data, ok := openai.SSEData(sc.Bytes())
		if !ok || openai.IsDone(data) {
			continue
		}
		var ch openai.StreamChunk
		if json.Unmarshal(data, &ch) != nil {
			continue
		}
		if t := ch.Text(); t != "" {
			if rec.ttft == 0 {
				rec.ttft = time.Since(start)
			}
			reply.WriteString(t)
			rec.chunks++
		}
		if ch.Usage != nil {
			usage = ch.Usage
		}
		if ch.Timings != nil {
			timings = ch.Timings
		}
	}
	rec.latency = time.Since(start)
	if err := sc.Err(); err != nil {
		rec.err = err.Error()
	}
	if st := openai.Stats(usage, timings); st.Known {
		rec.promptTokens, rec.cachedTokens = st.PromptTokens, st.CachedTokens
	}
	return rec, reply.String()
}

func summarize(w io.Writer, recs []record, elapsed time.Duration) {
	var (
		ttft, lat      []time.Duration
		failed         int
		prompt, cached int
		perBackend     = map[string]int{}
	)
	for _, r := range recs {
		if r.err != "" {
			failed++
			continue
		}
		lat = append(lat, r.latency)
		if r.ttft > 0 {
			ttft = append(ttft, r.ttft)
		}
		perBackend[r.backend]++
		if r.cachedTokens >= 0 {
			prompt += r.promptTokens
			cached += r.cachedTokens
		}
	}
	fmt.Fprintf(w, "requests  %d ok, %d failed, %.2f req/s over %s\n",
		len(lat), failed, float64(len(lat))/elapsed.Seconds(), elapsed.Round(time.Second))
	if len(lat) == 0 {
		return
	}
	fmt.Fprintf(w, "ttft      p50 %-9s p90 %-9s p99 %s\n", pct(ttft, 50), pct(ttft, 90), pct(ttft, 99))
	fmt.Fprintf(w, "latency   p50 %-9s p90 %-9s p99 %s\n", pct(lat, 50), pct(lat, 90), pct(lat, 99))
	if prompt > 0 {
		fmt.Fprintf(w, "cache     %.1f%% of prompt tokens reused (as reported by the backends)\n",
			100*float64(cached)/float64(prompt))
	}
	var parts []string
	for _, name := range slices.Sorted(maps.Keys(perBackend)) {
		label := name
		if label == "" {
			label = "(no X-Bvllm-Backend header)"
		}
		parts = append(parts, fmt.Sprintf("%s=%d", label, perBackend[name]))
	}
	fmt.Fprintf(w, "backends  %s\n", strings.Join(parts, "  "))
}

// pct returns the p-th percentile of ds (nearest-rank method).
func pct(ds []time.Duration, p float64) string {
	if len(ds) == 0 {
		return "-"
	}
	s := slices.Clone(ds)
	slices.Sort(s)
	i := int(float64(len(s))*p/100+0.999999) - 1
	return s[max(min(i, len(s)-1), 0)].Round(time.Millisecond).String()
}

func writeCSV(path string, recs []record) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	slices.SortFunc(recs, func(a, b record) int { return int(a.start - b.start) })

	w := csv.NewWriter(f)
	w.Write([]string{"session", "turn", "start_ms", "ttft_ms", "latency_ms", "backend", "status",
		"prompt_tokens", "cached_tokens", "chunks", "error"})
	itoa := strconv.Itoa
	ms := func(d time.Duration) string { return strconv.FormatFloat(float64(d.Microseconds())/1000, 'f', 1, 64) }
	for _, r := range recs {
		w.Write([]string{itoa(r.session), itoa(r.turn), ms(r.start), ms(r.ttft), ms(r.latency), r.backend,
			itoa(r.status), itoa(r.promptTokens), itoa(r.cachedTokens), itoa(r.chunks), r.err})
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}
	return f.Close()
}

func sleepUntil(ctx context.Context, t time.Time) bool {
	d := time.Until(t)
	if d <= 0 {
		return ctx.Err() == nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-ctx.Done():
		return false
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "loadgen:", err)
	os.Exit(1)
}
