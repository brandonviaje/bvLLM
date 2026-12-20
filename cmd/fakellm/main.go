// Command fakellm runs simulated model servers with prefix caches, so you can test bvLLM without a GPU.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/brandonviaje/bvLLM/internal/fakellm"
)

func main() {
	var (
		replicas  = flag.Int("replicas", 3, "number of servers, on consecutive ports")
		port      = flag.Int("port", 9001, "port of the first server")
		slots     = flag.Int("slots", 4, "requests each server processes at once")
		cache     = flag.Int("cache-entries", 16, "conversations each server keeps in its prefix cache")
		prefill   = flag.Float64("prefill-tps", 1000, "prompt tokens computed per second (one prefill at a time per server)")
		decode    = flag.Float64("decode-tps", 50, "output tokens per second, per request")
		maxTokens = flag.Int("max-tokens", 32, "reply length when a request doesn't set max_tokens")
	)
	flag.Parse()
	logger := slog.New(slog.NewTextHandler(os.Stderr, nil))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	var (
		wg      sync.WaitGroup
		failed  atomic.Bool
		servers []*http.Server
	)
	for i := range *replicas {
		addr := fmt.Sprintf(":%d", *port+i)
		s := fakellm.New(fakellm.Config{
			Name: fmt.Sprint(*port + i), Slots: *slots, CacheEntries: *cache,
			PrefillTPS: *prefill, DecodeTPS: *decode, MaxTokens: *maxTokens,
		})
		srv := &http.Server{Addr: addr, Handler: s.Handler(), ReadHeaderTimeout: 10 * time.Second}
		servers = append(servers, srv)
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
				logger.Error("server failed", "addr", addr, "err", err)
				failed.Store(true)
				stop()
			}
		}()
	}
	logger.Info("fakellm running", "replicas", *replicas, "ports", fmt.Sprintf("%d-%d", *port, *port+*replicas-1),
		"prefill_tps", *prefill, "decode_tps", *decode, "slots", *slots, "cache_entries", *cache)

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for _, srv := range servers {
		srv.Shutdown(shutdownCtx)
	}
	wg.Wait()
	if failed.Load() {
		os.Exit(1)
	}
}
