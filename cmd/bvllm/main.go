// Command bvllm is a KV-cache-aware LLM inference router.

// bvllm -backends http://localhost:9001,http://localhost:9002 -policy round-robin
package main

import (
	"context"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/brandonviaje/bvLLM/internal/backend"
	"github.com/brandonviaje/bvLLM/internal/metrics"
	"github.com/brandonviaje/bvLLM/internal/policy"
	"github.com/brandonviaje/bvLLM/internal/proxy"
)

func main() {
	var (
		listen   = flag.String("listen", ":8080", "address to serve on")
		backends = flag.String("backends", "http://localhost:9001,http://localhost:9002,http://localhost:9003", "comma-separated backend URLs")
		polName  = flag.String("policy", "round-robin", "routing policy: "+strings.Join(policy.Names, ", "))
		slots    = flag.Int("slots", 4, "requests each backend runs at once (llama.cpp -np, fakellm -slots); 0 if unknown")
		ixBlocks = flag.Int("index-blocks", 2000, "16-token blocks the prefix index remembers per backend: the backend's KV cache size in tokens / 16 (llama.cpp: -c / 16)")
		verbose  = flag.Bool("v", false, "log every request")
	)
	flag.Parse()

	level := slog.LevelInfo
	if *verbose {
		level = slog.LevelDebug
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))

	if err := run(*listen, *backends, *polName, policy.Options{Slots: *slots, IndexBlocks: *ixBlocks}, logger); err != nil {
		logger.Error("exiting", "err", err)
		os.Exit(1)
	}
}

func run(listen, backendList, polName string, opts policy.Options, logger *slog.Logger) error {
	bs, err := backend.ParseList(backendList)
	if err != nil {
		return err
	}
	pol, err := policy.New(polName, opts)
	if err != nil {
		return err
	}
	p := proxy.New(bs, pol, metrics.New(pol.Name()), logger)

	srv := &http.Server{
		Addr:              listen,
		Handler:           p.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		// no WriteTimeout: would cut off long streamed replies
	}

	// stop cleanly on ctrl + c: stop accepting connections, let in-flight requests finish
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	logger.Info("bvLLM listening", "addr", listen, "policy", pol.Name(), "slots", opts.Slots, "index_blocks", opts.IndexBlocks, "backends", backendList)

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	logger.Info("shutting down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return srv.Shutdown(shutdownCtx)
}
