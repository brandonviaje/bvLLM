// Package policy decides which backend serves each request. This is the heart of bvLLM.
package policy

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/brandonviaje/bvLLM/internal/backend"
)

// Request is what a policy knows about a request when it picks a backend.
type Request struct {
	SessionID     string // from the X-Session-ID header; empty if the client didn't send one
	Prompt        string // the rendered prompt: the text the backend will prefix-cache
	PromptTokens  int    // estimated prompt length in tokens
	PrefillTokens int    // tokens the backend is expected to compute. starts at PromptTokens, cache-aware policies lower it in Pick
}

// Result is what happened to a request, reported to the policy after it finishes.
type Result struct {
	Status       int           // HTTP status bvLLM returned (499 if the client went away)
	TTFT         time.Duration // time to first token; 0 if none arrived or the reply wasn't streamed
	Latency      time.Duration // time to the last byte
	PromptTokens int           // as reported by the backend; 0 if unknown
	CachedTokens int           // prompt tokens the backend reused from its KV cache; -1 if unknown
	PrefillMs    float64       // backend-reported time to compute the uncached part; 0 if unknown
	Err          error
}

// Policy picks a backend per request; Pick and Observe run concurrently, so guard shared state.
type Policy interface {
	Name() string
	// Pick returns the backend that should serve req. backends is never empty.
	Pick(req *Request, backends []*backend.Backend) *backend.Backend
	// Observe is called after each request finishes; learning policies update their state here.
	Observe(req *Request, chosen *backend.Backend, res *Result)
}

// Names lists the policies, in the order you'll build them.
var Names = []string{"round-robin", "least-loaded", "sticky", "predicted-ttft"}

// Options holds what the router knows about its backends, for policies that need it.
type Options struct {
	Slots       int // requests each backend runs at once; 0 if unknown
	IndexBlocks int // 16-token blocks the prefix index remembers per backend; 0 for the default
}

// New returns the policy with the given name.
func New(name string, opts Options) (Policy, error) {
	var (
		p   Policy
		err error
	)
	switch name {
	case "round-robin":
		p = NewRoundRobin()
	case "least-loaded":
		p, err = NewLeastLoaded()
	case "sticky":
		p, err = NewSticky()
	case "predicted-ttft":
		p, err = NewPredictedTTFT(opts)
	default:
		return nil, fmt.Errorf("unknown policy %q (want one of %s)", name, strings.Join(Names, ", "))
	}
	if err != nil {
		// Return a literal nil: an interface holding a nil pointer is not equal to nil.
		return nil, err
	}
	return p, nil
}

// ErrNotImplemented is returned by the constructors of policies that are still TODOs.
var ErrNotImplemented = errors.New("not implemented yet")

func notImplemented(name, file string) error {
	return fmt.Errorf("policy %q: %w (see %s)", name, ErrNotImplemented, file)
}
