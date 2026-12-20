// metrics defines bvLLM's Prometheus metrics, served at GET /metrics.
package metrics

import (
	"net/http"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promauto"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Metrics holds bvLLM's collectors; every series has a constant "policy" label for comparing runs.
type Metrics struct {
	Requests     *prometheus.CounterVec   // by backend, code
	TTFT         *prometheus.HistogramVec // by backend
	Latency      *prometheus.HistogramVec // by backend
	InFlight     *prometheus.GaugeVec     // by backend
	PromptTokens *prometheus.CounterVec   // by backend: prompt tokens, as backends report them
	CachedTokens *prometheus.CounterVec   // by backend: of those, reused from the KV cache

	reg *prometheus.Registry
}

// New registers bvLLM's metrics on a fresh registry, so tests can create as many as they like.
func New(policy string) *Metrics {
	reg := prometheus.NewRegistry()
	reg.MustRegister(
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
	)
	f := promauto.With(reg)
	cl := prometheus.Labels{"policy": policy}
	return &Metrics{
		reg: reg,
		Requests: f.NewCounterVec(prometheus.CounterOpts{
			Name: "bvllm_requests_total", Help: "Chat completion requests, by backend and HTTP status.", ConstLabels: cl,
		}, []string{"backend", "code"}),
		TTFT: f.NewHistogramVec(prometheus.HistogramOpts{
			Name: "bvllm_ttft_seconds", Help: "Time to first token of streamed replies.", ConstLabels: cl,
			Buckets: prometheus.ExponentialBuckets(0.005, 2, 15), // 5ms to ~80s
		}, []string{"backend"}),
		Latency: f.NewHistogramVec(prometheus.HistogramOpts{
			Name: "bvllm_request_duration_seconds", Help: "Time to the last byte of the reply.", ConstLabels: cl,
			Buckets: prometheus.ExponentialBuckets(0.01, 2, 15), // 10ms to ~160s
		}, []string{"backend"}),
		InFlight: f.NewGaugeVec(prometheus.GaugeOpts{
			Name: "bvllm_inflight_requests", Help: "Requests in progress, by backend.", ConstLabels: cl,
		}, []string{"backend"}),
		PromptTokens: f.NewCounterVec(prometheus.CounterOpts{
			Name: "bvllm_backend_prompt_tokens_total", Help: "Prompt tokens, as reported by backends.", ConstLabels: cl,
		}, []string{"backend"}),
		CachedTokens: f.NewCounterVec(prometheus.CounterOpts{
			Name: "bvllm_backend_cached_tokens_total", Help: "Prompt tokens backends reused from their KV cache.", ConstLabels: cl,
		}, []string{"backend"}),
	}
}

// Handler serves the metrics in Prometheus' text format.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.reg, promhttp.HandlerOpts{})
}
