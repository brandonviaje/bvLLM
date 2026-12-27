# bvLLM

![CI](https://github.com/brandonviaje/bvLLM/actions/workflows/ci.yml/badge.svg)

**A KV-cache-aware LLM inference router in Go.** bvLLM sends each prompt to the model replica that has already seen most of it, so that replica can skip recomputing what's in its cache.

## Why

Before an LLM writes its first token it runs *prefill*: computes the attention keys and values (the KV cache) for every prompt token. Servers like vLLM and llama.cpp keep that cache, so a request that starts with an already-seen prefix (the same system prompt, chat history or document) skips most of the work.

Behind a round-robin load balancer, though, turn 5 of a conversation lands on a replica that never saw turns 1–4, and that replica recomputes all of it. bvLLM tracks which replica probably holds which prefixes and routes requests to reuse the cache, without piling every request onto one replica.

## Architecture

```mermaid
flowchart LR
    subgraph clients [Clients]
        chat["Chat apps<br/>any OpenAI client"]
        loadgen["loadgen<br/>cmd/loadgen"]
        batch["Batch planner<br/>internal/batch"]
    end

    subgraph router ["bvLLM router: cmd/bvllm on :8080"]
        proxy["proxy<br/>internal/proxy"]
        policy["policy<br/>internal/policy"]
        index["prefix index<br/>internal/index"]
        tracker["backend tracker<br/>internal/backend"]
        metrics["metrics<br/>internal/metrics"]
    end

    replicas["Model replicas on :9001-9003<br/>fakellm, llama.cpp or vLLM"]
    csv[("results CSV")]

    subgraph obs [Observability]
        prom["Prometheus :9090"]
        graf["Grafana :3000"]
    end

    chat -->|"POST /v1/chat/completions"| proxy
    loadgen -->|"same API, plus X-Session-ID"| proxy
    loadgen --> csv
    batch -.->|"ordered prompts, not wired yet"| proxy
    proxy -->|"Pick, then Observe"| policy
    policy -->|"Match, Insert"| index
    policy -->|"reads load"| tracker
    proxy -->|"Begin, FirstToken, End"| tracker
    proxy -->|"forward request"| replicas
    replicas -->|"SSE tokens + cache stats"| proxy
    proxy -->|"record"| metrics
    prom -->|"scrape /metrics"| metrics
    graf -->|"query"| prom

    classDef stub stroke-dasharray: 5 5
    class batch,index stub
```

Dashed boxes are stubs. [docs/architecture.md](docs/architecture.md) explains what each component does and how a request flows through them.

## What's here

| Piece | Where | Status |
|---|---|---|
| OpenAI-compatible streaming proxy | `internal/proxy` | done |
| Round-robin policy | `internal/policy/roundrobin.go` | done (use it as a template) |
| Least-loaded policy: fewest queued prefill tokens, then fewest in flight | `internal/policy/leastloaded.go` | done |
| Sticky-session policy | `internal/policy/sticky.go` | **week 1** |
| Prefix index: chained block hashes + per-backend LRU | `internal/index` | **week 2** (spec tests included) |
| Predicted-TTFT policy | `internal/policy/predicted.go` | **week 2** |
| Shared-prefix and RAG workloads | `internal/workload` | **week 2** |
| Batch planner for running an LLM over a table | `internal/batch` | **week 3** |
| Simulated backends with prefix caches | `cmd/fakellm`, `internal/fakellm` | done |
| Open-loop load generator | `cmd/loadgen` | done (multi-turn chat workload) |
| Benchmark sweep and chart | `scripts/bench-sweep.sh`, `cmd/benchplot` | done (`make sweep`, `make plot`) |
| Prometheus metrics | `internal/metrics` | done (Grafana dashboard is week 3) |

## How to Run: no GPU, no model

Run each command in its own terminal:

```sh
make fake                  # 3 simulated backends on :9001-9003
make router                # bvLLM on :8080, round-robin
make bench DURATION=30s    # multi-turn chat traffic: prints a summary, saves a CSV
make sweep                 # every policy at several rates, fresh servers each run (stop the three above first)
```

`fakellm` models what matters for routing. Prefill runs one request at a time and costs time per uncached token. Decode runs in parallel. Each replica keeps a limited cache of recent conversations. Its flags (`-prefill-tps`, `-decode-tps`, `-slots`, `-cache-entries`) change those numbers.

## With a real model

```sh
make model                 # Qwen2.5-0.5B-Instruct, Q4_K_M (~490 MB), into models/
make llama                 # 3 llama.cpp replicas on :9001-9003 (CPU; NGL=99 for GPU)
```

CPU prefill is slow, which makes cache hits easy to see. On a GPU, use longer prompts (`loadgen -system-tokens 2000`) or a bigger model, so prefill takes long enough to be worth saving.

To build `llama-server` with CUDA for an RTX 20-series GPU (compute capability 7.5):

```sh
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --config Release -j --target llama-server
```

Then run `LLAMA_SERVER=~/llama.cpp/build/bin/llama-server NGL=99 make llama`.

## Observability

`make up` starts Prometheus (:9090) and Grafana (:3000) with Docker. bvLLM serves metrics at `localhost:8080/metrics`:

- `bvllm_ttft_seconds`: time to first token, per backend
- `bvllm_backend_cached_tokens_total` ÷ `bvllm_backend_prompt_tokens_total`: the real cache hit rate, as the backends report it
- `bvllm_inflight_requests`, `bvllm_requests_total`, `bvllm_request_duration_seconds`

## Roadmap

**Week 1: baselines**
- [x] Streaming proxy, round-robin, fakellm, loadgen, metrics
- [x] `least-loaded` policy: `internal/policy/leastloaded.go`
- [x] `sticky` policy with rendezvous hashing: `internal/policy/sticky.go`
- [x] Baseline numbers for all three, on fakellm and on llama.cpp

**Week 2: the smart router**
- [x] Prefix index: set `started = true` in `internal/index/index_test.go`, then make `go test -race ./internal/index` pass
- [ ] `predicted-ttft` policy: `internal/policy/predicted.go`
- [ ] `shared-prefix` and `rag` workloads: where sticky sessions lose
- [ ] Plots: TTFT distribution per policy; p99 TTFT as request rate rises

**Week 3: batch mode and polish**
- [ ] `OptimizedPlan` in `internal/batch`, plus a way to run it (`POST /v1/batch` or `cmd/batch`)
- [ ] Naive vs optimized: job time, recomputed tokens, answer agreement
- [ ] Grafana dashboard, a Results section below, and a 2-minute demo video

**Stretch**
- [ ] Exact index from vLLM's KV-cache events, instead of a guessed one
- [ ] A simulator calibrated against real runs, to test policies at 64+ replicas
- [ ] Run bvLLM as an Envoy `ext_proc` endpoint picker 

## Benchmarking rules

- **Open-loop arrivals** (loadgen's default). Benchmarks that wait for each reply before sending the next slow down along with the server, which hides queueing.
- **Always include sticky sessions** as a baseline.
- **Report p50 and p99**, and raise `-rate` until each policy breaks down.
- **Hold everything else fixed** across policies: same workload, same `-seed`, same hardware.

## Results

Round-robin vs. least-loaded on fakellm: 3 replicas, multi-turn chat (6 turns per session, 500-token shared system prompt), 180 s per run, the same seed for every policy, and fresh servers before every run. Reproduce with `make sweep && make plot`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/ttft-vs-rate-dark.svg">
  <img alt="p50 and p99 time to first token vs. request rate for round-robin and least-loaded" src="docs/images/ttft-vs-rate-light.svg">
</picture>

| Sessions/s | Policy | TTFT p50 | TTFT p99 | Prompt tokens reused |
|---|---|---|---|---|
| 0.5 | round-robin | 182 ms | 662 ms | 77.2% |
| 0.5 | least-loaded | 179 ms | 660 ms | 78.9% |
| 1 | round-robin | 183 ms | 782 ms | 77.8% |
| 1 | least-loaded | 182 ms | 678 ms | 77.8% |
| 1.5 | round-robin | 307 ms | 1,287 ms | 76.1% |
| 1.5 | least-loaded | **245 ms** | **1,025 ms** | 76.6% |
| 2 | round-robin | 3,543 ms | 23,381 ms | 65.7% |
| 2 | least-loaded | 6,749 ms | 15,313 ms | 63.6% |

Both policies see identical requests, so runs are compared request by request, with a bootstrap 95% interval deciding what's bigger than noise.

- **0.5/s: no difference.** Servers are rarely busy, so where a request goes doesn't matter.
- **1/s: probably better.** p99 is 13% lower, but the interval still includes zero.
- **1.5/s: least-loaded wins.** p50 and p99 are both 20% lower, well outside the noise.
- **2/s: both are overloaded.** The traffic needs roughly 660k-700k uncached prompt tokens prefilled, more than 3 replicas at 1,000 tokens/s can keep up with, so TTFT climbs for the whole run. Round-robin splits requests evenly but not work: one replica happened to get 22% less prefill (more cache hits) and stayed fast, while the other two reached 24 s. That fast replica is why round-robin's median looks better. Least-loaded spreads the work evenly, so every replica is equally slow and p99 is 35% lower. Mean TTFT is the same for both: rerouting can't fix overload, only doing less work can. Both reuse just 64-66% of prompt tokens here, which is the case for cache-aware routing.

## Reading

- Sam Rose, [*Load Balancing*](https://samwho.dev/load-balancing/): interactive intro to round-robin, least-connections and other load-balancing strategies
- Sam Rose, [*Rendezvous Hashing*](https://randorithms.com/2020/12/26/rendezvous-hashing.html): Introduction to rendezvous hashing and consistent request assignment.
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention)
- NVIDIA Dynamo documentation: KV-cache-aware routing
- *Preble: Efficient Distributed Prompt Scheduling for LLM Serving*, and *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- Liu et al., *Optimizing LLM Queries in Relational Workloads* (for batch mode)
