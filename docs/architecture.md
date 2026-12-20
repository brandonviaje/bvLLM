# Architecture

bvLLM is an HTTP router that sits between clients and a set of model replicas. Every request goes through it, and it picks a replica based on what each replica has cached and how busy it is.

## Components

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

Dashed boxes are stubs that don't do anything yet.

| Component | Code | What it does | Status |
|---|---|---|---|
| Router | `cmd/bvllm` | Reads flags, wires the pieces below together, serves HTTP on :8080, and shuts down cleanly on Ctrl-C. | working |
| Proxy | `internal/proxy` | Handles `POST /v1/chat/completions`: parses the request, asks the policy for a replica, forwards the request, streams the reply back, then reports the result to the policy and the metrics. Also serves `/metrics` and `/healthz`. | working |
| Policy | `internal/policy` | Decides which replica gets each request (`Pick`) and learns from finished requests (`Observe`). | round-robin works; least-loaded, sticky and predicted-TTFT are stubs |
| Prefix index | `internal/index` | Tracks which prompt prefixes each replica probably has in its KV cache, as chained block hashes with LRU eviction. Used by predicted-TTFT. | stub |
| Backend tracker | `internal/backend` | The replica list, plus live load per replica: requests in flight and prompt tokens still waiting for prefill. | working |
| Metrics | `internal/metrics` | Prometheus metrics: time to first token, latency, requests in flight, and prompt vs. cached tokens per replica. | working |
| API types | `internal/openai` | Shared request and streaming types, prompt rendering, token estimates, and parsing of cache stats from llama.cpp and vLLM responses. Used by the proxy, fakellm and loadgen. | working |
| Model replicas | `cmd/fakellm`, `scripts/llama-replicas.sh` | OpenAI-compatible servers on :9001-9003. fakellm simulates prefill, decode and a prefix cache without a GPU; llama.cpp runs a real model. The router treats them the same. | working |
| Load generator | `cmd/loadgen`, `internal/workload` | Starts chat sessions on a Poisson schedule, sends them through the router, prints p50/p90/p99 latency and writes one CSV row per request. | multi-turn works; shared-prefix and RAG are stubs |
| Batch planner | `internal/batch` | Turns a table plus an instruction into one prompt per row, ordered so consecutive prompts share prefixes. | naive order works; optimized order is a stub; not wired to the router |
| Observability | `deploy/` | Prometheus scrapes the router and llama.cpp; Grafana charts the data. | config written, untested |

## Request flow

What happens to one streamed chat request:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client or loadgen
    participant P as proxy
    participant Pol as policy
    participant T as backend tracker
    participant R as replica
    participant M as metrics

    C->>P: POST /v1/chat/completions with stream true
    P->>P: Parse JSON, render prompt, estimate tokens
    P->>Pol: Pick(request)
    Pol-->>P: chosen replica
    P->>T: Begin(prompt tokens)
    P->>R: Forward the original request body
    Note over R: Prefill computes the KV cache for uncached tokens
    R-->>P: First SSE chunk
    P-->>C: Relay and flush, TTFT measured here
    P->>T: FirstToken()
    R-->>P: Remaining chunks, then cache stats
    P-->>C: Relay until the DONE marker
    P->>T: End()
    P->>Pol: Observe(result)
    P->>M: Record TTFT, latency and cached tokens
```

## How the pieces connect

- **The `Policy` interface is the only routing contract.** The proxy gives a policy a `Request` (session ID, rendered prompt, estimated tokens) and gets back a replica. When the request finishes, the proxy hands over a `Result` (status, TTFT, latency, and the replica's own count of prompt and cached tokens). A new policy implements `Pick` and `Observe` and gets a case in `policy.New`.
- **Load is tracked per replica.** The proxy calls `Begin` when it forwards a request, `FirstToken` when the first token arrives and `End` when the request finishes. Policies read the resulting counters (`InFlight`, `QueuedPrefillTokens`). They're atomics because many requests update them at once.
- **Cache stats come from the replicas themselves.** llama.cpp and fakellm report cached tokens in `timings`, vLLM in `usage`, and `openai.Stats` turns either into one format. The numbers feed the policy (`Observe`), the metrics and the loadgen CSV, so you can compare what the router predicted with what actually happened.
- **Everything speaks the same API.** loadgen, the router, fakellm and llama.cpp all use OpenAI chat completions with SSE streaming. Pieces swap without code changes: point loadgen straight at a replica for a baseline, or put the router in front of fakellm or llama.cpp.

## Ports

| Port | Service |
|---|---|
| 8080 | bvLLM router: `/v1/chat/completions`, `/metrics`, `/healthz` |
| 9001-9003 | model replicas (fakellm or llama.cpp) |
| 9090 | Prometheus |
| 3000 | Grafana |
