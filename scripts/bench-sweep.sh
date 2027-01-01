#!/usr/bin/env bash
# Benchmarks each policy at each rate, restarting fakellm and the router before every run so caches start cold.
set -euo pipefail
cd "$(dirname "$0")/.."

# bash reads this whole block before running it, so editing the file mid-sweep can't break a run
{

POLICIES="${POLICIES:-round-robin least-loaded}"
RATES="${RATES:-0.5 1 1.5 2}"                   # list them lowest first: a policy stops once it breaks
DURATION="${DURATION:-180s}"                    # how long each run keeps starting new sessions
SLOTS="${SLOTS:-4}"                             # requests each server runs at once, told to fakellm and the router
WORKLOAD="${WORKLOAD:-multiturn}"                # traffic loadgen sends: multiturn, shared-prefix or rag
LOADGEN_ARGS="${LOADGEN_ARGS:-}"                # extra loadgen flags, such as -system-tokens 2000
ROUTER_ARGS="${ROUTER_ARGS:-}"                  # extra router flags, such as -index-blocks 1200
SEED="${SEED:-1}"                               # same seed = same traffic for every policy
STOP_P99_MS="${STOP_P99_MS:-5000}"              # skip a policy's higher rates once its p99 TTFT passes this
OUT="${OUT:-bench/results/sweep-$(date +%Y%m%d-%H%M%S)}"
ROUTER_PORT=8080
BACKEND_PORTS=(9001 9002 9003)

# listening succeeds if something already accepts connections on the port.
listening() { (echo >"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

# wait_ready polls a health URL for up to 10s; on failure it shows the end of the server's log.
wait_ready() {
  for _ in $(seq 50); do
    curl -fs -o /dev/null "$1" && return 0
    sleep 0.2
  done
  echo "  no answer from $1; end of $2:" >&2
  tail -n 3 "$2" | sed 's/^/    /' >&2
  return 1
}

pids=()
stop_servers() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  pids=()
}
trap stop_servers EXIT

for port in "$ROUTER_PORT" "${BACKEND_PORTS[@]}"; do
  if listening "$port"; then
    echo "port $port is busy: stop make fake and make router first" >&2
    exit 1
  fi
done

go build -o bin/ ./cmd/...
mkdir -p "$OUT/logs"
echo "policy,rate,ok,failed,ttft_p50_ms,ttft_p90_ms,ttft_p99_ms,latency_p99_ms,cache_pct" >"$OUT/summary.csv"

declare -A stopped
total=$(($(wc -w <<<"$RATES") * $(wc -w <<<"$POLICIES")))
n=0
for rate in $RATES; do
  for policy in $POLICIES; do
    n=$((n + 1))
    name="$policy-rate$rate"
    if [[ -n "${stopped[$policy]:-}" ]]; then
      echo "[$n/$total] $name: skipped (${stopped[$policy]})"
      continue
    fi
    echo "[$n/$total] $name"

    ./bin/fakellm -replicas 3 -port "${BACKEND_PORTS[0]}" -slots "$SLOTS" >"$OUT/logs/fakellm-$name.log" 2>&1 &
    pids+=($!)
    for port in "${BACKEND_PORTS[@]}"; do wait_ready "http://127.0.0.1:$port/health" "$OUT/logs/fakellm-$name.log"; done

    ./bin/bvllm -policy "$policy" -slots "$SLOTS" $ROUTER_ARGS >"$OUT/logs/router-$name.log" 2>&1 &
    pids+=($!)
    if ! wait_ready "http://127.0.0.1:$ROUTER_PORT/healthz" "$OUT/logs/router-$name.log"; then
      stopped[$policy]="router didn't start"
      stop_servers
      continue
    fi

    ./bin/loadgen -workload "$WORKLOAD" $LOADGEN_ARGS -rate "$rate" -duration "$DURATION" -seed "$SEED" -out "$OUT/$name.csv" 2>&1 | tee "$OUT/$name.txt" | sed 's/^/  /'
    stop_servers

    # turn loadgen's printed summary into one CSV row of milliseconds
    awk -v policy="$policy" -v rate="$rate" '
      function ms(d,   a, v) {
        if (d ~ /µs$/) { sub(/µs$/, "", d); return d / 1000 }
        if (d ~ /ms$/) { sub(/ms$/, "", d); return d + 0 }
        if (d ~ /h/) { split(d, a, "h"); v += a[1] * 3600000; d = a[2] }
        if (d ~ /m/) { split(d, a, "m"); v += a[1] * 60000; d = a[2] }
        sub(/s$/, "", d); return v + d * 1000
      }
      $1 == "requests" { ok = $2; failed = $4 }
      $1 == "ttft"     { p50 = ms($3); p90 = ms($5); p99 = ms($7) }
      $1 == "latency"  { lat99 = ms($7) }
      $1 == "cache"    { cache = $2; sub(/%/, "", cache) }
      END { printf "%s,%s,%s,%s,%.0f,%.0f,%.0f,%.0f,%s\n", policy, rate, ok, failed, p50, p90, p99, lat99, cache }
    ' "$OUT/$name.txt" >>"$OUT/summary.csv"

    p99=$(tail -n 1 "$OUT/summary.csv" | cut -d, -f7)
    failed=$(tail -n 1 "$OUT/summary.csv" | cut -d, -f4)
    if ((p99 > STOP_P99_MS)); then stopped[$policy]="p99 TTFT ${p99}ms passed ${STOP_P99_MS}ms at rate $rate"; fi
    if ((failed > 0)); then stopped[$policy]="$failed requests failed at rate $rate"; fi
  done
done

echo
echo "summary ($OUT/summary.csv):"
column -s, -t <"$OUT/summary.csv" | sed 's/^/  /'
exit
}
