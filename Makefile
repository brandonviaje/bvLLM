# bvLLM: common commands. run `make help` to list them.
GO       ?= go
POLICY   ?= round-robin
SLOTS    ?= 4
WORKLOAD ?= multiturn
RATE     ?= 0.5
DURATION ?= 60s
POLICIES ?= round-robin least-loaded
RATES    ?= 0.5 1 1.5 2
SWEEP_DURATION ?= 180s
SUMMARY  ?= $(lastword $(sort $(wildcard bench/results/sweep-*/summary.csv)))

.PHONY: help build test race vet fmt fake router bench sweep plot model llama up down clean

help: ## list the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-7s %s\n", $$1, $$2}'

build: ## compile bvllm, fakellm and loadgen into bin/
	$(GO) build -o bin/ ./cmd/...

test: ## run the tests
	$(GO) test ./...

race: ## run the tests with the race detector (do this before trusting concurrent code)
	$(GO) test -race ./...

vet: ## run go vet
	$(GO) vet ./...

fmt: ## format the code
	gofmt -w .

fake: build ## start 3 simulated backends on :9001-9003 (no model or GPU needed)
	./bin/fakellm -replicas 3 -port 9001 -slots $(SLOTS)

router: build ## start bvLLM on :8080 (POLICY=round-robin, SLOTS=4)
	./bin/bvllm -policy $(POLICY) -slots $(SLOTS)

# POLICY here only names the results file: set the same POLICY on `make router`.
bench: build ## send multi-turn chat traffic through bvLLM (RATE, DURATION), save a CSV
	@mkdir -p bench/results
	./bin/loadgen -rate $(RATE) -duration $(DURATION) \
		-out bench/results/$(POLICY)-rate$(RATE)-$$(date +%Y%m%d-%H%M%S).csv

sweep: build ## benchmark every policy at several rates (POLICIES, RATES, SWEEP_DURATION, WORKLOAD), restarting servers each run
	POLICIES="$(POLICIES)" RATES="$(RATES)" SLOTS="$(SLOTS)" WORKLOAD="$(WORKLOAD)" LOADGEN_ARGS="$(LOADGEN_ARGS)" ROUTER_ARGS="$(ROUTER_ARGS)" DURATION="$(SWEEP_DURATION)" ./scripts/bench-sweep.sh

plot: ## chart p50/p99 TTFT vs rate from the latest sweep (SUMMARY=path/to/summary.csv) into docs/images/
	@test -n "$(SUMMARY)" || { echo "no sweep found: run make sweep first"; exit 1; }
	@mkdir -p docs/images
	$(GO) run ./cmd/benchplot -in $(SUMMARY) -theme light -out docs/images/ttft-vs-rate-light.svg
	$(GO) run ./cmd/benchplot -in $(SUMMARY) -theme dark -out docs/images/ttft-vs-rate-dark.svg

model: ## download the default model into models/
	./scripts/download-model.sh

llama: ## start 3 llama.cpp replicas on :9001-9003 (needs llama-server. NGL=99 for GPU)
	./scripts/llama-replicas.sh

up: ## start Prometheus (:9090) and Grafana (:3000) in Docker
	docker compose -f deploy/docker-compose.yml up -d

down: ## stop Prometheus and Grafana
	docker compose -f deploy/docker-compose.yml down

clean: ## remove build output
	rm -rf bin
