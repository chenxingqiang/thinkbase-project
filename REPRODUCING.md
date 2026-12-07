# Reproducing the AgentISA Paper Numbers

This file anchors the paper's reproducibility claims. The numbers in Section 5
are generated from the repository state whose build produces the submitted PDF;
the commit hash is recorded below at submission time.

## Version anchor

- Repository state: the commit tagged for the submission build of
  `docs/AgentISA.pdf` (run `git rev-parse HEAD` in the artifact root; the
  submission snapshot is the parent of any post-camera fix).
- Runtime: Python 3.14 with the packages listed in `requirements.txt`. Those
  pins are lower bounds (`>=`); `requirements.lock` records the exact 155
  distributions the committed results were produced with. The lockfile needs
  Python 3.11 or newer (`pandas==3.0.6`). `venv/` is not committed. Create
  the environment with
  `python3 -m venv venv && ./venv/bin/pip install -r requirements.lock`. Every command below assumes `./venv/bin/python`; the
  `python` / `python3` spellings work only when that interpreter is on `PATH`.
- Build: `python3 scripts/build_paper.py` regenerates `docs/AgentISA.tex`
  and `docs/AgentISA.pdf` (main paper, ACM `acmart` sigconf two-column)
  plus `docs/AgentISA_supplementary.tex` and
  `docs/AgentISA_supplementary.pdf` (Appendices A--H) from
  `docs/AgentISA.md` and `docs/AgentISA_supplementary.md`.

## Functional tests

```bash
python -m pytest tests/core/isa/test_coordination.py \
                 tests/core/instructions/test_agent_coordination.py -q
# 30 + 13 = 43 passed

python -m pytest tests/system/ -q

python -m pytest tests/ -q
# 1457 passed, 14 skipped, 13 subtests passed (full suite)
```

Note: the coordination tests initialize a local Ray session; on machines
where `$HOME` is not writable, redirect `HOME` to a writable directory first.
The workflow API test binds its Ray dashboard to `127.0.0.1`.
If a SOCKS proxy is exported (`all_proxy=socks5://…`) and `socksio` is not
installed, un-set it before collecting the suite — `litellm` fetches its
model-cost map through `httpx` at import time and fails collection otherwise
(`env -u all_proxy -u ALL_PROXY …`).

## Regenerating Section 5

| Paper section | Command | Raw results |
| --- | --- | --- |
| 5.2–5.5 | `python examples/benchmarks/isa_microbench.py --experiments cache compiler dynamic ablation paired_ablation --seeds 5` | `examples/benchmarks/isa_microbench_results.json` |
| 5.7 (real-gateway cache) | `python examples/benchmarks/isa_real_llm_bench.py --backend gateway --tasks 200 --seeds 1 --zipf 0.5 1.0 1.5 --max-tokens 64` (`--backend gateway` is required; the CLI default is the offline mock) | `examples/benchmarks/isa_real_llm_results.json` |
| 5.6 | covered by the functional tests above | — |
| 5.7 / 5.7.1 | `python examples/paper_real_llm_compiler_test.py --backend real --scale paper` (add `--backend mock` for the offline mock) | `examples/paper_real_llm_compiler_results_mock.json`, `examples/paper_real_llm_compiler_results_real.json` |
| 5.8 | `./venv/bin/python examples/system_task_demo.py --output examples/system_task_results.json`; battery: `./venv/bin/python examples/system_task_workload.py --json examples/system_task_workload_results.json` (both default to stdout only) | `examples/system_task_results.json`, `examples/system_task_workload_results.json` |

## Regenerating the Section 5.10–5.12 and Appendix I extension experiments

All commands are offline and deterministic except the two live-gateway runs
marked below, and every results JSON records its own provenance (seeds, scale,
`corpus_sha256`). Determinism is a claim about the *numeric payload*: files whose
provenance block stamps `git_rev` and `utc_timestamp` (most of the Appendix-I
artifacts) differ from the committed copy in exactly those fields on a rerun at a
different revision. `cost_model`, `real_trace_external_baselines`,
`trace_scope_stats`, `bootstrap_ci` and `compound_transfer` are byte-identical
apart from `git_rev`/`dirty` where recorded, and `compound_transfer`'s `volatile`
field names them. Each file records the revision it was generated at: eleven carry `0e1671f8`, the trace-corpus compile control `c55dc1db`, the cache-key control's canonical-arm re-run (Appendix I.4.1) `b6af966d`, and the files regenerated later carry their own — `1e45f9c5` (instruction precipitation, SWE-agent variants), `8f04b8a8` (AgentGym), `945d0345` (τ-bench pilot), `d74c9e66` (compound binding) and `83084f53` (compound transfer), whose `volatile` field names `git_rev`/`dirty`. A later doc-only commit changes the recorded revision of nothing; a rerun of a script that stamps `git_rev` will.

| Experiment | Command | Raw results |
| --- | --- | --- |
| §5.12 real-trace pilot | `python examples/benchmarks/real_trace_pilot.py --corpus examples/real_traces/tau_bench_historical.jsonl --adapter tau-bench-compact --output <path>` (corpus: tau-bench historical trajectories at revision `59a200c6d575`, MIT; rebuild with `examples/real_traces/prepare_tau_bench.py`) | `examples/benchmarks/real_trace_pilot_tau_bench_results.json` |
| I.7a instruction precipitation (tool use) | `python examples/benchmarks/instruction_precipitation.py --corpus examples/real_traces/tau_bench_historical.jsonl --param-mode schema --output <path>` | `examples/benchmarks/instruction_precipitation_results.json` |
| I.7b instruction precipitation (coding) | `python examples/benchmarks/instruction_precipitation.py --corpus examples/real_traces/swe_agent_sample.jsonl --param-mode command --max-idle 100 --output <path>` | `examples/benchmarks/instruction_precipitation_swe_agent_results.json` |
| I.8 cross-family instruction flow | `python examples/benchmarks/instruction_precipitation.py --corpus examples/real_traces/agentgym_sample.jsonl --param-mode shape --max-idle 100 --output <path>` (corpus: `AgentGym/AgentTraj-L`, Apache-2.0, three environments; rebuild with `examples/real_traces/prepare_agentgym.py`) | `examples/benchmarks/instruction_precipitation_agentgym_results.json` |
| I.9 compound binding on observations | `python examples/real_traces/prepare_tau_bench_observed.py --tau-bench-root <tau-bench@59a200c6d575>` then `python examples/benchmarks/compound_binding.py --corpus examples/real_traces/tau_bench_observed.jsonl --output <path>` (same trajectories as I.6, re-read to keep each call's observation; truncated at 400 chars, which can only understate bindability) | `examples/benchmarks/compound_binding_results.json` |
| I.6 bash-only coding traces | `python examples/benchmarks/real_trace_pilot.py --corpus examples/real_traces/swe_agent_sample.jsonl --adapter tau-bench-compact --output <path>` (corpus: `nebius/SWE-agent-trajectories` at `68195a14`, CC-BY-4.0, 300 trajectories; rebuild with `examples/real_traces/prepare_swe_agent.py`) | `examples/benchmarks/real_trace_pilot_swe_agent_results.json` |
| I.1 real-trace census (§5.10) | `python examples/analyze_task_traces.py --trace-dir examples/random_task_traces --top 10 --output <path>` (traces regenerated by `examples/random_tasks_stress.py`, master seed 2026, per-task seeds 10000–10099) | `examples/benchmarks/trace_workload_results.json` |
| I.2 capability calibration | `python examples/benchmarks/capability_calibration.py` (pools seed base 2000, enrichment base 5000, cache workload base 1000; 5 seeds per condition) | `examples/benchmarks/capability_calibration_results.json` |
| I.2 DP vs heuristic selection | `python examples/benchmarks/selector_dp_bench.py` (sizes 20/50/100/200 × seeds 0–4; `Random(size*1000+seed)` per cell) | `examples/benchmarks/selector_dp_results.json` |
| I.2 EMA hot-path detector | `python examples/benchmarks/hotpath_ema_stress.py` (RNG seeds 1000–1004; threshold 100, stability 0.9, EMA window 10, γ 0.181818, share 0.3) | `examples/benchmarks/hotpath_ema_results.json` |
| I.2 strict-security posture | `python examples/benchmarks/security_posture_matrix.py --seeds 5 --tasks-per-scenario 40` (task seeds 11–15) | `examples/benchmarks/security_posture_results.json` |
| I.2 cache-key namespacing | `python examples/benchmarks/cache_namespace_experiment.py` (seeds 1000–1004; 30 cohorts × 100 items, 13,000 lookups) | `examples/benchmarks/cache_namespace_results.json` |
| I.2 parameterized replay | `python examples/benchmarks/replay_generalization_bench.py` (experiment seeds 0–4; unseen draws `Random('e7-replay-generalization-seed{seed}')`) | `examples/benchmarks/replay_generalization_results.json` |
| I.2 chain-enriched fusion | `python examples/benchmarks/fusion_chain_bench.py` (chain arm seed base 5000, control base 2000; L50/200/1000 × 4 levels × 5 seeds) | `examples/benchmarks/fusion_chain_results.json` |
| I.2 token-mix priced sweep | `python examples/benchmarks/promptcache_sweep.py` (seeds 1000–1004; 13 mix points × 3 skews × 200 draws, 39,000 draws) | `examples/benchmarks/promptcache_sweep_results.json` |
| I.3 gateway quality re-run (live) | `python examples/paper_real_llm_quality_check.py --backend real --scale tiny --max-tokens 3072` against the gateway at `https://127.0.0.1:8443` (model `claude-glm-5.3-flash`) — see reproduction notes below | `examples/benchmarks/gateway_quality_results.json` |
| I.3 multi-seed cache run (live) | `python examples/benchmarks/isa_real_llm_bench.py --backend gateway --tasks 100 --seeds 2 --zipf 0.5 --max-tokens 64` (one invocation per zipf — repeat for 1.0 / 1.5 — with `--output` per raw chunk; `Random(1000+seed)`), then `python examples/benchmarks/e10_gateway_postprocess.py …` to fold the raw runs into the deliverable JSON — see reproduction notes below | `examples/benchmarks/gateway_multiseed_results.json` |
| I.4 cache-key differentiation | `python examples/benchmarks/cache_key_differentiation.py` (W1 seed base 4000, W2 base 5000; universe 100 × 6-key params, 2000 draws × 5 seeds, Zipf s=1.0; production `build_cache_key` under test) | `examples/benchmarks/cache_key_differentiation_results.json` |
| I.4 trace-corpus compile control | `python examples/benchmarks/trace_compile_control.py` (deterministic full census of the 100 committed traces; no seeds) | `examples/benchmarks/trace_compile_control_results.json` |
| External cache baselines (offline, exact-key) | `./venv/bin/python examples/benchmarks/real_trace_external_baselines.py --corpus examples/real_traces/tau_bench_historical.jsonl --output examples/benchmarks/real_trace_external_baselines_results.json` (anchor reproduces 746/1,789; LRU sweep at capacities 0 = unbounded and 8–4096 in within-task, within-run and global scopes; static hot set trained on the first half of each run; same-turn dedup; exact-key cross-task; no seeds, no model calls) | `examples/benchmarks/real_trace_external_baselines_results.json` |
| Cost model (modeled, not measured) | `./venv/bin/python examples/benchmarks/cost_model.py --output examples/benchmarks/cost_model_results.json` (deterministic; reads only committed results JSONs, listed with their SHA-256 in `provenance.inputs`) | `examples/benchmarks/cost_model_results.json` |
| Compound transfer (cross-model, cross-domain) | `./venv/bin/python examples/benchmarks/compound_transfer.py --corpus examples/real_traces/tau_bench_observed.jsonl --output examples/benchmarks/compound_transfer_results.json` (max k=4, min support=2; the observed-observation corpus of I.9) | `examples/benchmarks/compound_transfer_results.json` |
| Sampling-unit statistics (run weighting, per-backbone global scope, hot-set test calls) | `./venv/bin/python scripts/trace_scope_stats.py --corpus examples/real_traces/tau_bench_historical.jsonl --output examples/benchmarks/trace_scope_results.json` (deterministic; no seeds, no model calls) | `examples/benchmarks/trace_scope_results.json` |
| Cache soundness (four policies) | `./venv/bin/python examples/benchmarks/unsafe_cache_baselines.py --corpus examples/real_traces/tau_bench_historical.jsonl --output examples/benchmarks/unsafe_cache_results.json` (deterministic; replays the first trial of every task) | `examples/benchmarks/unsafe_cache_results.json` |
| Damage split and task-clustered intervals | `./venv/bin/python examples/benchmarks/unsafe_damage.py` | `examples/benchmarks/unsafe_damage_results.json` |
| Cost-of-soundness ladder | `./venv/bin/python examples/benchmarks/soundness_ladder.py` | `examples/benchmarks/soundness_ladder_results.json` |
| Task-clustered intervals (325 cells) | `./venv/bin/python examples/benchmarks/safety_ci.py` | `examples/benchmarks/safety_ci_results.json` |
| Flip the cache default (typed policy) | `AGENTFLOW_CACHE_POLICY=typed ./venv/bin/python -m pytest tests/ -q` (unset reproduces the historical default exactly; the only skipped test asserts that default) | — |
| Cache call-site census (purity, footprint, tenant) | `./venv/bin/python examples/benchmarks/cache_default_census.py` (AST pass; deterministic) | `examples/benchmarks/cache_default_census.json` |
| Cost of a typed default before footprints exist | `./venv/bin/python examples/benchmarks/cache_coarse_footprint_cost.py` | `examples/benchmarks/cache_coarse_footprint_cost.json` |
| Shipped typed cache, replayed on the corpus | `./venv/bin/python examples/benchmarks/shipped_sound_cache_replay.py` (drives `agentflow/core/isa/sound_cache.py` itself; deterministic) | `examples/benchmarks/shipped_sound_cache_results.json` |
| Out-of-sample compound absorption | `./venv/bin/python examples/benchmarks/compound_holdout.py` | `examples/benchmarks/compound_holdout_results.json` |
| Bootstrap CIs over committed records | `./venv/bin/python scripts/bootstrap_ci.py --output examples/benchmarks/bootstrap_ci_results.json` (percentile bootstrap over the committed per-seed microbench results; fixed base seed, so a rerun reproduces the same intervals) | `examples/benchmarks/bootstrap_ci_results.json` |

Offline re-verification of every cited number (main text + supplementary,
aggregates recomputed from raw records):

```bash
./venv/bin/python scripts/number_regression.py
```

Run the gate with the venv interpreter: it re-collects the test suite with
`sys.executable`, so an interpreter that cannot import the project's dependencies
will report a collected-test mismatch instead of a number drift. It resolves the
repository from its own location, so it validates the checkout it lives in.

## What is modeled, not measured

The `MODELED` label that `cost_model_results.json` carries (`result_kind:
MODELED`, `not_observed: true`) is the rule for the files added for the
revision, and the paper's claims rest on it. The *avoided counts* are measured in
committed results — result-cache hits (`real_trace_pilot_tau_bench_results.json`),
template-served dispatches (`instruction_precipitation_results.json`),
compound-absorbed dispatches (`compound_binding_results.json`) — but the seconds,
tokens and dollars built on them are arithmetic: a measured per-call unit price
(2.2976 s mean, 21 input / 64 output tokens, from `isa_real_llm_results.json`)
times that count. The $3 / $15 per Mtok input/output prices are assumed
stand-ins taken from the supplementary Appendix G protocol, not a provider quote
or invoice; the gateway's own prompt-cache probe reports zero cache-creation and
cache-read tokens, so no provider-cache discount is claimed anywhere; output
length is censored at the 64-token budget, which makes the dollar figures a
floor; the template and compound rows additionally require an unmeasured
planner-bypass assumption and are zero without it; and no total is emitted,
because the three mechanisms are three readings of the same τ-bench recordings
and only the largest single mechanism is quoted. The same discipline governs the
neighbouring files: the cache baselines can defend offline hit rates and nothing
else (no timestamps, latencies, prices or result bytes in the corpus; capacity
counted in entries; no TTL; semantic and prefix caches not approximated),
compound transfer reports binder outcomes over recorded trajectories rather than
end-to-end executions (with 400-character observation truncation making
bindability a lower bound), and interval estimates are resampling statements
about the committed records, not predictions about a deployment.

## Claim-to-code map

| Paper claim | Implementing module | Test | Raw results |
| --- | --- | --- | --- |
| Instruction set + contracts (§3.1–3.2) | `agentflow/core/isa/instruction.py`, `agentflow/core/isa/formal_instruction.py`, `agentflow/core/isa/types.py` | `tests/core/isa/test_instruction.py`, `tests/core/isa/test_validation.py` | — |
| Bounded verification checker (§3.3.3) | `agentflow/core/isa/bounded_checker.py` | `tests/core/isa/test_bounded_checker.py` | — |
| Optimization passes: fusion / DCE / grouping (§3.4, §4.1.3) | `agentflow/core/isa/instruction_optimization.py`, `agentflow/core/isa/compiler.py` | `tests/core/isa/test_instruction_optimization.py`, `tests/core/isa/test_compiler_optimization.py`, `tests/core/isa/test_fusion_differential.py` (differential execution) | `isa_microbench_results.json` |
| Compound binding (§5.12, App. I.9) | `examples/benchmarks/compound_binding.py` (`learn_spec`, `replay_spec`) | `tests/system/test_compound_binding.py` | `compound_binding_results.json` |
| Paired ablation (§5.5) | `examples/benchmarks/isa_microbench.py` (`paired_ablation`) | — | `isa_microbench_results.json` |
| Hot-path detection (§4.2) | `agentflow/core/isa/analyzer.py`, `agentflow/core/isa/agent_isa.py` | `tests/core/isa/test_agent_isa.py` | `isa_microbench_results.json` |
| Result caching (§3.2) | `agentflow/core/isa/instruction.py` (result caching in the dispatch path) | `tests/core/isa/test_instruction.py` | `isa_microbench_results.json`, `isa_real_llm_results.json` |
| Runtime monitoring (§4.3) | `agentflow/core/isa/monitoring.py`, `agentflow/core/isa/validation.py` | `tests/system/` | `paper_real_llm_compiler_results_real.json` |
| Capability aggregation (§3.5) | `agentflow/core/isa/capability.py` | `tests/core/isa/test_capability_pipeline.py` (mechanics + double-weight regression), `tests/core/isa/test_coordination.py` (injected scores) | — |
| Multi-agent coordination (§5.6) | `agentflow/core/isa/coordination.py` | `tests/core/isa/test_coordination.py`, `tests/core/instructions/test_agent_coordination.py` | — |
| Capability metric extraction (§3.5, App. I.2) | `agentflow/core/isa/capability.py` (`_measure_*` implementations) | `tests/core/isa/test_capability_metrics.py` | `capability_calibration_results.json` |
| Tree-pattern DP selection (§4.1.1, App. I.2) | `agentflow/core/isa/instruction_selector.py` (`selection_strategy='dp'`) | `tests/core/isa/test_instruction_selector_dp.py` | `selector_dp_results.json` |
| EMA hot-path detection (§4.2, App. I.2) | `agentflow/core/isa/instruction_optimization.py` (EMA detector) | `tests/core/isa/test_hotpath_ema.py` | `hotpath_ema_results.json` |
| Strict/fail-closed security posture (§4.3, App. I.2) | `agentflow/core/isa/coordination.py` (`SecurityMonitor`, `AgentCoordinator`) | `tests/core/isa/test_security_failclosed.py` | `security_posture_results.json` |
| Namespaced cache keys (§3.2, App. I.2) | `agentflow/core/isa/instruction_cache.py` | `tests/core/isa/test_cache_namespacing.py` | `cache_namespace_results.json` |
| Recorded replay / auto-promotion (§4.2, App. I.2) | `agentflow/core/isa/instruction_learning.py`, `agentflow/core/isa/auto_promotion.py` | `tests/core/isa/test_learned_replay.py`, `tests/core/isa/test_replay_parameterization.py`, `tests/core/isa/test_auto_promotion.py` | `replay_generalization_results.json` |
| Chain-fusible workloads (App. I.2) | `agentflow/core/isa/compiler.py` (fusion/grouping passes over chain workloads), `agentflow/core/isa/formal.py` | `tests/core/isa/test_compiler_optimization.py`, `tests/core/isa/test_fusion_differential.py` | `fusion_chain_results.json` |
| Instruction precipitation (§5.12, App. I.7) | `agentflow/core/isa/instruction_learning.py` (templates, parameter schemas), `agentflow/core/isa/auto_promotion.py` (`deprecate`, `deprecate_stale`), driven by `examples/benchmarks/instruction_precipitation.py` | `tests/system/test_instruction_precipitation.py`, `tests/core/isa/test_auto_promotion.py` | `instruction_precipitation_results.json`, `instruction_precipitation_swe_agent_results.json` |
| Real-trace transfer (§5.12) | `agentflow/core/isa/compiler.py`, `agentflow/core/isa/instruction_cache.py` (driven by `examples/benchmarks/real_trace_pilot.py`) | `tests/system/test_real_trace_pilot.py` | `real_trace_pilot_tau_bench_results.json` |
| Trace census statistics (§5.10, App. I.1) | `examples/analyze_task_traces.py` | — (exercised by the census command) | `trace_workload_results.json` |
| Real-gateway quality check (App. I.3) | `examples/paper_real_llm_quality_check.py`, post-processing `examples/benchmarks/e10_gateway_postprocess.py` | — (live-run protocol) | `gateway_quality_results.json` |
| Multi-seed gateway cache run (App. I.3) | `examples/benchmarks/isa_real_llm_bench.py`, post-processing `examples/benchmarks/e10_gateway_postprocess.py` | — (live-run protocol) | `gateway_multiseed_results.json` |

### Components shipped since the original disclosure, with residuals

Two entries formerly listed here are now implemented and benchmarked
(Appendix I.2); residuals that still hold are kept disclosed:

- Capability metric extraction (§3.5) — the seventeen `_measure_*` functions
  in `capability.py` are now implemented as structural measurements over the
  formal instruction records (declared outputs, dependencies, error contracts,
  security flags, …), calibrated in `capability_calibration_results.json`.
  Residual: the measures are structural proxies, not behavioral evaluations —
  on the base instruction pools 9 of 17 metrics remain N/A (no variance), and
  the paper reports exactly that.
- Repertoire retirement, the delete half of instruction CRUD (§4.2, App. I.7)
  — the approval gate could apply and reject promotions but never retire them,
  so the "instructions as a maintained asset" claim had no delete path.
  `AutoPromotionEngine.deprecate` / `deprecate_stale` now withdraw an applied
  promotion (removing its fused instruction and its peephole rule via
  `remove_peephole_pattern`), idempotently and with a recorded reason;
  invariants in `tests/core/isa/test_auto_promotion.py`. Residual: retirement
  is policy-driven (idleness threshold supplied by the caller), not learned
  from downstream failure signals.
- Tree-pattern dynamic-programming instruction selection (§4.1.1) — shipped
  as `InstructionSelector(selection_strategy='dp')` in
  `instruction_selector.py`, benchmarked in `selector_dp_results.json`.
  Residual: the DP optimizes the recorded cost model over the tiling lattice;
  it does not re-plan at runtime.

### Specified-only components (not implemented)

These are design specifications in the paper, **not** shipped mechanisms:

- Symbolic-execution equivalence checker (§4.3.1) — no module; obligations
  argued per-pass in Appendix C instead.
- Cycle-accurate pipeline scheduler (§4.1.2) — the shipped schedule loop is
  sequential execution plus parallel grouping.
- Fusion-node executable composite codegen (§4.1.3 / C.2) — the shipped
  fusion emits formal fusion nodes; the recorded body executes constituents.
  (The *replay* path is differential-tested; a single fused executable
  body distinct from replay remains specified.)

### Disclosed mechanism limitations that still hold

These shipped mechanisms carry caveats the paper keeps disclosing:

- EMA hot-path detector: opt-in `detection_mode="ema"`; remains
  exact-path-keyed (no similarity merging), and the share denominator is the
  LRU-tracked set, so a tail of one-shot paths can floor it until the cap
  evicts them (scenario evidence in `hotpath_ema_results.json`).
- Memory plan (`buffer_reuse_potential`): advisory only — the runtime
  executes the recorded body; reuse is computed, not applied.
- AGGRESSIVE optimization level: structurally identical to ADVANCED except
  for the memory plan (deltas exactly 0.0 in `fusion_chain_results.json`).

### Benchmark arms added for the revision

- `paired_ablation` experiment: same seeds and sequences as the static
  compiler run (seed base 2,000), per-pass decomposition of the 34.2%
  headline; the paired interaction term is reported per seed.
- Cache experiment third arm: naive app-level exact-response cache
  (plain dict on the request payload) — parity finding, Section 5.2.
- Dynamic experiment replay verification: optimized traces re-executed,
  final-state identity recorded per seed (`replay_state_identical`),
  all seeds identical.
- Appendix-I offline extension benches (§5.10–5.11 / I.1–I.2, commands in
  the table above): real-trace census, capability calibration, DP-vs-
  heuristic selector, EMA hot-path stress, strict-security posture matrix,
  cache-key namespacing, parameterized-replay generalization, chain-enriched
  fusion ladder with a random-slots control arm (the control reproduces the
  published §5.3 compiler numbers bit-for-bit at L1000), and the priced
  token-mix sweep with an ordering-invariance check.

## Reproducing the Appendix I.3 live-gateway runs

Two live runs back the gateway-quality and multi-seed sections; both target
the gateway at `https://127.0.0.1:8443` (model `claude-glm-5.3-flash`,
temperature 0) and are the only non-deterministic commands in this file
(live model replies; the *aggregates and analysis* are recomputed from the
recorded raw replies and are fully reproducible offline).

Quality re-run (`gateway_quality_results.json`) — one probe call at the
4096-token ceiling first, then the tiny-scale run:

```bash
python examples/paper_real_llm_quality_check.py --backend real --scale tiny \
    --tasks 1 --max-tokens 4096 --json examples/benchmarks/gateway_quality_probe.json
python examples/paper_real_llm_quality_check.py --backend real --scale tiny \
    --max-tokens 3072 --json examples/benchmarks/gateway_quality_run_raw.json
python examples/benchmarks/e10_gateway_postprocess.py \
    --quality-probe examples/benchmarks/gateway_quality_probe.json \
    --quality-run examples/benchmarks/gateway_quality_run_raw.json \
    --i9-baseline examples/paper_real_llm_quality_results_real.json \
    --multiseed-run examples/benchmarks/gateway_multiseed_raw_zipf0.5.json \
                    examples/benchmarks/gateway_multiseed_raw_zipf1.0.json \
                    examples/benchmarks/gateway_multiseed_raw_zipf1.5.json \
    --paper-bench examples/benchmarks/isa_real_llm_results.json \
    --quality-out examples/benchmarks/gateway_quality_results.json \
    --multiseed-out examples/benchmarks/gateway_multiseed_results.json
```

Notes, all recorded in the results JSONs' provenance:

- Scale: the "tiny" preset (22 distinct batches, identical batch set to the
  I9 1500-token real run) with `max_tokens` raised to 3072 — chosen by the
  probe-then-scale rule (probe call 15.25 s / 719 completion tokens →
  37.6 tokens/s worst observed throughput → 81.6 s worst-case ceiling
  call, 29 affordable calls; tiny fits the 40-minute budget worst-case at
  29.9 min, the 36-batch paper preset does not at 49.0 min).
- The reported `all_pass` = False is solely the 4/22 replies-bound-at-
  ceiling gate; every agreement statistic recomputes from the raw replies.

Multi-seed cache run (`gateway_multiseed_results.json`):

```bash
python examples/benchmarks/isa_real_llm_bench.py --backend gateway \
    --tasks 100 --seeds 2 --zipf 0.5 --max-tokens 64 \
    --output examples/benchmarks/gateway_multiseed_raw_zipf0.5.json
# one invocation per zipf (repeat with --zipf 1.0 / 1.5 and matching
# --output); --backend gateway is required, the CLI default is the mock
```

- Seed convention `random.Random(1000 + seed)`; the measured hit rates
  match the analytic expectations in all 6 of 6 cells.
- Reduced scale, disclosed in the paper: 100 tasks × 2 seeds per skew
  (vs the frozen 200 × 1 paper run, whose hit rates 8.5% / 26.0% / 45.5%
  are cross-checked in `vs_frozen_paper_run`); the ~2,760-call 5-seed
  extension of this run (1,103 recorded calls over six cells × 15/6) was
  unaffordable under the account quota.
- Quota episode, on record: the first single-invocation attempt crashed
  after ~125 successful calls with a gateway 429 `AccountQuotaExceeded`
  (5-hour quota; reset 21:19:19 +0800). The bench does not retry 429s and
  writes no output on crash; the rerun was chunked per zipf with an outer
  retry wrapper, each chunk a full unmodified bench CLI invocation at the
  sanctioned scale.
- Total: 1,103 gateway calls, wall 3,243.8 s; aggregates recomputed from
  the per-seed cells in the postprocess step.

Multi-model production-gateway reruns (Section 5.7/5.7.1 citations and
supplementary I.3): same harnesses, additional model aliases. Gateway
env: `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` + gateway CA via
`NODE_EXTRA_CA_CERTS` (all resolved by the harnesses' defaults).

```bash
# multi-model cache exactness (doubao-seed-2.0-code, 200 x 1 seed x 3 skews)
python examples/benchmarks/isa_real_llm_bench.py --backend gateway     --tasks 200 --seeds 1 --zipf 0.5 1.0 1.5 --max-tokens 64     --model claude-doubao-seed-2.0-code     --output examples/benchmarks/isa_real_llm_results_doubao_seed_2_0_code.json

# identity rerun with live-model values (doubao-seed-2.0-code @1500)
python examples/paper_real_llm_compiler_test.py --backend real --scale paper     --model claude-doubao-seed-2.0-code --max-tokens 1500     --json examples/benchmarks/paper_real_llm_compiler_results_doubao_1500.json

# model-family ceiling census (minimax-m3 @512 and @1500)
python examples/paper_real_llm_compiler_test.py --backend real --scale paper     --model claude-minimax-m3 --max-tokens 512     --json examples/benchmarks/paper_real_llm_compiler_results_minimax.json
python examples/paper_real_llm_compiler_test.py --backend real --scale paper     --model claude-minimax-m3 --max-tokens 1500     --json examples/benchmarks/paper_real_llm_compiler_results_minimax_1500.json

# quality on a completing model (deepseek-v4-flash @1500)
python examples/paper_real_llm_quality_check.py --backend real --scale paper     --model claude-deepseek-v4-flash     --json examples/benchmarks/gateway_quality_deepseek.json
```

- Pool-serial discipline: run at most one job per model alias at a time;
  concurrent load on a single alias was observed to starve parallel
  callers on this gateway (hangs with empty-message read timeouts).
- Retry envelope used for these sessions (defaults remain 3/90):
  `GATEWAY_RETRY_ATTEMPTS=8 GATEWAY_CALL_TIMEOUT=150`; the clients
  rotate connections across retries
  (`httpx.Limits(max_keepalive_connections=0)`).
- Recorded, not pursued: `claude-deepseek-v4-flash` deterministically
  hangs on the compiler-test classify payloads (19+ attempts, both
  budgets, connection-rotated retries) while completing the quality
  harness's batched prompts at the same ceiling; no paper number rests
  on that alias for the identity run.
- Prompt-cache billing probe (`gateway_promptcache_probe.json`,
  supplementary I.3): re-send an identical ~800-token system+user
  prefix twice per alias with `cache_control: {type: ephemeral}` blocks
  and inspect the usage fields. The gateway reports plain
  `input_tokens` with `cache_creation_input_tokens =
  cache_read_input_tokens = 0` on both aliases tested — it does not
  surface provider prompt-cache billing, which is why the
  Appendix-G/I.3 provider-cache column stays MODELED while the
  result-cache column's calls and tokens stay gateway-measured.
- Figures: `python scripts/make_figures.py` regenerates all seven figures
  (docs/figures/) from the committed results JSONs — every plotted value is
  asserted against its artifact inside the script, and
  scripts/number_regression.py independently re-verifies the emitted
  figures_manifest.json against the same sources. Build order: make_figures
  then build_paper (the build copies docs/figures/ into the LaTeX tree and
  promotes `wide_`-prefixed assets to full-width floats).
- Quota-blocked extensions, recorded so they are not mistaken for
  evidence: attempts to upgrade the committed two-seed reduced-scale
  run to three seeds (full-scale 200-task and reduced-scale 100-task
  variants, glm 5.3 flash) and to add third-family cache-exactness runs
  (`claude-minimax-m3`, `claude-kimi-k2.7-code`) were all rejected by
  the gateway's quota layers (HTTP 429 `AccountQuotaExceeded`; the glm
  pool's window quota exhausted mid-run at full scale, then reported a
  monthly pool exhausted until 2026-11-12 on the reduced-scale retry;
  minimax and kimi pools are monthly, resetting 2026-11-05 and
  2026-11-12). The bench writes no output file on failure, so none of
  these attempts produced a results JSON, and no paper number depends
  on them. The committed multi-seed cache evidence remains the two-seed
  reduced-scale run (`gateway_multiseed_results.json`) and the
  multi-model cache-exactness pair (glm 5.3 flash + doubao
  seed-2.0-code, 200 tasks x 1 seed x 3 skews each).
