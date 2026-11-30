# Devlog

Newest entries first.

---

## Day 2: Simulator v1 (2026-11-30)

**Built**
- `simulate(scenario)` in `expagent.simulator.engine`: riders and drivers with mean-1 heterogeneity (rider activity, rider request propensity, driver speed), Poisson sessions per rider per day, a shared city-day demand shock, and a random local driver matched to each session.
- Assignment by `rider` or `driver` (independent Bernoulli draws, so the split is Binomial as in hash-based assignment) or by `city_day` (complete randomization of clusters, so both arms always have clusters).
- Outcomes `ride_requested`, `ride_completed`, `fare` (lognormal) and `wait_time` (gamma), with multiplicative treatment lifts. Every multiplier is mean 1 and independent of assignment, so the population lift equals the configured ground truth exactly.
- A tidy `sessions` DataFrame (one row per session) plus `riders`, `drivers` and `assignments`, wrapped in a frozen `SimulationResult`.
- `variant_summary` and `realised_lifts` for descriptive per-arm checks (inference comes with the stats toolkit on Day 4).
- Feasibility checks that reject lifts which would push a probability above 1, and a warning when a scenario enables pathologies that v1 doesn't inject yet.

**Tests** (30 new, 48 total): schema and invariants (completed implies requested, fare and wait only on completed rides, drivers come from the rider's city), determinism per seed, assignment independent of the outcome model, Binomial split for rider assignment, cluster consistency for city-day, baseline rates matching the config, and the main check: over 50 seeds, the mean realised lift of every metric is within 4 standard errors of the ground truth for all three units, and within sampling error of zero in an A/A test.

**Decisions:** D-007 (funnel semantics for `ride_completed`), D-008 (assignment mechanics and session-level driver matching), D-009 (independent random streams).

**Next (Day 3):** inject the pathologies: SRM, novelty decay, rider–driver spillover and weekly seasonality, each with a test that it is detectable. This also removes the v1 "not injected yet" warning.

---

## Day 1: Project scaffolding (2026-11-30)

**Built**
- Package layout (`src/expagent`), `pyproject.toml` with minimal core dependencies and optional extras (`llm`, `langgraph`, `app`, `dev`).
- Typed, immutable pydantic configs for the simulator: `MarketplaceConfig`, `TreatmentEffect`, and one config per pathology (SRM, novelty, spillover, seasonality), all wrapped in `ExperimentScenario` with a ground-truth `expected_decision`.
- A YAML scenario loader and two example scenarios: a clean referral test (→ ship) and a surge banner test with SRM (→ iterate).
- Tests for validation rules, e.g. the primary metric can't also be a guardrail, SRM must actually change the treatment share, and configs are immutable.
- GitHub Actions CI running ruff and pytest on Python 3.11–3.13.

**Decisions**: see `DECISIONS.md` D-001 to D-006. In short: parametric simulator, statistics implemented in-house, SQLite, a framework-agnostic orchestrator, a provider-agnostic LLM interface, and frequentist methods first.

**Next (Day 2):** simulator v1, which generates sessions and outcomes with the configured ground-truth lift.
