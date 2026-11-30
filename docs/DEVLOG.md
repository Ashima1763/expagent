# Devlog

Newest entries first.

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
