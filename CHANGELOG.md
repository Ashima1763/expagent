# Changelog

## 0.1.0 (2026-12-07)

First release. Built over 17 days; the [devlog](docs/DEVLOG.md) has the day-by-day history and the [decision log](docs/DECISIONS.md) the reasoning (D-001 to D-043).

- **Simulator:** a synthetic two-sided marketplace with known treatment effects, rider, driver and city-day randomization, a pre-period, and injected SRM, novelty, rider–driver spillover and weekly seasonality.
- **Statistics:** Welch's t-test, the two-proportion z-test, delta-method ratio metrics, power, sample size and MDE, the SRM chi-square test, A/A simulation, CUPED, group-sequential O'Brien–Fleming and Pocock designs, Bonferroni, Holm and Benjamini–Hochberg corrections, and an early-vs-late novelty test.
- **Warehouse:** SQLite storage of observable data only, a YAML metric catalog, a guarded read-only SQL tool, interim snapshots, power planning from the pre-period, and data-quality checks.
- **Agents:** typed messages, a provider-agnostic `LLMClient` (Anthropic and OpenAI adapters, `ScriptedLLM`), a typed tool registry, the Planner, Data, Analyst, Critic and Reporter agents, deterministic offline policies, and a state-machine orchestrator with an optional LangGraph adapter.
- **Evaluation:** a generated 50-case benchmark, scoring (decision accuracy, effect error, CI coverage, problem detection), a multi-seed runner and [results](docs/RESULTS.md).
- **Interfaces:** the `expagent` CLI (`run`, `bench`) and a Streamlit demo.

Known limitations: no real language model has been benchmarked, and the Streamlit app and LangGraph adapter weren't run in the build environment (see the README).
