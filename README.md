<div align="center">

# 🧪 ExpAgent

### An agentic AI analyst for A/B testing in two-sided marketplaces

*Plan → Query → Analyze → Critique → Decide. Built so experiments aren't bottlenecked on one data scientist.*

![Status](https://img.shields.io/badge/status-in%20development-yellow)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-purple)
![License](https://img.shields.io/badge/license-MIT-green)
[![CI](https://github.com/Ashima1763/expagent/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashima1763/expagent/actions/workflows/ci.yml)

</div>

---

> 🚧 **Work in progress.** Built in public, one small increment a day. See the [build plan](docs/BUILD_PLAN.md), the [devlog](docs/DEVLOG.md) and the [decision log](docs/DECISIONS.md).

## Why this exists

In ride-hailing and other two-sided marketplaces, almost every product decision (pricing, incentives, referral rewards, matching logic) goes through an A/B test. The hard part is rarely the t-test. It's everything around it:

- choosing the right **primary and guardrail metrics**, and sizing the test with a **power analysis**
- catching **sample ratio mismatch (SRM)**, novelty effects and broken randomization early
- handling **interference** between riders and drivers, which breaks the independence assumption behind standard tests
- applying **variance reduction (CUPED)** and **sequential testing**, so tests end sooner without peeking bias
- writing a **decision memo** that a PM can act on

ExpAgent is a multi-agent system that handles this workflow from start to finish. A **critic agent** is built in to push back on bad statistics the way a senior data scientist would.

## Architecture (planned)

```mermaid
flowchart LR
    U[PM / DS question] --> P[🧭 Planner Agent]
    P -->|design spec| D[🗄️ Data Agent]
    D -->|validated dataset| A[📊 Analyst Agent]
    A -->|results + diagnostics| C[🧐 Critic Agent]
    C -->|reject / revise| A
    C -->|approve| R[📝 Reporter Agent]
    R --> M[Decision memo]

    subgraph Tools
      T1[(SQLite warehouse)]
      T2[Stats toolkit<br/>power · CUPED · SRM · sequential]
      T3[Metric catalog]
    end
    D -.-> T1
    A -.-> T2
    P -.-> T3
```

| Agent | Responsibility | Key tools |
|---|---|---|
| **Planner** | Turns a hypothesis into a test design: metrics, unit of randomization, MDE, sample size, duration | Metric catalog, power calculator |
| **Data** | Writes and validates SQL. Runs read-only queries with schema-aware guardrails | SQLite, SQL guardrails, row-count checks |
| **Analyst** | Runs SRM checks, CUPED, sequential tests, segment-level (heterogeneous) effects | `statsmodels`, `scipy`, custom stats module |
| **Critic** | Flags p-hacking, underpowered reads, multiple-comparison issues, interference and novelty effects | Rule checks + LLM-as-judge |
| **Reporter** | Writes a ship / don't-ship / iterate memo with confidence intervals and caveats | Templates, charts |

## How it will be evaluated

An agent that sounds confident but gets the statistics wrong is worse than no agent at all, so evaluation is a first-class part of the project.

1. **Synthetic marketplace simulator.** Generates rider and driver sessions with **known ground-truth treatment effects**, including injected problems: SRM, novelty decay, rider–driver spillover, and seasonality.
2. **Benchmark suite.** About 50 experiment scenarios, each labelled with the correct decision.
3. **Metrics tracked**
   - Decision accuracy (ship / don't ship / iterate) against ground truth
   - Effect-estimate error and confidence-interval coverage
   - Problem-detection recall (did it catch the SRM? the interference?)
   - SQL correctness, cost per run, latency
4. **Ablations.** With vs. without the critic agent, and single-agent vs. multi-agent.

## Planned tech stack

`Python` · `Pydantic` (typed agent I/O) · `numpy` / `scipy` (in-house stats toolkit) · `SQLite` · provider-agnostic LLM client (Anthropic / OpenAI) · `LangGraph` adapter (optional) · `pytest` + GitHub Actions · `Streamlit` (demo UI)

## 🗺 Roadmap

- [x] Problem framing and architecture design
- [x] **M1:** Marketplace simulator with ground-truth effects and injected problems (SRM, novelty, spillover, seasonality), each tested as detectable
- [x] **M2:** Stats toolkit (Welch t-test, two-proportion z-test, delta-method ratio metrics, power / sample size / MDE, SRM check, A/A simulation, CUPED, group-sequential O'Brien–Fleming and Pocock boundaries, Bonferroni / Holm / Benjamini–Hochberg), checked against scipy, textbook tables and simulation
- [x] **M3:** Single-agent baseline: agent core (typed messages, provider-agnostic `LLMClient` with Anthropic / OpenAI adapters, `ScriptedLLM`, typed tool registry, tool loop with a trace) and the Analyst agent with SRM, metric, daily-lift (novelty) and interim-boundary tools
- [x] **M4:** Full multi-agent graph: Planner (design spec and power plan), Data agent (validation checks), Analyst ⇄ Critic review loop (SRM, peeking, interference, novelty, power, guardrail and multiplicity checks, optional LLM judge) and Reporter (decision memo), run by a typed state machine
- [x] **M5:** Evaluation harness, benchmark results and ablations: 50-case benchmark × 3 seeds; the full pipeline decides correctly in 90% of cases against 39% for the analyst alone (offline policies, see [RESULTS](docs/RESULTS.md))
- [ ] **M6:** Streamlit demo and write-up. *In progress:* `expagent` CLI, Streamlit demo and LangGraph adapter are done; the final write-up and the v0.1.0 release are next

## Quick start (dev)

```bash
git clone https://github.com/Ashima1763/expagent.git && cd expagent
pip install -e ".[dev]"
pytest
```

## Repo structure

```
expagent/
├── docs/              # design doc, build plan, devlog, decision log
├── scenarios/         # YAML experiment scenarios with ground-truth decisions
├── src/expagent/
│   ├── simulator/     # synthetic marketplace, ground-truth effects, injected problems
│   ├── stats/         # stats toolkit: tests, power, SRM, CUPED, sequential, multiplicity
│   ├── warehouse/     # SQLite warehouse, YAML metric catalog, guarded read-only SQL tool
│   ├── agents/        # agent core (messages, LLM clients, tools, loop), the five agents,
│   │                  #   offline policies and the state-machine orchestrator
│   └── eval/          # generated benchmark, scoring and runner
├── tests/             # pytest suite
└── app/               # Streamlit demo (optional extra)
```

See [`docs/DESIGN.md`](docs/DESIGN.md) for the detailed design and open questions.

---

<sub>Built by [Ashima Pandey](https://github.com/Ashima1763) · Data Scientist working on marketplace experimentation</sub>
