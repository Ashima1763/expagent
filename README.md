<div align="center">

# 🧪 ExpAgent

### An agentic AI analyst for A/B testing in two-sided marketplaces

*Plan → Query → Analyze → Critique → Decide. Built so experiments aren't bottlenecked on one data scientist.*

![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Python](https://img.shields.io/badge/python-3.11+-blue)
![Tests](https://img.shields.io/badge/tests-1%2C079-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)
[![CI](https://github.com/Ashima1763/expagent/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashima1763/expagent/actions/workflows/ci.yml)

</div>

---

ExpAgent takes an experimentation question ("Should we ship the new surge banner?") and returns a ship / don't ship / iterate memo. Five typed agents produce it, and every number in the memo comes from tested statistics code. It was built one day at a time; the [build plan](docs/BUILD_PLAN.md), [devlog](docs/DEVLOG.md) and [43 recorded design decisions](docs/DECISIONS.md) show how.

## Why this exists

In ride-hailing and other two-sided marketplaces, almost every product decision (pricing, incentives, referral rewards, matching logic) goes through an A/B test. The hard part is rarely the t-test. It's everything around it:

- choosing the right **primary and guardrail metrics**, and sizing the test with a **power analysis**
- catching **sample ratio mismatch (SRM)**, novelty effects and broken randomization early
- handling **interference** between riders and drivers, which breaks the independence assumption behind standard tests
- not **peeking** at an unfinished test without a sequential correction
- writing a **decision memo** that a PM can act on

ExpAgent runs this workflow from start to finish, with a **Critic** that pushes back on bad statistics the way a senior data scientist would.

## Results

On a benchmark of 150 simulated experiments with known answers (9 categories × 3 seeds), the full pipeline reached the right decision in **90%** of cases. The same careless analyst working alone managed **39%**, and a careful analyst working alone **73%**.

| System | Decision accuracy | Problems detected | False alarms on clean tests |
|---|---|---|---|
| Analyst alone (naive) | 39% | 0% | 0% |
| Planner + Data + Analyst + Reporter, no Critic | 39% | 0% | 0% |
| **Full pipeline with the Critic** | **90%** | **91%** | **10%** |
| Analyst alone (thorough) | 73% | 57% | 0% |

What the results show:

- **Adding agents without review changes nothing.** The Planner's and Data agent's findings are only acted on when a Critic is in the loop.
- **The Critic catches what the analyst missed.** It fixed every SRM, novelty and spillover case. It adds power and interference checks that even a careful single analyst lacks.
- **The interference check has a cost.** It is a design rule, so it also flags clean tests on completed rides.

> **Read with care:** these runs use deterministic offline policies in place of a language model. They measure what the pipeline's structure and checks add, not an LLM's judgement, and the checks and benchmark were written by the same person. The full write-up, the per-category tables and the limitations are in **[docs/RESULTS.md](docs/RESULTS.md)**.

## Architecture

```mermaid
flowchart LR
    U[PM / DS question] --> P[🧭 Planner]
    P -->|DesignSpec| D[🗄️ Data agent]
    D -->|Dataset| A[📊 Analyst]
    A -->|Analysis| C[🧐 Critic]
    C -->|revise + feedback| A
    C -->|approved / retry cap| R[📝 Reporter]
    R --> M[Decision memo]

    subgraph Tools
      T1[(SQLite warehouse<br/>read-only SQL tool)]
      T2[Stats toolkit<br/>delta method · power · SRM · CUPED<br/>sequential · multiplicity · daily lift]
      T3[Metric catalog]
    end
    D -.-> T1
    A -.-> T2
    P -.-> T3
```

| Agent | What it does | Output |
|---|---|---|
| **Planner** | Finds the experiment, reads its registered design, sizes the test for the MDE from pre-period data, flags interference risk | `DesignSpec` |
| **Data** | Profiles the data, runs validation checks, test-runs the analysis SQL; can't mark failed data ready | `Dataset` |
| **Analyst** | Chooses and runs tools (metric tests, SRM, daily lift, interim boundaries, SQL) and recommends ship / don't ship / iterate | `Analysis` |
| **Critic** | Re-runs the key checks itself (SRM, peeking, novelty, interference, power, guardrails, unsupported ship, Holm multiplicity), sends the analysis back with feedback, optional LLM judge | `Critique` |
| **Reporter** | Writes the memo; the decision and numbers are fixed before the model writes | `DecisionMemo` |

Design choices worth knowing about:

- **Typed agent I/O.** Every hand-off is a validated pydantic object recorded in a trace.
- **The model never does arithmetic.** Agents choose tools, and the numbers come from tool results.
- **Explicit state machine.** The orchestration is a transition table (an optional LangGraph adapter drives the same machine).
- **Swappable models.** A provider-agnostic `LLMClient` has Anthropic and OpenAI adapters, plus a `ScriptedLLM` for tests.
- **The warehouse holds no answers.** It contains only observable data, so agents can't read the ground truth.

Details: [design doc](docs/DESIGN.md) and [decision log](docs/DECISIONS.md).

## What's inside

- **Marketplace simulator.** Riders, drivers and sessions with known treatment effects. It injects **SRM**, **novelty decay**, **rider–driver spillover** and **weekly seasonality**, each tested as detectable.
- **Statistics toolkit**, every method checked against scipy, textbook tables or simulation:
  - Welch's t-test, the two-proportion z-test and delta-method ratio metrics
  - power, sample size and MDE
  - the SRM chi-square test and A/A simulation
  - **CUPED**
  - **group-sequential** O'Brien–Fleming and Pocock boundaries
  - Bonferroni, Holm and Benjamini–Hochberg corrections
  - an early-vs-late **novelty** test
- **Warehouse.** A SQLite store with a YAML metric catalog, a guarded read-only SQL tool (SELECT-only, row limits, timeouts, SQLite authorizer), power planning and data-quality checks.
- **Evaluation.** A generated 50-case benchmark with scoring for decision accuracy, effect error, CI coverage and problem-detection recall, plus a multi-seed runner.

## Quick start

```bash
git clone https://github.com/Ashima1763/expagent.git && cd expagent
pip install -e ".[dev]"
pytest                                   # 1,079 tests
```

Run the agents on an example experiment. They use offline policies, so no API key is needed:

```bash
expagent run --scenario scenarios/examples/surge_banner_srm.yaml
# ... prints the decision memo, ending with:
# Decision: iterate  (pipeline full: plan -> data -> analyze -> critique -> analyze -> critique -> report -> done)

expagent run --scenario scenarios/examples/surge_banner_srm.yaml --pipeline baseline
# Decision: ship  (the analyst alone misses the broken assignment)

expagent run --scenario scenarios/examples/referral_reward_clean.yaml --observed-days 3
# an interim read: the Critic blocks the early decision until the test finishes
```

Reproduce the benchmark (about 8 minutes):

```bash
expagent bench --seeds 2026 2027 2028 --out docs/results
```

Use a real model. The adapters are tested against the APIs' documented formats, but this setup hasn't been benchmarked:

```bash
pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...
expagent run --scenario scenarios/examples/rider_discount_spillover.yaml --llm anthropic --model <model-name>
```

Interactive demo and LangGraph:

```bash
pip install -e ".[app]" && streamlit run app/streamlit_app.py
pip install -e ".[langgraph]"   # expagent.agents.langgraph_adapter.run_with_langgraph(...)
```

From Python:

```python
from expagent.demo import custom_scenario
from expagent.pipeline import run_scenario

scenario = custom_scenario(lift=0.05, srm_share=0.55)   # a 5% lift with broken assignment
result = run_scenario(scenario, pipeline="full")
print(result.decision)            # iterate
print(result.memo.to_markdown())  # the memo; result.trace has every step
```

## Repo structure

```
expagent/
├── docs/              # design doc, build plan, devlog, decision log, results
├── scenarios/         # example experiments with ground-truth decisions (YAML)
├── src/expagent/
│   ├── simulator/     # synthetic marketplace, ground-truth effects, injected problems
│   ├── stats/         # stats toolkit: tests, power, SRM, CUPED, sequential, multiplicity, trends
│   ├── warehouse/     # SQLite warehouse, metric catalog, guarded SQL tool, planning, checks
│   ├── agents/        # agent core, the five agents, offline policies, orchestrator, adapters
│   ├── eval/          # generated benchmark, scoring, multi-seed runner
│   ├── pipeline.py    # simulate + run helpers shared by the CLI and the demo
│   └── cli.py         # the `expagent` command
├── app/               # Streamlit demo (optional extra)
└── tests/             # pytest suite
```

## Limitations

- **No language model has been benchmarked yet.** The build environment had no API access. The open question is whether a real model behaves like the naive policy, the thorough one, or neither.
- **Interference is detected by design review, not measured.** It can't be estimated from inside a rider-randomized test (D-033), which causes the false alarms above.
- **Novelty detection needs large tests.** At the example scenarios' size (20,000 riders) the novelty example isn't flagged (D-029).
- **Untested optional extras.** The Streamlit app and the LangGraph adapter couldn't be run in the build environment; their tests run where those extras are installed.

## Roadmap

- [x] Problem framing and architecture design
- [x] **M1:** Marketplace simulator with ground-truth effects and injected problems
- [x] **M2:** Statistics toolkit checked against scipy, textbook tables and simulation
- [x] **M3:** Agent core and the single-agent Analyst baseline
- [x] **M4:** Multi-agent graph: Planner, Data, Analyst ⇄ Critic, Reporter, as a typed state machine
- [x] **M5:** Benchmark, scoring, results and ablations ([RESULTS](docs/RESULTS.md))
- [x] **M6:** CLI, Streamlit demo, LangGraph adapter and the v0.1.0 release
- [ ] Next: benchmark real models through the adapters; a data-based spillover check for switchback designs; CUPED for ratio metrics; a Bayesian A/B module

---

<sub>Built by [Ashima Pandey](https://github.com/Ashima1763) · Data Scientist working on marketplace experimentation</sub>
