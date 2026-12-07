# Results: does the multi-agent pipeline make better experiment decisions?

**Short answer, with the caveat up front.** On 150 simulated experiments with known answers, the full pipeline (Planner → Data → Analyst ⇄ Critic → Reporter) reached the right decision in **90%** of cases. The same careless analyst working alone managed **39%**, and a careful analyst working alone managed **73%**. These runs use **deterministic offline policies in place of a language model** (D-031). So they measure what the pipeline's structure and the Critic's checks add for a fixed analyst, not the judgement of any LLM. The checks and the benchmark were also written by the same person (D-039). Read the numbers as "the checks work as built on this simulator", not as a general accuracy claim.

Everything here can be reproduced with:

```bash
python -m expagent.eval --seeds 2026 2027 2028 --out docs/results
```

The command takes about 8 minutes (measured in the build environment). It writes [`results/tables.md`](results/tables.md) (every table below), [`results/scores.csv`](results/scores.csv) (one row per system and case) and the two figures.

## Setup

- **Benchmark.** 50 generated experiments per seed, 3 seeds, so 150 cases (D-039). Each case has a ground-truth decision and the problem a careful analyst should flag:

  | Category | Cases per seed | Expected | Problem to flag |
  |---|---|---|---|
  | clean_win | 6 | ship | — |
  | clean_win_supply (real lift on completed rides, no spillover) | 2 | ship | — |
  | clean_null | 6 | dont_ship | — |
  | guardrail_breach (wait time +7–12%) | 6 | dont_ship | — |
  | srm (53–56% in treatment) | 6 | iterate | SRM |
  | novelty (lift 6–8× its long-run value on day 0) | 6 | iterate | NOVELTY |
  | spillover (rider discount, shared drivers) | 6 | iterate | INTERFERENCE |
  | early_read (3–5 days into a 14-day test) | 6 | iterate | PEEKING |
  | underpowered (true +2% lift, 2,500–4,000 riders) | 6 | iterate | UNDERPOWERED |

- **Systems.** All four use the offline policies. Three of them share the same *naive* analyst policy, which tests the primary metric and the guardrails and ships a significant improvement that doesn't breach a guardrail:
  - `baseline`: the Analyst alone, then the Reporter.
  - `no_critic`: Planner, Data agent, Analyst and Reporter, without review.
  - `full`: everything, including the Analyst ⇄ Critic loop (up to 2 revisions).
  - `baseline_thorough`, for reference: the Analyst alone with the *thorough* policy, which also runs the SRM check, the daily-lift test and the interim boundary check on its own.
- **Scoring** (D-040). The four measures:
  - Decision accuracy.
  - Effect error: absolute error of the primary metric's relative lift against the *global* effect of shipping.
  - 95% CI coverage of that effect.
  - Problem-detection recall, counting the Critic's blocking issues and the Analyst's own checks.

  Flagging a problem on a case that doesn't have one counts as a false alarm.

## Headline numbers

| system | decision accuracy | detection recall | false-alarm rate (clean cases) | mean revisions | model calls per case |
|---|---|---|---|---|---|
| baseline | 39% | 0% | 0% | 0 | 3 |
| no_critic | 39% | 0% | 0% | 0 | 8 |
| **full** | **90%** | **91%** | 10% | 0.59 | 9.2 |
| baseline_thorough | 73% | 57% | 0% | 0 | 3 |

Accuracy was stable across seeds. The full pipeline scored 94%, 88% and 88%; the naive baseline 38%, 40% and 40%; the thorough analyst 74%, 72% and 74%.

![Decision accuracy by category](results/accuracy_by_category.png)

| category | baseline | no_critic | full | baseline_thorough |
|---|---|---|---|---|
| clean_win | 94% | 94% | 94% | 94% |
| clean_win_supply | 100% | 100% | **0%** | 100% |
| clean_null | 100% | 100% | 100% | 100% |
| guardrail_breach | 100% | 100% | 100% | 100% |
| srm | 0% | 0% | 100% | 100% |
| novelty | 0% | 0% | 100% | 100% |
| spillover | 0% | 0% | 100% | 0% |
| early_read | 0% | 0% | 83% | 83% |
| underpowered | 0% | 0% | 72% | 0% |

![Problem detection recall](results/detection_by_problem.png)

## What the numbers say

1. **Structure without review adds nothing to the decision.** `no_critic` makes exactly the same decisions as `baseline`, at almost three times the model calls (8 against 3). The Planner sizes the test and flags interference risk, and the Data agent validates the data. But if nobody acts on those findings, the careless analyst's answer stands. The value is in the review loop, not in having more agents.

2. **The Critic recovers most of what a careless analyst misses.** It fixes every SRM, novelty and spillover case and most early reads and underpowered tests. It costs 0.59 revisions per case on average, with every revised case fixed in one round. A careful single analyst (`baseline_thorough`) gets SRM, novelty and early reads right too. The Critic's extra contribution is the two checks that need the Planner's design spec: interference (100% against 0%) and power (72% against 0%).

3. **The interference rule has a real cost.** It flagged all six clean wins on completed rides (`clean_win_supply`), so the full pipeline sent them all back as `iterate`. That is the whole 10% false-alarm rate. This is the trade-off D-033 accepted: spillover can't be measured from inside a rider-randomized test, so the rule works from the design and can't tell a clean supply-metric test from a contaminated one. In practice that means re-running some clean tests as switchbacks.

4. **Where the full pipeline still gets it "wrong", the label is arguable.**
   - Three of 18 early reads crossed their O'Brien–Fleming boundary (the true lifts were 3.6–3.8%). Both the full pipeline and the thorough analyst correctly allowed the early stop and shipped, but the benchmark labels every early read `iterate` (D-039).
   - Five of 18 underpowered tests came out significant by luck. They were shipped, with a winner's-curse warning: estimates of +3.5% to +5.4% against a true +2%. The decision to ship a real positive effect is defensible, but the estimate is inflated, which is exactly what the warning says.
   - One clean win (seed 2026, driver-randomized) was declined by every system. Its wait-time guardrail came out significant by chance (+4.6%, p = 0.010, true lift 0): an honest type I error on a guardrail.

5. **Biased designs show up as biased estimates.** The effect error is the same for every system, because they all run the same tests on the same data:

   | category | true lift | mean estimate | mean abs. error | 95% CI coverage |
   |---|---|---|---|---|
   | clean_win | 5.4% | 5.1% | 0.50 pp | 94% |
   | clean_null | −1.2% | −1.3% | 0.64 pp | 94% |
   | srm | 4.7% | 4.5% | 0.60 pp | 100% |
   | novelty | 2.0% | 4.9% | 2.94 pp | **0%** |
   | spillover | 6.2% | 8.1% | 1.95 pp | **61%** |
   | underpowered | 2.0% | 2.4% | 1.44 pp | 100% |

   (Every category is in [`results/tables.md`](results/tables.md).)

   - **Novelty.** The pooled estimate more than doubles the long-run lift, and no interval covers it. This is why the Critic forces an `iterate`.
   - **Spillover.** It inflates the rider-level estimate by about a third.
   - **SRM.** The simulator's misrouting is random (D-010), so the SRM estimates stay unbiased. The case for `iterate` there is that the pipeline is broken, not that this estimate is wrong.

## Limitations

- **No language model was benchmarked.** The agents run on any `LLMClient`, and the Anthropic and OpenAI adapters are tested against the APIs' documented formats. But no live model has been run on this benchmark: the build environment had no API access. Whether a real model behaves like the naive policy, the thorough one or neither is the open question these results can't answer. Cost and latency figures for real models are missing for the same reason; the token counts in `scores.csv` are character-based estimates (D-028).
- **The checks and the benchmark share an author.** Every problem category maps to a Critic check, and the markets were sized so the problems are detectable. In particular, novelty tests use 50,000 riders. At the example scenarios' 20,000 riders the daily-lift test does *not* detect the novelty example (D-029).
- **It's a simulator.** It is parametric (D-001), with spillover injected rather than emerging from a supply model (D-011), random rather than selective SRM (D-010), and no churn between the pre-period and the test (D-020).
- **Labels are fixed by category**, as discussed in point 4.
- **The memo's prose isn't scored** (D-040).

## What would change these conclusions

- Running real models through the adapters. Does the full pipeline still lift a real model as much, or does a strong model already behave like the thorough policy?
- Scenarios the checks weren't designed for: selective SRM, gradual ramp-ups, heterogeneous effects across cities, metrics the catalog can't express.
- A spillover check based on data rather than design, e.g. from switchback or two-level (cluster-then-unit) designs. This would cut the false alarms in point 3.
