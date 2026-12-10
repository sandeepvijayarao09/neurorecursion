# 14-session evals and memory-layer improvements (FALCON H1)

Each of the 14 held-out FALCON H1 recording sessions (Jan 26 – Feb 9, two per day) is treated as one "day". Every variant processes all 14 in order and carries its memory forward. The data is real, not simulated.

**Protocol:**
- Sessions 1–7 are **dev**: the only data used to decide which change to keep.
- Sessions 8–14 are **test**: reported, never used for decisions.
- Labels only score the last 70% of each session.
- The decoder is frozen, trained on the held-in days (Jan 1–20).
- Iteration rounds use the rule planner, so they're deterministic. The final run uses Nemotron 3 Super on Crusoe.

> **Fixed (2026-12-10): embedding-cache bug.** `FrozenMaster.latent()` (`agents.py`) cached embeddings by `id()` of the input array, so a new array of the same length could get a stale embedding. It mainly affected the split-half check, whose two halves are often the same length. The numbers below are from the re-run after the fix (`out_14sessions_fixed/`). The pre-fix results are kept in `out_14sessions/` for reference. The fix changed the dev-selected variant: the previous pick, `v3_split_warmsplit`, only looked best because of the bug (dev −0.005 before the fix, −0.050 after). v1 and the baselines are unchanged.

## Mean velocity R²
| System | Dev (1–7) | **Test (8–14)** | All 14 | Worst session | Beats frozen |
|---|---|---|---|---|---|
| Frozen decoder | −0.216 | −0.100 | −0.158 | −0.496 | — |
| Stateless agents | −0.018 | −0.028 | −0.023 | −0.293 | — |
| Few-shot recalibration (needs labels) | +0.014 | **+0.087** | +0.050 | −0.147 | — |
| v1 memory (previous) | −0.049 | −0.011 | −0.030 | −0.444 | 11/14 |
| **v3 memory, final (rules)**: split-half + delayed credit + checked warm start | **−0.001** | −0.019 | **−0.010** | **−0.291** | 10/14 |
| Pre-fix only: previous pick (`v3_split_warmsplit`) + Nemotron planner (3 runs) | −0.005 | −0.020 (−0.017 … −0.021) | −0.012 | −0.292 | 9–10/14 |

The Nemotron runs were not repeated after the fix. They used the previous pick with the bug, so compare them with that variant's pre-fix rule-planner score (test −0.015), not with the fixed v3.

## What was tried, and what was kept (dev only)
| Round | Change | Dev R² | Decision |
|---|---|---|---|
| 1 | v1 baseline | −0.049 | — |
| 1 | **Split-half check:** accept only if both halves of the verify slice improve | −0.033 | **keep** |
| 1 | Delayed credit: next session re-checks yesterday's changes | −0.049 | drop, no dev gain on its own |
| 1 | Memory-learned gain bounds | −0.084 | drop, blocks good fixes |
| 2 | Split-half + no warm start | −0.016, −0.013, −0.013 (3 seeds) | runner-up |
| 2 | Split-half + warm start that must also pass the split-half check | −0.050 | drop |
| 2 | **Split-half + delayed credit + checked warm start** | −0.001 on all 3 seeds | **keep (v3)** |

Before the fix, round 2 picked split-half + checked warm start (dev −0.005 on all 3 seeds) and dropped the delayed-credit combination (dev −0.029). Both of those scores were produced by the bug.

The change in round 2 came from a specific failure. In session 4, v1 warm-started from memory and then stacked another gain change on top, which drove R² to −0.444. v3 trusts a remembered state only if it wins on both halves of today's data, and the next session re-checks yesterday's changes.

## Honest read
- **Clear gains on dev:** v3 lifts dev R² from −0.049 to −0.001, and cuts the worst session from −0.444 to −0.291.
- **Gains don't carry fully to unseen sessions:**
  - v3 test (−0.019) is better than stateless agents (−0.028) and far better than frozen (−0.100)
  - but it's behind v1 on test (−0.011)
  - every fixed v3 variant scores −0.019 on test, so the dev-selected changes mostly made the system safer, not more accurate, on new data
- **Nemotron doesn't help on top of v3 yet** (pre-fix runs): 42 calls, all valid. Test R² was −0.020 against −0.015 with the rule planner on the same pre-fix variant, within noise.
- **Recalibration still leads on test** (+0.087). The agents close about 43% of the frozen-to-recalibration gap with zero labels: (−0.019 − (−0.100)) / (0.087 − (−0.100)) = 0.081 / 0.187. (Before the fix this was 45%; an earlier version of this page said 77%, which was an arithmetic error.)
- **Still open:** delayed credit adds nothing on test (−0.019 with or without it) with sessions this short (about 15 s of adaptation data each). It may need longer sessions, or a stronger delayed signal.

## Files (all new; earlier evals untouched)
- **Code:** `brain_v2.py` (the safeguards) and `eval_14_sessions.py` (14-session harness)
- **Results after the fix:** `out_14sessions_fixed/`
  - `eval_14_fixed.json`: every variant, seed 0
  - `eval_14_fixed_seed1.json`, `eval_14_fixed_seed2.json`: seed tie-break for the round-2 finalists and v1
- **Pre-fix results, kept for reference:** `out_14sessions/`
  - `eval_14_sessions.json`: round 1
  - `eval_14_round2*.json`: round 2 and seed tie-break
  - `eval_14_final_nemotron_seed*.json`: final Nemotron runs (previous pick)
  - `crusoe_calls_seed*.jsonl`: Crusoe call logs
- **Superseded:** `out_memory_nemotron/memory_eval.json` holds the earlier single 7-day Nemotron run (+0.013 R²). It did not reproduce over 3 more runs; see `PLANNER_COMPARISON.md`.

```bash
NO_LLM=1 OUT_NAME=eval_14_fixed.json .venv/bin/python agentic/eval_14_sessions.py data/falcon_h1 agentic/out_14sessions_fixed
SEED=1 NO_LLM=1 OUT_NAME=eval_14_fixed_seed1.json .venv/bin/python agentic/eval_14_sessions.py data/falcon_h1 agentic/out_14sessions_fixed v3_split_delay_warmsplit,v3_split_nowarm,v1_memory
```
