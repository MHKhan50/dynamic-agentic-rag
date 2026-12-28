# Dynamic Agentic RAG Reliability Benchmark (DAR-RB)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24167525.svg)](https://doi.org/10.5281/zenodo.24167525)
[![tests](https://github.com/MHKhan50/dynamic-agentic-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/dynamic-agentic-rag/actions/workflows/tests.yml)

An agent that retrieves, reasons and passes its result to the next step can carry one stale or contradicted fact all the way to the end. This simulator asks a narrow question: if you can only afford to re-retrieve sometimes, when should you do it?

The workflow is synthetic. Each episode is an 8-step workflow where retrieved evidence can be stale or contradicted, and an error at one step can carry into the next. No LLM, vector store or web search is called. Since v0.3.0, the key assumption, how good a freshness check can be, is measured on real questions and fed back into the simulator.

## What real data changes (v0.3.0)

The v0.2 result rests on an assumed freshness check that catches 80% of stale evidence with 5% false alarms. I measured what simple detectors achieve on **SituatedQA** (Zhang and Choi, EMNLP 2021). In this dataset, annotators labelled real search questions as time-dependent, meaning the answer changes over time and retrieved evidence can go stale. The official splits have 4,438 / 2,606 / 1,928 questions, and 27.6% of test questions are time-dependent. I then ran the simulator at each measured operating point.

| Freshness check | Recall | False alarms | Gated policy: episodes with no wrong step | Retrievals per episode |
|---|---|---|---|---|
| assumed in v0.2 | 0.80 | 0.05 | 57.4% | 2.34 |
| keyword rule ("current", "latest", "this year", ...) | 0.40 | 0.08 | **38.9%** | 2.21 |
| trained TF-IDF + logistic regression, 5% false alarms | 0.66 | 0.04 | 49.7% | 2.20 |
| trained, 10% false alarms | 0.81 | 0.10 | 58.4% | 2.61 |
| trained, 20% false alarms | 0.88 | 0.19 | **63.9%** | 3.19 |
| *confidence refresh (no freshness check)* | – | – | *49.7%* | *3.63* |

![Gated policy with real freshness detectors](figures/freshness_real_detectors.png)

- **A keyword rule is worse than not having a gate.** It finds only 40% of time-dependent questions, and the gated policy then falls to 38.9% clean episodes, below simple confidence refresh (49.7%).
- **A small trained detector reaches the assumed quality, if you accept 10% false alarms.** AUROC is 0.93. At 10% false alarms its recall is 0.81, and the gated policy matches the v0.2 result (58.4%).
- **More false alarms are worth it here.** At 20% false alarms the gate reaches 63.9% clean episodes. It still uses fewer retrievals than confidence refresh (3.19 against 3.63).
- The SituatedQA label says whether a question *can* go stale, not whether a given retrieved passage *is* stale. It measures the first half of a freshness check (recognising time-sensitive questions). A real check also compares timestamps.

## Use it: a freshness gate for your agent

```bash
python -m dynamic_rag.gate train --out gate.joblib --false-alarm 0.20
python -m dynamic_rag.gate check --model gate.joblib "Who is the prime minister of the UK?" "What is the capital of Peru?"
```

```python
from dynamic_rag.gate import Gate
gate = Gate.load("gate.joblib")
if gate.needs_refresh(question):
    docs = retrieve(question)   # fresh retrieval before answering
```

The detector the study recommends: trained TF-IDF + logistic regression on SituatedQA, with the threshold set on
the dev split for the false-alarm rate you choose (default 20%, the setting with the most clean episodes above; the
keyword rule is not offered because it made the gated policy worse than no gate). A "refresh" means retrieve
again before answering, not that the stored answer is wrong. Limits: trained on SituatedQA's English questions;
domain-specific time words (for example "this quarter's figures") may need your own labelled examples.

## Simulator results (v0.2.0)

5 seeds × 2,000 episodes; all four policies face the same evidence at every step.

| Policy | Episodes with no wrong step | Wrong steps per 100 | Retrievals per episode | Unneeded retrievals |
|---|---|---|---|---|
| static_retrieval | 17.2% | 34.3 | 0.00 | 0.00 |
| confidence_refresh | 49.7% | 11.3 | 3.63 | 2.06 |
| evidence_gated_recovery | 57.4% | 8.0 | 2.34 | 0.55 |
| refresh_every_step | 82.8% | 2.5 | 8.00 | 5.94 |

![Error-free episodes and retrievals by policy](figures/policies.png)

- Checking the evidence beat checking the confidence score: 7.6 points more clean episodes (paired 95% interval 6.6 to 8.7) with 1.29 fewer retrievals per episode.
- Re-retrieving every step was still the most accurate by a wide margin, at 3.4 times the retrievals of the gated policy. If retrieval is cheap, just refresh.
- The gated policy's lead depends on how good its checks are. With freshness recall at 0.8 it wins; at 0.7 it ties confidence refresh (48.9% against 49.7%); at 0.6 it loses (41.7%).

That last point is the real result: a gate is only worth having if its detectors are good, and in this simulator "good" means catching at least about 70 to 80% of stale evidence.

## How it works

- Each episode draws a stale rate (5 to 30%), a contradiction rate (2 to 20%) and a chance that an error carries into the next step (25 to 65%).
- Policies never see whether evidence is really stale. They see:
  - a confidence score that overlaps between good and bad evidence,
  - a freshness check (catches 80% of stale evidence, 5% false alarms),
  - a cross-source check (catches 70% of contradictions, 5% false alarms),
  - a consistency check (catches 60% of carried errors).
- A refresh fixes bad evidence 90% of the time and a carried error 85% of the time.

All of these numbers sit at the top of `dynamic_rag/simulator.py`.

## Run it

Python 3.10 or newer. The simulator uses only the standard library; the freshness study needs scikit-learn (and matplotlib for its figure).

```bash
python3 -m unittest discover -s tests -v
python3 -m dynamic_rag.cli run --episodes 2000 --seeds 17 29 43 71 101 --out results
python3 scripts/analysis.py
pip install -r requirements.txt && python3 -m dynamic_rag.freshness_study     # downloads SituatedQA from GitHub
```

Results go to `results/episode_metrics.csv`, `results/step_traces.csv` and `results/summary.json`. The step traces file is large and not committed; the other two are this exact run.

## Limits

- The detector accuracies, fix rates and propagation rule are my assumptions.
- One workflow length (8 steps). Retrieval cost is a count, not time or tokens.
- The freshness check is now grounded in real questions, but the other checks (cross-source, consistency), the fix rates and the propagation rule are still assumptions. Nothing has been checked against full real agent traces.

## Changelog

- **0.3.0:** the freshness check is measured on SituatedQA (a keyword rule and a trained detector at three false-alarm rates), and the simulator is rerun at the measured operating points. The freshness check is now a parameter of `run_episode`.
- **0.2.0:** policies see only noisy signals; paired episodes; detector-quality sensitivity.

Background and references are in `docs/`. SituatedQA: Zhang, M. J. Q. and Choi, E. (2021). SituatedQA: incorporating extra-linguistic contexts into QA. EMNLP. The data is downloaded at run time from the authors' repository and not redistributed here.

## Citation

See `CITATION.cff`. MIT licence.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
