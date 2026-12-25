"""How good is a real freshness check, and what does that mean for the evidence-gated policy?

The simulator assumes a freshness check that flags 80% of stale evidence with 5% false alarms. This study measures
what simple detectors actually achieve on real questions, then runs the simulator at the measured operating points.

Data: SituatedQA temporal context-dependent question identification (Zhang and Choi, EMNLP 2021): Natural Questions
style questions labelled by annotators as time-dependent (the answer changes over time, so retrieved evidence can go
stale) or not. Official train/dev/test splits (4,438 / 2,606 / 1,928 questions), downloaded from the authors'
GitHub repository at run time and never committed.

The label is a proxy: it says whether a question *can* have a stale answer, which is what a freshness check has to
recognise before it compares timestamps.

Detectors
  keywords   flags questions with temporal words (current, latest, now, this year, ...), no training
  tfidf_lr   word 1-2 gram TF-IDF and logistic regression trained on the train split; operating points at a
             false-alarm rate of 5%, 10% and 20%, with thresholds chosen on the dev split
"""
from __future__ import annotations

import json
import re
import statistics
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from . import simulator as sim

URL = "https://raw.githubusercontent.com/mikejqzhang/SituatedQA/master/data/id_data/temp.{}.jsonl"
KEYWORDS = re.compile(r"\b(current|currently|latest|now|today|this year|this season|recent|recently|newest|present|"
                      r"right now|at the moment|last|most recent|so far|as of|still|new|next|upcoming|who is|"
                      r"how many|record)\b", re.I)


def load(split: str, cache: str = "data/situatedqa") -> List[Dict]:
    p = Path(cache) / f"temp.{split}.jsonl"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(urllib.request.urlopen(URL.format(split), timeout=120).read())
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return [{"q": r["question"], "y": r["is_dependent"] == "yes"} for r in rows]


def rates(y: List[bool], flag: List[bool]) -> Tuple[float, float]:
    tp = sum(a and b for a, b in zip(y, flag))
    fp = sum((not a) and b for a, b in zip(y, flag))
    return tp / max(1, sum(y)), fp / max(1, len(y) - sum(y))


def detectors(train, dev, test) -> Dict[str, Dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    out = {}
    yt = [r["y"] for r in test]
    r, f = rates(yt, [bool(KEYWORDS.search(x["q"])) for x in test])
    out["keywords"] = {"recall": r, "false_alarm": f}
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform([x["q"] for x in train])
    m = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(Xtr, [x["y"] for x in train])
    pdev = m.predict_proba(vec.transform([x["q"] for x in dev]))[:, 1]
    ptest = m.predict_proba(vec.transform([x["q"] for x in test]))[:, 1]
    neg_dev = sorted((p for p, x in zip(pdev, dev) if not x["y"]), reverse=True)
    out["tfidf_lr_auroc"] = float(roc_auc_score(yt, ptest))
    for fa in (0.05, 0.10, 0.20):
        thr = neg_dev[max(0, int(fa * len(neg_dev)) - 1)]
        r, f = rates(yt, [p >= thr for p in ptest])
        out[f"tfidf_lr_fa{int(fa * 100)}"] = {"recall": r, "false_alarm": f, "threshold": float(thr)}
    out["test_positive_share"] = sum(yt) / len(yt)
    return out


def simulate(points: Dict[str, Tuple[float, float]], seeds=(17, 29, 43, 71, 101), episodes: int = 2000) -> Dict:
    eps = [e for s in seeds for e in sim.make_episodes(episodes, s)]
    base = {p: statistics.mean(sim.run_episode(e, p)[0]["episode_success"] for e in eps)
            for p in ("confidence_refresh", "refresh_every_step", "static_retrieval")}
    out = {"baselines": base, "gated": {}}
    for name, (r, f) in points.items():
        rows = [sim.run_episode(e, "evidence_gated_recovery", freshness=(r, f))[0] for e in eps]
        out["gated"][name] = {"recall": r, "false_alarm": f,
                              "episode_success": statistics.mean(x["episode_success"] for x in rows),
                              "retrievals": statistics.mean(x["retrievals"] for x in rows)}
    return out


def run(out: str = "results", figures: str = "figures") -> Dict:
    train, dev, test = load("train"), load("dev"), load("test")
    det = detectors(train, dev, test)
    points = {"assumed (v0.2)": (sim.FRESHNESS_RECALL, sim.FRESHNESS_FALSE_ALARM)}
    for k in ("keywords", "tfidf_lr_fa5", "tfidf_lr_fa10", "tfidf_lr_fa20"):
        points[k] = (det[k]["recall"], det[k]["false_alarm"])
    res = {"sizes": {"train": len(train), "dev": len(dev), "test": len(test)}, "detectors": det,
           "simulation": simulate(points)}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "freshness_study.json").write_text(json.dumps(res, indent=1))
    try:
        figure(res, Path(figures) / "freshness_real_detectors.png")
    except ImportError:
        pass
    return res


def figure(res: Dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    s = res["simulation"]
    g = s["gated"]
    names = list(g)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cols = ["#888888", "#e8b100", "#1f4e9c", "#1f4e9c", "#1f4e9c"]
    ax.bar(range(len(names)), [g[n]["episode_success"] * 100 for n in names], color=cols)
    for i, n in enumerate(names):
        ax.text(i, g[n]["episode_success"] * 100 + 1, f"{g[n]['episode_success'] * 100:.1f}%\nrecall {g[n]['recall']:.2f}"
                f"\nfalse alarm {g[n]['false_alarm']:.2f}", ha="center", fontsize=7.5)
    ax.axhline(s["baselines"]["confidence_refresh"] * 100, color="#c8102e", ls="--", lw=1.5,
               label=f"confidence refresh ({s['baselines']['confidence_refresh'] * 100:.1f}%)")
    ax.axhline(s["baselines"]["static_retrieval"] * 100, color="#7bc96f", ls=":", lw=1.5,
               label=f"no refresh ({s['baselines']['static_retrieval'] * 100:.1f}%)")
    labels = {"assumed (v0.2)": "assumed check\n(v0.2)", "keywords": "keyword\ndetector",
              "tfidf_lr_fa5": "trained,\n5% false alarms", "tfidf_lr_fa10": "trained,\n10% false alarms",
              "tfidf_lr_fa20": "trained,\n20% false alarms"}
    ax.set_xticks(range(len(names)), [labels[n] for n in names], fontsize=8)
    ax.set_ylabel("episodes with no wrong step (%)")
    ax.set_ylim(0, 95)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    r = run()
    print(json.dumps({"detectors": r["detectors"], "gated": r["simulation"]["gated"],
                      "baselines": r["simulation"]["baselines"]}, indent=1))
