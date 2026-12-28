"""A freshness gate for an agent: should this question be answered from fresh retrieval?

    python -m dynamic_rag.gate train --out gate.joblib --false-alarm 0.20     # once, on SituatedQA
    python -m dynamic_rag.gate check --model gate.joblib "Who is the prime minister of the UK?"

    from dynamic_rag.gate import Gate; g = Gate.load("gate.joblib"); g.needs_refresh(question)

The study's v0.3 finding sets the defaults: the keyword rule found only 40% of time-dependent questions and made
the gated policy worse than no gate, while the trained detector at a 20% false-alarm rate gave the most clean
episodes. So the gate is the trained TF-IDF + logistic-regression detector, with its threshold chosen on the dev
split for the false-alarm rate you set (default 0.20). It is cheap enough to run on every question; a "yes" means
"retrieve again before answering", never "the stored answer is wrong".
"""

from __future__ import annotations

import argparse
from typing import List


class Gate:
    def __init__(self, vec, model, threshold: float, false_alarm: float):
        self.vec, self.model, self.threshold, self.false_alarm = vec, model, threshold, false_alarm

    @classmethod
    def fit(cls, train: List[dict], dev: List[dict], false_alarm: float = 0.20) -> "Gate":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        X = vec.fit_transform([x["q"] for x in train])
        m = LogisticRegression(C=4.0, solver="liblinear", class_weight="balanced").fit(X, [x["y"] for x in train])
        p = m.predict_proba(vec.transform([x["q"] for x in dev]))[:, 1]
        neg = sorted((s for s, x in zip(p, dev) if not x["y"]), reverse=True)
        thr = float(neg[max(0, int(false_alarm * len(neg)) - 1)]) if neg else 0.5
        return cls(vec, m, thr, false_alarm)

    def score(self, question: str) -> float:
        return float(self.model.predict_proba(self.vec.transform([question]))[0, 1])

    def needs_refresh(self, question: str) -> bool:
        return self.score(question) >= self.threshold

    def save(self, path: str) -> None:
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "Gate":
        import joblib

        return joblib.load(path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dynamic_rag.gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--out", default="gate.joblib")
    t.add_argument("--false-alarm", type=float, default=0.20)
    c = sub.add_parser("check")
    c.add_argument("--model", default="gate.joblib")
    c.add_argument("questions", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        from .freshness_study import load

        g = Gate.fit(load("train"), load("dev"), a.false_alarm)
        g.save(a.out)
        print(f"gate trained (threshold {g.threshold:.3f} for {a.false_alarm:.0%} false alarms on dev) -> {a.out}")
        return g
    g = Gate.load(a.model)
    out = []
    for q in a.questions:
        s = g.score(q)
        out.append((q, s >= g.threshold))
        print(f"{'REFRESH' if s >= g.threshold else 'stored ok'}  ({s:.2f})  {q}")
    return out


if __name__ == "__main__":
    main()
