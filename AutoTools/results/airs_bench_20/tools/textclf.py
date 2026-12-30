"""Fast TF-IDF/linear cross-validated baseline for *tabular-with-text* classification.

Answers two questions in seconds: (a) is there any signal in the raw text at all,
(b) is the signal raw or inverted (a classic small-dataset artifact trap).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _configs(names: Sequence[str] | None = None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import make_pipeline

    all_cfg = {
        "word-lr": lambda: make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(C=4.0, max_iter=2000),
        ),
        "word-nb": lambda: make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), ComplementNB()
        ),
        "char-lr": lambda: make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                            sublinear_tf=True, max_features=200_000),
            LogisticRegression(C=4.0, max_iter=2000),
        ),
    }
    pick = list(names) if names else ["word-lr"]
    return {k: all_cfg[k] for k in pick if k in all_cfg}


def _oof(pipe, X, y, n_splits: int, seed: int):
    from sklearn.model_selection import StratifiedKFold

    n_splits = max(2, min(n_splits, int(np.min(np.unique(y, return_counts=True)[1]))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y)
    oof = np.zeros((len(y), len(classes)))
    fold = np.zeros(len(y), int)
    for k, (ti, vi) in enumerate(skf.split(X, y)):
        fold[vi] = k
        m = pipe()
        m.fit([X[i] for i in ti], y[ti])
        if hasattr(m, "predict_proba"):
            oof[vi] = m.predict_proba([X[i] for i in vi])
        else:
            d = m.decision_function([X[i] for i in vi])
            oof[vi] = np.asarray(d).reshape(len(vi), -1)
    return oof, classes, n_splits, fold


def cv_baseline(
    texts: Sequence[str],
    y: Sequence[Any],
    *,
    n_splits: int = 5,
    seed: int = 0,
    configs: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Cross-validated linear baseline report.

    Returns {'applicable', 'reason', 'majority_acc', 'results', 'best',
    'direction' ('raw'|'flipped'|'none'), 'flags'}.
    """
    y = np.asarray(list(y))
    X = [str(t) for t in texts]
    n, ncls = len(y), len(np.unique(y))
    rep: dict[str, Any] = {"applicable": True, "reason": "", "results": [],
                           "best": None, "direction": "none", "flags": [],
                           "n": n, "n_classes": ncls, "majority_acc": None}
    if n < 30 or ncls < 2 or ncls > 20:
        rep["applicable"] = False
        rep["reason"] = (f"needs >=30 rows and 2..20 classes (got n={n}, classes={ncls}); "
                         "for open-ended/numeric targets use an LLM solver instead")
        return rep

    import warnings

    from sklearn.metrics import roc_auc_score

    maj = float(np.bincount(np.unique(y, return_inverse=True)[1]).max() / n)
    rep["majority_acc"] = maj
    binary = ncls == 2
    for name, factory in _configs(configs).items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                oof, classes, ns, fold = _oof(factory, X, y, n_splits, seed)
            except Exception as e:  # pragma: no cover - degenerate inputs
                rep["flags"].append(f"{name}: failed ({e})")
                continue
        pred = classes[oof.argmax(1)]
        acc = float((pred == y).mean())
        res = {"name": name, "acc": round(acc, 4), "n_splits": ns, "auc": None,
               "fold_aucs": [], "fold_accs": [], "flip_acc": None,
               "fold_direction": "n/a"}
        if binary:
            p1 = oof[:, 1]
            res["auc"] = round(float(roc_auc_score(y, p1)), 4)
            res["flip_acc"] = round(1.0 - acc, 4)
            res["fold_aucs"] = [
                round(float(roc_auc_score(y[fold == f], p1[fold == f])), 3)
                for f in range(ns) if len(np.unique(y[fold == f])) == 2
            ]
            res["fold_accs"] = [
                round(float((pred[fold == f] == y[fold == f]).mean()), 3) for f in range(ns)
            ]
            dirs = {1 if a > 0.5 else -1 for a in res["fold_aucs"]}
            res["fold_direction"] = (
                "raw" if dirs == {1} else "flipped" if dirs == {-1} else "unstable"
            )
        rep["results"].append(res)

    if not rep["results"]:
        rep["applicable"] = False
        rep["reason"] = "all baseline configs failed"
        return rep

    usable = [r for r in rep["results"] if r["auc"] is not None]
    if usable:
        best = max(usable, key=lambda r: abs(r["auc"] - 0.5))
        direction = "raw" if best["auc"] > 0.5 else "flipped"
        if best["fold_direction"] == "unstable":
            rep["flags"].append(
                f"{best['name']}: fold-wise AUC disagrees across folds "
                f"({best['fold_aucs']}) -> treat any flip rule as noise")
            direction = "none"
        rep["best"] = best["name"]
        rep["direction"] = direction
        best_acc = max(
            (r["flip_acc"] if direction == "flipped" and r["flip_acc"] is not None else r["acc"])
            for r in rep["results"]
        )
        if direction == "flipped" and best["fold_direction"] == "flipped":
            rep["flags"].append(
                "ANTI-CORRELATED OOF (AUC<0.5): flipping the rule is often a "
                "dataset/split artifact and can score <chance on test -- verify on a "
                "holdout or prefer a stronger model before submitting a flipped rule")
        if best_acc <= maj + 0.02:
            rep["flags"].append("no config beats the majority-class baseline")
    else:
        rep["best"] = max(rep["results"], key=lambda r: r["acc"])["name"]
    return rep


def format_report(rep: dict[str, Any]) -> str:
    """Human/agent-readable one-screen summary."""
    if not rep.get("applicable"):
        return f"textclf: NOT APPLICABLE -- {rep.get('reason')}"
    lines = [f"textclf baseline on n={rep['n']} rows, {rep['n_classes']} classes "
             f"(majority_acc={rep['majority_acc']:.3f})"]
    for r in rep["results"]:
        lines.append(f"  {r['name']:<10} acc={r['acc']:.3f} flip_acc={r['flip_acc']} "
                     f"auc={r['auc']} folds={r['n_splits']} dir={r['fold_direction']}")
    lines.append(f"  best={rep['best']} direction={rep['direction']}")
    lines += [f"  FLAG: {f}" for f in rep["flags"]]
    return "\n".join(lines)


def fit_predict(
    texts_tr: Sequence[str],
    y: Sequence[Any],
    texts_te: Sequence[str],
    *,
    config: str | None = None,
    direction: str = "raw",
) -> np.ndarray:
    """Fit the chosen baseline on all training rows and predict the test rows.

    `direction='flipped'` inverts binary predictions (only when the CV report
    explicitly told you to, and after you have sanity-checked it).
    """
    y = np.asarray(list(y))
    pipe = _configs([config or "word-lr"])[config or "word-lr"]()
    pipe.fit([str(t) for t in texts_tr], y)
    pred = np.asarray(pipe.predict([str(t) for t in texts_te]))
    if direction == "flipped":
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("flip is only defined for binary targets")
        pred = np.where(pred == classes[1], classes[0], classes[1])
    return pred
