"""Gradient-boosted tree models stored as plain arrays, with no pickle.

The production possession gap-fillers, the entry-typing stages and the puck
prior selector are scikit-learn ``HistGradientBoostingClassifier`` models.
Pickled (``.joblib``) models run code when loaded, so inference reads them
from ``.npz`` files of plain numeric arrays (``np.load(allow_pickle=False)``)
and evaluates them here, without scikit-learn.

``TreeEnsemble.predict_proba`` reproduces scikit-learn 1.9.0's arithmetic
step for step: inputs as float64; a missing value (NaN) follows the node's
``missing_go_to_left``, any other value goes left when ``x <= threshold``;
raw score = baseline, then each tree's leaf value added in training order;
probability = ``scipy.special.expit(raw)``, column 0 = ``1 - p``. Converted
models give bit-identical probabilities (``tests/deephockeyvision/test_tree_ensemble.py``
and the 2026-11-26 conversion check on every production model).

Only binary models with one tree per round, no categorical splits and no
preprocessor convert; anything else is refused rather than approximated.

Convert a trained model: ``python -m deephockeyvision.tree_ensemble <model.joblib>``
(writes ``<model>.npz``; a payload dict with a ``stages`` mapping, as entry
typing saves, also writes the non-model fields to ``<model>.json``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FORMAT = "tree_ensemble_v1"
_ARRAYS = ("baseline", "value", "feature", "threshold", "missing_left",
           "left", "right", "leaf", "roots", "n_features")
_CHUNK_CELLS = 1 << 18  # rows x trees evaluated per step (bounds memory)


def _max_depth(roots, left, right, leaf) -> int:
    """Edges on the longest root-to-leaf path over all trees."""
    depth, frontier = 0, np.asarray(roots, np.int64)
    while True:
        frontier = frontier[~leaf[frontier]]
        if not frontier.size:
            return depth
        frontier = np.concatenate([left[frontier], right[frontier]])
        depth += 1


class TreeEnsemble:
    """A binary gradient-boosted tree ensemble; ``predict_proba`` only."""

    def __init__(self, *, baseline, value, feature, threshold, missing_left,
                 left, right, leaf, roots, n_features):
        self.baseline = float(np.asarray(baseline, np.float64))
        self.value = np.asarray(value, np.float64)
        self.feature = np.asarray(feature, np.int64)
        self.threshold = np.asarray(threshold, np.float64)
        self.missing_left = np.asarray(missing_left, bool)
        self.left = np.asarray(left, np.int64)
        self.right = np.asarray(right, np.int64)
        self.leaf = np.asarray(leaf, bool)
        self.roots = np.asarray(roots, np.int64)
        self.n_features = int(np.asarray(n_features))
        # Evaluation walks every tree at once, one depth level per step; a
        # leaf points at itself so rows that reach one early stay put.
        own = np.arange(len(self.leaf))
        self._left = np.where(self.leaf, own, self.left)
        self._right = np.where(self.leaf, own, self.right)
        self._feature = np.where(self.leaf, 0, self.feature)
        self._depth = _max_depth(self.roots, self.left, self.right, self.leaf)

    @property
    def n_features_in_(self) -> int:
        return self.n_features

    def predict_proba(self, X) -> np.ndarray:
        from scipy.special import expit

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(
                f"expected shape (n, {self.n_features}), got {X.shape}")
        n = X.shape[0]
        raw = np.empty(n, np.float64)
        step = max(1, _CHUNK_CELLS // max(1, len(self.roots)))
        for start in range(0, n, step):
            raw[start:start + step] = self._raw(X[start:start + step])
        proba = np.empty((n, 2), np.float64)
        proba[:, 1] = expit(raw)
        proba[:, 0] = 1 - proba[:, 1]
        return proba

    def _raw(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        node = np.broadcast_to(self.roots, (n, len(self.roots))).copy()
        row = np.arange(n)[:, None]
        for _ in range(self._depth):
            x = X[row, self._feature[node]]
            go_left = np.where(np.isnan(x), self.missing_left[node],
                               x <= self.threshold[node])
            node = np.where(go_left, self._left[node], self._right[node])
        # baseline, then each tree's leaf in training order: accumulate is
        # strictly sequential, matching scikit-learn's ``raw += tree``.
        terms = np.empty((n, len(self.roots) + 1), np.float64)
        terms[:, 0] = self.baseline
        terms[:, 1:] = self.value[node]
        return np.add.accumulate(terms, axis=1)[:, -1]

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: np.asarray(getattr(self, name)) for name in _ARRAYS}


def from_sklearn(model) -> TreeEnsemble:
    """Convert a fitted ``HistGradientBoostingClassifier`` (needs sklearn)."""
    name = type(model).__name__
    if name != "HistGradientBoostingClassifier":
        raise TypeError(f"unsupported model type {name}")
    if model.n_trees_per_iteration_ != 1 or len(model.classes_) != 2:
        raise ValueError("only binary classifiers convert")
    if model._preprocessor is not None or model.is_categorical_ is not None:
        raise ValueError("categorical features are not supported")
    if type(model._loss).__name__ != "HalfBinomialLoss":
        raise ValueError(f"unsupported loss {type(model._loss).__name__}")
    base = np.asarray(model._baseline_prediction, np.float64)
    if base.shape != (1, 1):
        raise ValueError(f"unexpected baseline shape {base.shape}")
    parts = {k: [] for k in ("value", "feature", "threshold", "missing_left",
                             "left", "right", "leaf")}
    roots = []
    offset = 0
    for round_predictors in model._predictors:
        (predictor,) = round_predictors
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        roots.append(offset)
        parts["value"].append(nodes["value"])
        parts["feature"].append(nodes["feature_idx"])
        parts["threshold"].append(nodes["num_threshold"])
        parts["missing_left"].append(nodes["missing_go_to_left"].astype(bool))
        parts["left"].append(nodes["left"].astype(np.int64) + offset)
        parts["right"].append(nodes["right"].astype(np.int64) + offset)
        parts["leaf"].append(nodes["is_leaf"].astype(bool))
        offset += len(nodes)
    return TreeEnsemble(
        baseline=base[0, 0], roots=roots, n_features=model.n_features_in_,
        **{k: np.concatenate(v) for k, v in parts.items()})


def save(path: str | Path, models: dict[str, TreeEnsemble]) -> Path:
    """Write named ensembles to one ``.npz`` (atomic)."""
    path = Path(path)
    arrays = {"format": np.asarray(FORMAT), "names": np.asarray(sorted(models))}
    for key, model in models.items():
        if "/" in key:
            raise ValueError(f"model name {key!r} may not contain '/'")
        arrays.update({f"{key}/{n}": a for n, a in model.arrays().items()})
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return path


def load(path: str | Path) -> dict[str, TreeEnsemble]:
    """Read every ensemble in an ``.npz`` written by ``save`` (no pickle)."""
    with np.load(Path(path), allow_pickle=False) as data:
        if str(data["format"]) != FORMAT:
            raise ValueError(f"{path}: format {data['format']!s} != {FORMAT}")
        return {str(name): TreeEnsemble(**{n: data[f"{name}/{n}"] for n in _ARRAYS})
                for name in data["names"]}


def load_one(path: str | Path) -> TreeEnsemble:
    """Read a file holding exactly one ensemble."""
    models = load(path)
    if len(models) != 1:
        raise ValueError(f"{path}: expected one model, found {sorted(models)}")
    return next(iter(models.values()))


def convert(src: str | Path, out: str | Path | None = None) -> list[Path]:
    """Convert a ``.joblib`` holding a model, or a payload dict whose
    ``stages`` map to ``{"model": ..., ...}``, to ``.npz`` (+ ``.json``)."""
    import joblib

    src = Path(src)
    out = Path(out) if out else src.with_suffix(".npz")
    obj = joblib.load(src)
    if isinstance(obj, dict):
        stages = obj.get("stages")
        if not isinstance(stages, dict):
            raise ValueError(f"{src}: a payload dict needs a 'stages' mapping")
        models = {stage: from_sklearn(entry["model"]) for stage, entry in stages.items()}
        meta = {**obj, "stages": {stage: {k: v for k, v in entry.items() if k != "model"}
                                  for stage, entry in stages.items()},
                "trees": out.name}
        meta_path = out.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        save(out, models)
        return [out, meta_path]
    save(out, {"model": from_sklearn(obj)})
    return [out]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", nargs="+", help=".joblib model(s) to convert")
    args = ap.parse_args(argv)
    for src in args.src:
        for written in convert(src):
            print(f"{src} -> {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
