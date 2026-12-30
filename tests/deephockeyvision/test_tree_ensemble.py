"""Plain-array tree models reproduce scikit-learn exactly."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from deephockeyvision import tree_ensemble as te

REPO = Path(__file__).resolve().parents[2]
PRODUCTION = {
    "entries/entry_typing_v001": True,
    "entries/entry_typing_v002": True,
    "possession/gapfill_v001": False,
    "possession/gapfill_v002": False,
    "puck/prior_selector_v1": False,
}


def _fitted(n_features=6, seed=0, **kwargs):
    sklearn = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(3000, n_features))
    X[rng.random(X.shape) < 0.1] = np.nan  # trains missing-value directions
    y = (np.nan_to_num(X[:, 0]) + np.nan_to_num(X[:, 1]) * X[:, 2].clip(0, None) > 0.3).astype(int)
    model = sklearn.HistGradientBoostingClassifier(max_iter=40, random_state=seed, **kwargs)
    return model.fit(X, y), rng


def _probe(rng, n, n_features):
    X = rng.normal(scale=2.0, size=(n, n_features))
    X[rng.random(X.shape) < 0.15] = np.nan
    X[rng.random(X.shape) < 0.01] = np.inf
    X[rng.random(X.shape) < 0.01] = -np.inf
    return X


@pytest.mark.parametrize("kwargs", [{}, {"max_depth": 3}, {"class_weight": "balanced"}])
def test_converted_model_is_bit_identical(kwargs, tmp_path):
    model, rng = _fitted(**kwargs)
    X = _probe(rng, 5000, 6)
    path = te.save(tmp_path / "m.npz", {"model": te.from_sklearn(model)})
    mine = te.load_one(path)
    assert np.array_equal(model.predict_proba(X), mine.predict_proba(X))
    assert np.array_equal(model.predict_proba(X.astype(np.float32)), mine.predict_proba(X.astype(np.float32)))
    for i in range(20):  # production scores one frame at a time
        assert np.array_equal(model.predict_proba(X[i:i + 1]), mine.predict_proba(X[i:i + 1]))
    assert mine.n_features_in_ == 6


def test_thresholds_are_split_exactly(tmp_path):
    model, _ = _fitted()
    mine = te.from_sklearn(model)
    inner = ~mine.leaf
    feat, th = mine.feature[inner], mine.threshold[inner]
    X = np.zeros((3 * len(th), 6))
    for j, (f, t) in enumerate(zip(feat, th)):  # at, just above, just below each split
        X[3 * j:3 * j + 3, f] = (t, np.nextafter(t, np.inf), np.nextafter(t, -np.inf))
    assert np.array_equal(model.predict_proba(X), mine.predict_proba(X))


def test_large_batches_are_chunked_identically():
    model, rng = _fitted()
    X = _probe(rng, 20_000, 6)
    mine = te.from_sklearn(model)
    assert np.array_equal(model.predict_proba(X), mine.predict_proba(X))


def test_refuses_what_it_cannot_reproduce():
    sklearn = pytest.importorskip("sklearn.ensemble")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    multi = sklearn.HistGradientBoostingClassifier(max_iter=5).fit(X, rng.integers(0, 3, 300))
    with pytest.raises(ValueError, match="binary"):
        te.from_sklearn(multi)
    Xc = np.column_stack([rng.integers(0, 4, 300), X[:, 1]])
    cat = sklearn.HistGradientBoostingClassifier(max_iter=5, categorical_features=[0]).fit(Xc, X[:, 0] > 0)
    with pytest.raises(ValueError, match="categorical"):
        te.from_sklearn(cat)
    with pytest.raises(TypeError):
        te.from_sklearn(object())


def test_wrong_width_is_refused():
    model, _ = _fitted()
    with pytest.raises(ValueError, match="expected shape"):
        te.from_sklearn(model).predict_proba(np.zeros((2, 5)))


def test_files_hold_no_pickled_objects(tmp_path):
    model, _ = _fitted()
    path = te.save(tmp_path / "m.npz", {"a": te.from_sklearn(model), "b": te.from_sklearn(model)})
    with np.load(path, allow_pickle=False) as data:
        assert all(data[k].dtype != object for k in data.files)
    assert sorted(te.load(path)) == ["a", "b"]


@pytest.mark.parametrize("stem", sorted(PRODUCTION))
def test_production_trees_match_their_training_files(stem):
    joblib = pytest.importorskip("joblib")
    src = REPO / "data" / "production_models" / f"{stem}.joblib"
    if not src.exists():
        pytest.skip("training files are private")
    obj = joblib.load(src)
    models = te.load(src.with_suffix(".npz"))
    sk = ({s: e["model"] for s, e in obj["stages"].items()} if PRODUCTION[stem] else {"model": obj})
    assert sorted(models) == sorted(sk)
    rng = np.random.default_rng(7)
    for name, model in sk.items():
        X = _probe(rng, 3000, model.n_features_in_) * 50
        assert np.array_equal(model.predict_proba(X), models[name].predict_proba(X)), name


def test_selector_alias_names_the_committed_file():
    from deephockeyvision.puck.prior_inferred_pass import (
        DEFAULT_SELECTOR, SELECTOR_SHA256_ALIASES, selector_identity)

    assert selector_identity("other") == "other"
    path = Path(DEFAULT_SELECTOR)
    if not path.is_file():
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha in SELECTOR_SHA256_ALIASES  # re-converting the file needs a new alias
    assert selector_identity(sha) == SELECTOR_SHA256_ALIASES[sha]


def test_production_typing_payload_loads():
    from deephockeyvision.events.entry_typing_registry import (
        PRODUCTION_TYPING_PATH, load_production_typing, type_from_features)

    if not Path(PRODUCTION_TYPING_PATH).is_file():
        pytest.skip("model weights not installed (run `deephockeyvision models --download`)")
    payload = load_production_typing()
    assert payload["version"] == "entry_typing_v002"
    for stage, entry in payload["stages"].items():
        feats = {k: 0.0 for k in entry["features"]}
        assert type_from_features(payload, stage, feats) in {"C", "D"}
