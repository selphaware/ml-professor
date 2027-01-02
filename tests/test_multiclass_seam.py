"""T79: the seam with three or more classes (CP11 contract sections 3.2, 3.3; spec 2.6).

A family supplied through `predictable_professor.extensions` returns `predict_proba` of shape
(rows, k), column i the probability of class code i; any other shape, or a value that is
not finite, fails that configuration. `fit` is handed a Series of codes 0..k-1.

Guard: M77 (too few probability columns fail the configuration).
"""
import numpy as np
import pandas as pd
import pytest

import cp11_helpers as m
import cp7_helpers as s
import mlp_helpers as h

SAID = {"time_col": False, "group_col": False}


def test_a_family_that_returns_rows_by_k_is_read_column_by_class():
    """3.2: (rows, k) accepted; `p_i` is column i as the model returned it (rows need not
    sum to one); the headline is that matrix's macro score."""
    frame = m.kclass_frame(500, seed=101)
    values = 3.0 * m.separating_values(frame["y"].tolist(), m.SORTED_REGIONS, seed=5)
    assert not np.allclose(values.sum(axis=1), 1.0)
    result = m.run(frame, families=[m.lookup_family("look", h.Log(), values)], **SAID)
    rows, _, proba = m.holdout_proba(result)
    assert np.array_equal(proba, values[rows])
    got = m.assert_headline_recomputed(result)
    codes = m.codes_of(frame["y"].iloc[rows].tolist(), m.SORTED_REGIONS)
    assert abs(got["score"] - m.macro_auc(codes, values[rows])) <= 1e-12


def _width_families(log, k, width):
    return [m.wrap_family("short", log, n_classes=k, width=width),
            m.wrap_family("good", log, n_classes=k)]


@pytest.mark.parametrize("k", [3, 4])
def test_m77_too_few_probability_columns_fail_the_configuration(k):
    """M77: a `predict_proba` with fewer columns than classes fails its configuration
    (3.2), and the others are still fitted.

    The short family returns the first k-1 columns of a fitted multinomial model: with the
    missing column read as zero (the fault) its fold scores are finite numbers and it would
    be `fitted`; here it is `failed`, with an error, and no fold score.
    """
    frame = m.kclass_frame(500, seed=102, regions=("north", "east", "west", "south")[:k],
                           shares=(0.4, 0.3, 0.2, 0.1)[:k])
    log = h.Log()
    result = m.run(frame, families=_width_families(log, k, k - 1), **SAID)
    models = {r["family"]: r for r in h.models_of(result)}
    assert models["short"]["status"] == "failed", models["short"]
    assert models["short"]["error"], models["short"]
    assert models["short"]["cv_mean"] is None and not models["short"]["chosen"]
    assert models["good"]["status"] == "fitted" and models["good"]["chosen"]
    assert result.headline["model"] == models["good"]["config"]


@pytest.mark.parametrize("shape", ["more_columns", "one_column", "flat"])
def test_any_other_shape_fails_the_configuration(shape):
    """3.2: k + 1 columns, one column, or a flat array: failed."""
    frame = m.kclass_frame(500, seed=103)
    log = h.Log()
    width = {"more_columns": 4, "one_column": 1, "flat": None}[shape]

    class Flat(m.KWrapEstimator):
        def predict_proba(self, X):
            return super().predict_proba(X)[:, 0].copy()

    if shape == "flat":
        families = [h.family("short", log, Flat, n_classes=3),
                    m.wrap_family("good", log, n_classes=3)]
    else:
        families = _width_families(log, 3, width)
    result = m.run(frame, families=families, **SAID)
    models = {r["family"]: r for r in h.models_of(result)}
    assert models["short"]["status"] == "failed", models["short"]
    assert models["good"]["status"] == "fitted"


def test_a_value_that_is_not_finite_fails_the_configuration():
    frame = m.kclass_frame(500, seed=104)
    values = m.separating_values(frame["y"].tolist(), m.SORTED_REGIONS, seed=6)
    bad = values.copy()
    bad[::7, 1] = np.inf
    log = h.Log()
    result = m.run(frame, families=[m.lookup_family("bad", log, bad),
                                    m.lookup_family("good", log, values)], **SAID)
    models = {r["family"]: r for r in h.models_of(result)}
    assert models["bad"]["status"] == "failed" and models["good"]["status"] == "fitted"
    m.assert_headline_recomputed(result)


def test_with_only_a_short_family_every_configuration_fails():
    import predictable_professor
    from predictable_professor import errors

    frame = m.kclass_frame(500, seed=105)
    err = m.raised(frame, families=[m.wrap_family("short", h.Log(), 3, width=2)], **SAID)
    assert err.code == "all_models_failed", f"{type(err).__name__}: {err}"


class _TypeRecorder(m.KWrapEstimator):
    seen = []

    def fit(self, X, y):
        _TypeRecorder.seen.append((type(y), y.dtype, list(y.index) == list(X.index),
                                   sorted(set(np.asarray(y).tolist()))))
        return super().fit(X, y)


def test_fit_is_handed_a_series_of_codes_0_to_k_minus_1():
    """3.3: `y` is a Series of whole-number codes 0..k-1, indexed as the rows of X."""
    _TypeRecorder.seen = []
    frame = m.kclass_frame(500, seed=106, regions=("north", "east", "west", "south"),
                           shares=(0.4, 0.3, 0.2, 0.1))
    m.run(frame, families=[h.family("t", h.Log(), _TypeRecorder, n_classes=4)], **SAID)
    assert len(_TypeRecorder.seen) == 6
    for kind, dtype, aligned, values in _TypeRecorder.seen:
        assert issubclass(kind, pd.Series) and aligned
        assert np.issubdtype(dtype, np.integer), dtype
        assert values == [0, 1, 2, 3]


@pytest.mark.parametrize("scheme", ["random", "time"])
def test_no_fit_sees_a_holdout_row_nor_its_own_folds_validation_rows(scheme):
    """Spec 2.6 with k classes: no model fit and no step fit is handed a holdout row or a
    row of its own fold's validation part; each fold's model predicts exactly its
    validation rows."""
    if scheme == "random":
        frame, said = m.kclass_frame(400, seed=107), SAID
    else:
        frame, said = m.kclass_time(500, seed=108), {"time_col": "date", "group_col": False}
    log = h.Log()
    result = m.run(frame, families=[m.wrap_family("rec", log, n_classes=3)],
                   steps=[h.step_factory(log)], **said)
    hold = set(h.holdout_rows(result))
    assert hold
    for ev in log.events:
        if ev["action"] == "fit":
            assert not set(ev["rows"]) & hold
            if ev["kind"] == "model":
                assert set(ev["y"]) == {0, 1, 2}
    models = log.objects("model")
    training = max((set(o["fit"]) for o in models), key=len)
    assert not training & hold
    fold_models = [o for o in models if set(o["fit"]) != training]
    assert len(fold_models) == 5
    for o in fold_models:
        assert set(o["predict"]) and not set(o["predict"]) & set(o["fit"])
        assert not set(o["predict"]) & hold
    for o in log.objects("step"):
        if set(o["fit"]) != training:
            assert not set(o["fit"]) & hold
