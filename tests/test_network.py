"""CP13 contract section 4, as rewritten after the review (D67, D92, D93): the `network`
family, task T92.

scikit-learn's `MLPClassifier` / `MLPRegressor` trained one pass at a time by the tool's
own loop of `partial_fit`: in a regression the target standardised on the fit's rows
(`numpy.std`, no correction, 0 read as 1); an inner tenth held out by
`train_test_split(..., test_size=0.1, random_state=seed, stratify=y)` (no `stratify` in
a regression) and never trained on; patience of 30 passes on the inner loss (log loss,
or the mean squared error of the standardised target), an improvement being a loss lower
by more than 0.0001, patience asked first; at most `max_iter` passes; the weights of the
best pass kept; predictions turned back in a regression. F54 to F57 are here.

The estimators are watched from the outside (`cp13_helpers.Recorder`): each network's
parameters at its first `partial_fit`, the matrix and target of its passes, and its
predictions; a prediction on the matrix it predicted after its first pass is an inner
prediction, any other is scored. The rows of each fit are found by `cp13_helpers.Ctx`:
the build's own split functions give the candidate row sets of the run, and the
preprocessing is `stages.Preprocessor`, which `profile()` uses (spec 2.7); a fit is
identified when the inner training part of one candidate, split as step 2 says, is
exactly what its passes were handed. The loop can then be replayed with scikit-learn
directly, and the run's scored predictions compared with the replay's, to the last digit.

No test asserts a score band.
"""
import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import mlp_helpers as h

SAID = m.SAID


def _net_records(result):
    return [r for r in m.models(result) if r["family"] == "network"]


def _clf(n=200, seed=0):
    return h.clf_frame(n, seed=seed, n_noise=2)


def _features(frame, drop=("y", "date", "who")):
    return [c for c in frame.columns if c not in drop]


def _three_class_time(n=240, seed=0):
    """Three classes written as text, drawn at random over time (so every fold holds each),
    with signal in `f1` and `f2`; daily dates in order."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(np.array(["east", "north", "west"]), size=n, p=[0.5, 0.3, 0.2])
    shift = {"east": (0.0, 0.0), "north": (1.5, 0.0), "west": (0.0, 1.5)}
    f1 = np.array([shift[v][0] for v in labels]) + rng.normal(size=n)
    f2 = np.array([shift[v][1] for v in labels]) + rng.normal(size=n)
    return pd.DataFrame({"date": h.dates(n), "f1": f1, "f2": f2, "z1": rng.normal(size=n),
                         "y": labels})


def _time_clf(n=200, seed=0):
    frame = _clf(n, seed)
    frame.insert(0, "date", h.dates(n))
    return frame


def _time_reg(n=200, seed=0):
    frame = m.scaled_reg(n, seed=seed)
    frame.insert(0, "date", h.dates(n))
    return frame


def _rare(n=400, seed=1, k=0.5):
    """Two classes, one rare (5%: the top of `z` = k × `x1` + noise), `x2` and `z1` noise.
    The signal is weak enough that no row's probability of the rare class passes one half
    while the network learns, so accuracy on the inner rows stands still (D93)."""
    rng = np.random.default_rng(seed)
    x1, x2, z1 = rng.normal(size=(3, n))
    z = k * x1 + rng.normal(size=n)
    y = (z >= np.quantile(z, 0.95)).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "z1": z1, "y": y})


def _identified(rec, ctx):
    """Every network fit of the run that did not raise, with the candidate it is (all
    must be one)."""
    out = []
    for net in rec.network_fits():
        if net["raised"]:
            continue
        got = ctx.identify(net)
        assert got is not None, (
            f"a fit of {m.network_config(net['params'])} whose passes were handed "
            f"{net['X0'].shape[0]} rows is no fit of the run split as contract 4 step 2 says")
        out.append((net, got))
    return out


def _final(pairs, result, n_training):
    chosen = result.headline["model"]
    found = [(net, got) for net, got in pairs
             if len(got["rows"]) == n_training and m.network_config(net["params"]) == chosen]
    assert found, "no final fit of the chosen network on the training rows was seen"
    return found


def _scored_on(net, X):
    return [p for p in net["scored"] if p["X"].shape == X.shape
            and np.allclose(p["X"], X, rtol=0.0, atol=1e-12)]


# ------------------------------------------------------------ the estimator

@pytest.mark.parametrize("task", ["classification", "regression"])
def test_the_estimator_of_the_table_reaches_scikit_learn(task):
    """Contract 4, the estimator: at its first pass every network holds the grid's
    `hidden_layer_sizes` and `alpha`, `solver="adam"`, `activation="relu"`,
    `learning_rate_init=0.01`, `random_state` the run's seed (7), and scikit-learn's
    default for every other argument: `early_stopping` stays `False`, and `max_iter` is
    the estimator's own default (the loop counts the passes). `fit` is never called;
    every pass of one fit is handed the same rows; a classifier is given
    `classes=numpy.unique(y)` of the fit."""
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    frame = _clf(200, seed=61) if task == "classification" else h.reg_frame(200, seed=61)
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=5, seed=7, **SAID)
    nets = rec.network_fits()
    assert nets and rec.network_fit_calls == 0
    cls = MLPClassifier if task == "classification" else MLPRegressor
    defaults = cls().get_params(deep=False)
    fixed = {"solver": "adam", "activation": "relu", "learning_rate_init": 0.01,
             "random_state": 7}
    for net in nets:
        assert net["cls"] == cls.__name__
        params = net["params"]
        for key, want in fixed.items():
            assert params[key] == want, (key, params[key])
        for key, want in defaults.items():
            if key in fixed or key in ("hidden_layer_sizes", "alpha"):
                continue
            assert params[key] == want, (key, params[key], want)
        assert params["early_stopping"] is False
        assert net["same"] and net["passes"] == 5
        if task == "classification":
            assert list(np.asarray(net["classes"])) == [0, 1], net["classes"]
    per_config = {n: sum(m.network_config(x["params"]) == n for x in nets)
                  for n in m.NETWORK_NAMES}
    assert all(count >= 5 for count in per_config.values()), per_config
    assert m.configs(result) == m.NETWORK_NAMES


# ------------------------------------------------------------ each task finishes

def _assert_finished_with_network_alone(result):
    assert m.configs(result) == m.NETWORK_NAMES
    assert [r["family"] for r in m.models(result)] == ["network"] * 6
    assert any(r["status"] == "fitted" for r in m.models(result))
    assert result.headline["model"] in m.NETWORK_NAMES
    assert result.headline["score"] is not None
    m.assert_reconciles(result, ["network"])


def test_two_classes_finish_with_the_network_alone():
    _assert_finished_with_network_alone(
        m.full(_clf(200, seed=63), models=["network"], max_iter=20, **SAID))


def test_a_regression_finishes_with_the_network_alone():
    _assert_finished_with_network_alone(
        m.full(m.scaled_reg(200, seed=64), models=["network"], max_iter=20, **SAID))


def test_three_classes_are_read_in_class_order():
    """Contract 4: the classes as they are, the probabilities in class order (D88): the
    `p_i` columns are the final fit's scored `predict_proba` of the holdout rows, row for
    row."""
    import cp11_helpers as k

    frame = _three_class_time(240, seed=65)
    ctx, split = m.time_ctx(frame, _features(frame), "classification")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=40, time_col="date",
                        group_col=False)
    _assert_finished_with_network_alone(result)
    assert result.to_dict()["task"]["classes"] == ["east", "north", "west"]
    rows, _, proba = k.holdout_proba(result)
    for net, got in _final(_identified(rec, ctx), result, len(split["training"])):
        assert list(np.asarray(net["classes"])) == [0, 1, 2]
        scored = _scored_on(net, ctx.matrix(got["rows"], np.asarray(rows)))
        assert scored, "the final fit never scored the holdout rows"
        assert np.array_equal(scored[0]["out"], proba)


# ------------------------------------------------------------ the inner tenth

@pytest.mark.parametrize("task", ["classification", "regression"])
def test_every_pass_is_handed_the_same_nine_tenths_and_the_tenth_is_never_trained_on(task):
    """Contract 4 step 2 and "The inner tenth": every pass of a fit is handed the inner
    training rows, as many as `train_test_split` with `test_size=0.1` leaves (never the
    whole fit), and the inner rows, which the loop predicts after each pass, are never
    among them. Every fit is a fold's training rows or the training rows."""
    frame = _clf(200, seed=66) if task == "classification" else m.scaled_reg(200, seed=66)
    ctx, split = m.random_ctx(frame, _features(frame), task)
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=4, **SAID)
    holdout = set(int(r) for r in split["holdout"])
    for net, got in _identified(rec, ctx):
        n = len(got["rows"])
        assert net["X0"].shape[0] == n - int(np.ceil(0.1 * n)) < n
        assert net["same"] and net["passes"] == 4
        assert np.array_equal(net["inner_X"], got["X_in"])
        trained = {tuple(row) for row in net["X0"]}
        assert not any(tuple(row) in trained for row in net["inner_X"])
        assert not holdout & set(int(r) for r in got["rows"])


def test_the_inner_tenth_is_drawn_within_each_class():
    """Contract 4 step 2: in a classification `stratify=y`. On a table of a rare class,
    where a tenth drawn without regard to class holds another count of it for some fit
    (computed: the precondition), every fit's passes are handed exactly the first part of
    the stratified split, in its order."""
    frame = _rare(300, seed=3)
    ctx, _ = m.random_ctx(frame, _features(frame), "classification")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=3, **SAID)
    differs = 0
    for net, got in _identified(rec, ctx):
        plain = ctx.split_of(got["rows"], stratify=False)
        differs += int(np.sum(plain["y_in"]) != np.sum(got["y_in"]))
    assert differs, "precondition: an unstratified tenth would hold the same counts"


# ------------------------------------------------------------ the loop

@pytest.mark.parametrize("task", ["classification", "regression"])
def test_patience_ends_a_fit_30_passes_after_its_best_or_the_cap_does(task):
    """Contract 4 step 4: the number of passes of every fit is the one the rule gives on
    its own inner losses (recomputed from its inner predictions): 30 after the best pass,
    or `max_iter`."""
    frame = _clf(200, seed=67) if task == "classification" else m.scaled_reg(200, seed=67)
    ctx, _ = m.random_ctx(frame, _features(frame), task)
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=60, **SAID)
    for net, got in _identified(rec, ctx):
        losses = ctx.losses(net, got)
        assert len(losses) == net["passes"], "one inner prediction after each pass"
        passes, best, by_patience = m.stop_rule(losses, 60)
        assert net["passes"] == passes
        assert (by_patience and passes == best + 1 + m.PATIENCE) or passes == 60


def _replay_matches(task, ctx, split, result, rec, max_iter):
    pred = result.predictions.set_index("row")
    rows = np.asarray(split["holdout"], dtype=int)
    for net, got in _final(_identified(rec, ctx), result, len(split["training"])):
        est, losses = m.replay(ctx, got, result.headline["model"], max_iter)
        assert np.array_equal(np.asarray(losses), np.asarray(ctx.losses(net, got))), \
            "the replay's inner losses differ from the tool's"
        _, best, _ = m.stop_rule(losses, max_iter)
        assert best < len(losses) - 1, "precondition: the last pass is not the best"
        Xh = ctx.matrix(got["rows"], rows)
        if task == "regression":
            mine = est.predict(Xh) * got["sd"] + got["mean"]
            theirs = pred.loc[rows, "y_pred"].to_numpy(dtype=float)
        else:
            proba = est.predict_proba(Xh)
            k = proba.shape[1]
            if k == 2:
                mine, theirs = proba[:, 1], pred.loc[rows, "y_pred"].to_numpy(dtype=float)
            else:
                mine = proba
                theirs = pred.loc[rows, [f"p_{i}" for i in range(k)]].to_numpy(dtype=float)
        assert np.array_equal(mine, theirs), float(np.max(np.abs(mine - theirs)))


@pytest.mark.parametrize("case", ["two_classes", "three_classes", "regression"])
def test_the_final_fit_replayed_with_scikit_learn_gives_the_scored_predictions(case):
    """Contract 4, one fit step by step, under `time_col`: the final fit of the chosen
    configuration, replayed with scikit-learn directly on its recorded rows (steps 1 to
    5), gives exactly the holdout predictions the run wrote (step 6: in a regression
    turned back with the fit's own mean and `numpy.std`). The replay keeps the weights of
    the pass with the lowest inner loss, and that pass is not the last (precondition)."""
    frame = {"two_classes": _time_clf(200, seed=68),
             "three_classes": _three_class_time(240, seed=68),
             "regression": _time_reg(200, seed=68)}[case]
    task = "regression" if case == "regression" else "classification"
    ctx, split = m.time_ctx(frame, _features(frame), task)
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=150, time_col="date",
                        group_col=False)
    _replay_matches(task, ctx, split, result, rec, 150)


def test_f57_a_rare_class_does_not_end_the_fit_at_its_first_pass():
    """F57 (D93): the loop reads the loss, never accuracy. On a table where the rare class
    never passes one half (`_rare`), some fits' share of inner rows classed rightly never
    rises above the first pass's by more than 0.0001 while their inner log loss does fall
    (both computed from the recorded passes: the precondition). Each such fit makes more
    than 31 passes, and the weights it scores with are not those of its first pass."""
    frame = _rare(400, seed=1)
    ctx, _ = m.random_ctx(frame, _features(frame), "classification")
    rec = m.Recorder(keep_weights=True)
    with rec.active():
        m.full(frame, models=["network"], max_iter=150, **SAID)
    flat = 0
    for net, got in _identified(rec, ctx):
        losses = ctx.losses(net, got)
        accuracy = [float(np.mean(np.argmax(p, axis=1) == got["y_in"]))
                    for p in net["inner_outs"]]
        if not (max(accuracy) <= accuracy[0] + 1e-4 and min(losses) < losses[0] - 1e-4):
            continue
        flat += 1
        assert net["passes"] > 31, net["passes"]
        first, used = net["weights"][0], net["scored"][0]["weights"]
        assert not all(np.array_equal(a, b) for a, b in zip(first[0], used[0])), \
            "the fit scored with the weights of its first pass"
    assert flat, "precondition: no fit whose inner accuracy stands still while its loss falls"


# ------------------------------------------------------------ the regression target

def test_f55_the_predictions_are_turned_back_to_the_targets_scale():
    """F55, contract 4 steps 1 and 6: a target of mean 1,000 and spread 250. Every fit is
    handed its rows' target standardised on them (the fit is identified by it), and the
    written `y_pred` are the final fit's scored outputs × the deviation + the mean of its
    rows, exactly."""
    frame = m.scaled_reg(200, seed=69)
    ctx, split = m.random_ctx(frame, _features(frame), "regression")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=40, **SAID)
    pred = result.predictions.set_index("row")
    rows = np.asarray(split["holdout"], dtype=int)
    for net, got in _final(_identified(rec, ctx), result, len(split["training"])):
        scored = _scored_on(net, ctx.matrix(got["rows"], rows))
        assert scored
        turned = np.ravel(scored[0]["out"]) * got["sd"] + got["mean"]
        assert np.array_equal(turned, pred.loc[rows, "y_pred"].to_numpy(dtype=float))
    assert abs(float(pred["y_pred"].mean()) - 1000.0) < 250.0


def test_under_time_order_every_fit_standardises_on_its_own_rows():
    """Contract 4 step 1 on a target that rises with time: an early fold's rows have a far
    lower mean than the table's, and every fit is still identified by its own rows'
    statistics."""
    frame = m.trending_reg(240, seed=70)
    ctx, _ = m.time_ctx(frame, ["z1", "z2"], "regression")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=5, time_col="date", group_col=False)
    assert len(_identified(rec, ctx)) >= 31


def test_a_constant_target_in_a_fit_is_read_with_a_deviation_of_1():
    """Contract 4 step 1: under time order the first fold trains on rows of one constant
    target; that fit is handed zeros, and the run finishes with the network fitted."""
    from predictable_professor import stages

    frame = m.trending_reg(240, seed=71, flat=45)
    keys, _ = stages.read_time(frame["date"])
    first = np.asarray(stages.split_time(keys)["folds"][0]["training"], dtype=int)
    assert frame["y"].to_numpy()[first].std() == 0.0, (
        "precondition: the first fold's training rows hold one constant target")
    ctx, _ = m.time_ctx(frame, ["z1", "z2"], "regression")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=5, time_col="date",
                        group_col=False)
    zeros = [net for net, got in _identified(rec, ctx)
             if len(got["rows"]) == len(first) and np.all(net["y0"] == 0.0)]
    assert zeros, "no network fit on the constant rows was handed a target of zeros"
    assert all(r["status"] == "fitted" for r in _net_records(result)), _net_records(result)


def test_no_other_family_and_no_baseline_is_touched():
    """Contract 4: the standardised target is the network's alone."""
    frame = m.scaled_reg(200, seed=72)
    alone = m.full(frame, models=["linear"], **SAID)
    both = m.full(frame, models=["linear", "network"], max_iter=10, **SAID)
    lin_alone = [r for r in m.models(alone) if r["family"] == "linear"]
    lin_both = [r for r in m.models(both) if r["family"] == "linear"]
    assert [r["fold_scores"] for r in lin_alone] == [r["fold_scores"] for r in lin_both]
    assert alone.to_dict()["baselines"] == both.to_dict()["baselines"]
    assert alone.headline["baseline_score"] == both.headline["baseline_score"]


# ------------------------------------------------------------ the cap

@pytest.mark.parametrize("cap", [1, 5])
def test_a_small_cap_names_every_network_configuration(cap):
    """Contract 3.2 and 4: below 30 passes patience cannot end a fit, so every fit makes
    `max_iter` passes and every network configuration is named, in table order, with the
    cap."""
    rec = m.Recorder()
    with rec.active():
        result = m.full(_clf(160, seed=73), models=["network"], max_iter=cap, **SAID)
    assert all(net["passes"] == cap for net in rec.network_fits())
    assert m.hit_configs(rec, cap) == m.NETWORK_NAMES
    w = m.one_of_code(result, m.NOT_CONVERGED)
    assert m.configs_named(w["message"]) == m.NETWORK_NAMES, w["message"]
    assert m.holds_whole_number(w["message"], cap) and "max_iter" in w["message"]


def test_a_cap_above_the_natural_stop_names_nothing():
    """Contract 3.2: when patience ends every fit before the cap, no network configuration
    is named (precondition: computed from the recorded passes)."""
    frame = _clf(120, seed=75)
    ctx, _ = m.random_ctx(frame, _features(frame), "classification")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=1000, **SAID)
    for net, got in _identified(rec, ctx):
        assert m.stop_rule(ctx.losses(net, got), 1000)[2], "precondition: patience ends every fit"
    assert m.hit_configs(rec, 1000, ctx) == []
    assert m.of_code(result, m.NOT_CONVERGED) == []


def _natural_stops(frame, ctx, cap=1000, **kw):
    """A run under a large cap: `(result, {config: [(passes, rows of the fit), ...]})`."""
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=cap, **kw)
    stops = {}
    for net, got in _identified(rec, ctx):
        passes, _, by_patience = m.stop_rule(ctx.losses(net, got), cap)
        assert by_patience, "precondition: patience ends every fit under the large cap"
        stops.setdefault(m.network_config(net["params"]), []).append(
            (passes, len(got["rows"])))
    return result, stops


def test_patience_is_asked_before_the_cap():
    """Contract 4 step 4: a loop that patience ends on its `max_iter`-th pass was ended by
    patience. With the cap set to the natural stop of the configuration whose longest fit
    is shortest (read from a run under a large cap), that configuration is not named, and
    every configuration with a longer fit is."""
    frame = _clf(120, seed=75)
    ctx, _ = m.random_ctx(frame, _features(frame), "classification")
    _, stops = _natural_stops(frame, ctx, **SAID)
    longest = {c: max(p for p, _ in fits) for c, fits in stops.items()}
    cap = min(longest.values())
    edge = [c for c, p in longest.items() if p == cap]
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=cap, **SAID)
    expected = [c for c in m.NETWORK_NAMES if longest[c] > cap]
    assert m.hit_configs(rec, cap, ctx) == expected
    found = m.of_code(result, m.NOT_CONVERGED)
    named = m.configs_named(found[0]["message"]) if found else []
    assert named == expected, (named, expected, edge)
    assert not set(edge) & set(named), edge


# ------------------------------------------------------------ failures

def _is(params, index):
    sizes, alpha = m.NETWORK_GRID[index]
    return (tuple(int(v) for v in np.atleast_1d(params["hidden_layer_sizes"])) == sizes
            and float(params["alpha"]) == alpha)


def test_a_network_fit_that_raises_fails_its_configuration():
    rec = m.Recorder(fail=lambda p: _is(p, 3))
    with rec.active():
        result = m.full(_clf(200, seed=76), models=["network"], max_iter=10, **SAID)
    by_name = {r["config"]: r for r in m.models(result)}
    assert by_name["network-3"]["status"] == "failed" and by_name["network-3"]["error"]
    for name in m.NETWORK_NAMES:
        if name != "network-3":
            assert by_name[name]["status"] == "fitted", by_name[name]
    assert len(m.of_code(result, "model_failed")) == 1
    assert result.headline["model"] != "network-3"


def test_a_network_prediction_that_is_not_finite_fails_its_configuration():
    rec = m.Recorder(non_finite=lambda p: _is(p, 1))
    with rec.active():
        result = m.full(m.scaled_reg(200, seed=77), models=["network"], max_iter=10, **SAID)
    by_name = {r["config"]: r for r in m.models(result)}
    assert by_name["network-1"]["status"] == "failed", by_name["network-1"]
    assert all(by_name[n]["status"] == "fitted" for n in m.NETWORK_NAMES if n != "network-1")
    assert result.headline["model"] != "network-1"


def _one_rare_row_in_the_first_fold(n=200, seed=78):
    """Two classes under time order, 10 rows of class 1 placed so that the first fold
    trains on exactly one of them and validates on another; every later fit holds at
    least two. `x1` and `z1` noise."""
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[[10, 30, 40, 60, 80, 110, 130, 140, 160, 180]] = 1
    return pd.DataFrame({"date": h.dates(n), "x1": rng.normal(size=n),
                         "z1": rng.normal(size=n), "y": y})


def test_a_fit_that_cannot_be_stratified_fails_its_configuration():
    """Contract 4: a fit in which a class has one row raises inside `train_test_split` and
    fails its configuration; the run goes on with the linear model. With the network alone
    every configuration fails and the run stops with `all_models_failed`."""
    from predictable_professor import errors, stages

    frame = _one_rare_row_in_the_first_fold()
    keys, _ = stages.read_time(frame["date"])
    folds = stages.split_time(keys)["folds"]
    assert int(frame["y"].to_numpy()[folds[0]["training"]].sum()) == 1, "precondition"
    assert int(frame["y"].to_numpy()[folds[0]["validation"]].sum()) >= 1, "precondition"
    result = m.full(frame, models=["linear", "network"], max_iter=5, time_col="date",
                    group_col=False)
    for r in m.models(result):
        assert r["status"] == ("failed" if r["family"] == "network" else "fitted"), r
    assert result.headline["model"].startswith("linear-")
    err = m.raised(frame, models=["network"], max_iter=5, profile="full", time_col="date",
                   group_col=False)
    assert isinstance(err, errors.AllModelsFailedError), f"{type(err).__name__}: {err}"


# ------------------------------------------------------------ the schemes

def test_under_the_grouped_scheme_every_pass_is_handed_rows_of_its_fit():
    """The review's gap (e): with `group_col` the network's fits are the grouped split's,
    found exactly, and the run finishes."""
    rng = np.random.default_rng(79)
    who = np.repeat([f"e{k:02d}" for k in range(40)], 5)
    frame = _clf(200, seed=79)
    frame.insert(0, "who", who[rng.permutation(200)])
    ctx, _ = m.random_ctx(frame, _features(frame), "classification",
                          groups=frame["who"].to_numpy())
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=5, time_col=False, group_col="who")
    assert len(_identified(rec, ctx)) == len(rec.network_fits()) >= 31
    assert result.to_dict()["validation"]["scheme"] == "grouped"


def test_under_duplicates_group_every_pass_is_handed_rows_of_its_fit():
    """The review's gap (e): with `duplicates="group"` the sets of rows that agree in every
    feature are the groups of the split (spec 2.7); the fits are found exactly."""
    frame = m.scaled_reg(180, seed=80)
    frame = pd.concat([frame, frame.iloc[:20].assign(y=frame["y"].iloc[:20] + 1.0)],
                      ignore_index=True)
    feats = _features(frame)
    labels = pd.factorize(pd.Series([tuple(r) for r in frame[feats].to_numpy()]))[0]
    ctx, _ = m.random_ctx(frame, feats, "regression", groups=labels)
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=5, duplicates="group", **SAID)
    assert len(_identified(rec, ctx)) == len(rec.network_fits()) >= 31


def test_under_time_order_with_entities_every_pass_is_handed_rows_of_its_fit():
    """The review's gap (e): a panel under `time_col` and `group_col`; the fits are the
    time split's, found exactly, and the run finishes."""
    rng = np.random.default_rng(81)
    n_dates, per = 60, 4
    frame = pd.DataFrame({
        "date": np.repeat(h.dates(n_dates).to_numpy(), per),
        "who": np.tile([f"s{k}" for k in range(per)], n_dates),
        "x1": rng.normal(size=n_dates * per), "z1": rng.normal(size=n_dates * per)})
    frame["y"] = 500.0 + 100.0 * frame["x1"] + 50.0 * rng.normal(size=len(frame))
    ctx, _ = m.time_ctx(frame, ["x1", "z1"], "regression")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=5, time_col="date",
                        group_col="who")
    assert len(_identified(rec, ctx)) == len(rec.network_fits()) >= 31
    assert result.to_dict()["validation"]["scheme"] == "time_ordered"


# ------------------------------------------------------------ F54, F56

def test_f54_the_network_is_really_fitted():
    """F54: on a noiseless XOR no straight line can give a fold a ROC AUC of 1 (the two
    positive points' scores have the sum of the two negative points'); a network can."""
    result = m.full(m.xor_frame(75), models=["linear", "network"], duplicates="keep",
                    max_iter=200, **SAID)
    records = m.models(result)
    assert [r["config"] for r in records] == m.LINEAR_NAMES + m.NETWORK_NAMES
    for r in records:
        if r["family"] == "linear":
            assert all(s is not None and s < 1.0 for s in r["fold_scores"]), r
    perfect = [r["config"] for r in records
               if r["family"] == "network" and all(s == 1.0 for s in r["fold_scores"])]
    assert perfect, [r["fold_scores"] for r in records if r["family"] == "network"]
    assert result.headline["model"] in m.NETWORK_NAMES


def test_f56_the_same_seed_gives_the_same_files_at_any_n_jobs(tmp_path):
    frame = m.scaled_reg(200, seed=82)
    outs = {}
    for name, n_jobs in (("first", 1), ("again", 1), ("two", 2)):
        outs[name] = tmp_path / name
        m.full(frame, models=["network"], max_iter=30, n_jobs=n_jobs, out_dir=outs[name],
               **SAID)
    first_doc, first_csv = m.out_files(outs["first"])
    for name in ("again", "two"):
        doc, csv = m.out_files(outs[name])
        assert h.without(doc, "meta.timing", "meta.n_jobs") == \
            h.without(first_doc, "meta.timing", "meta.n_jobs"), name
        assert csv == first_csv, name
