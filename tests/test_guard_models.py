"""CP13 contract section 8: the small faults M99 to M108 of the twelfth pass, task T94.

Each guard is written to fail on exactly its fault; where a second route exists it has
a second guard. Each docstring names the other tests of the pass that also hold it.
A guard that fails means the application is wrong, not the test.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

import cp13_helpers as m
import mlp_helpers as h

SAID = m.SAID


def _table(n=200, seed=0):
    return h.clf_frame(n, seed=seed, n_noise=2)


def _duplicate_columns(n=150):
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(size=(n, 3)), columns=["x1", "x1", "y"])


# ------------------------------------------------------------ M99

def test_m99_the_families_run_in_the_fixed_order_not_the_order_passed():
    """M99: the models table and `input.models` follow the fixed order. Also held by
    `test_models_argument.py::test_naming_the_fast_default_set_in_any_container_and_order_is_the_default_call`."""
    result = m.run(_table(seed=81), models=["tree", "linear"], **SAID)
    assert m.configs(result) == ["linear-0", "tree-0"]
    assert m.input_models(result) == ["linear", "tree"]


def _one_binary_feature(n=300, seed=82):
    """One binary feature `x` with some signal and a 0/1 target: the linear model and the
    tree each give two values that rank the rows the same way, so their fold scores tie."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, size=n)
    y = (rng.random(n) < np.where(x == 1, 0.7, 0.3)).astype(int)
    return pd.DataFrame({"x": x.astype(float), "y": y})


def test_m99_the_tie_break_follows_the_fixed_order():
    """M99 by its second route: where `linear-0` and `tree-0` tie in every fold, the
    earlier in the fixed order is chosen, whatever order they were passed in."""
    frame = _one_binary_feature()
    result = m.run(frame, models=["tree", "linear"], duplicates="keep", **SAID)
    by_name = {r["config"]: r for r in m.models(result)}
    assert by_name["linear-0"]["fold_scores"] == by_name["tree-0"]["fold_scores"], (
        "precondition: the two configurations tie in every fold",
        by_name["linear-0"]["fold_scores"], by_name["tree-0"]["fold_scores"])
    assert result.headline["model"] == "linear-0"
    assert by_name["linear-0"]["chosen"] and not by_name["tree-0"]["chosen"]


# ------------------------------------------------------------ M100

def test_m100_a_name_that_is_no_family_is_an_input_error():
    """M100. Also held by `test_models_argument.py::test_an_invalid_models_is_an_input_error`."""
    err = m.raised(_table(seed=83), models=["linear", "nope"], **SAID)
    m.assert_input_error(err)


def test_m100_a_name_in_capitals_beside_a_family_under_full_is_an_input_error():
    err = m.raised(_table(seed=84), models=["linear", "Network"], profile="full", **SAID)
    m.assert_input_error(err)


# ------------------------------------------------------------ M101

def test_m101_the_cap_is_handed_to_the_logistic_regression():
    """M101: the logistic fits of the models carry the caller's cap. Also held by
    `test_models_warnings.py::test_the_cap_reaches_every_logistic_fit_of_the_models`."""
    rec = m.Recorder()
    with rec.active():
        m.run(_table(seed=85), models=["linear"], max_iter=7, **SAID)
    assert len(rec.logistic_fits(7)) >= 6, [f["params"]["max_iter"] for f in rec.fits]


def test_m101_a_cap_of_1_changes_the_logistic_predictions():
    """M101 by effect: one iteration of the solver is not a thousand. With the linear
    model alone, the holdout predictions under a cap of 1 differ from those at the
    default, and the cap is named."""
    frame = m.separable_clf(300)
    capped = m.run(frame, models=["linear"], max_iter=1, **SAID)
    default = m.run(frame, models=["linear"], **SAID)
    a = capped.predictions.sort_values("row")["y_pred"].to_numpy(dtype=float)
    b = default.predictions.sort_values("row")["y_pred"].to_numpy(dtype=float)
    assert not np.allclose(a, b, rtol=0.0, atol=1e-6)
    assert len(m.of_code(capped, m.NOT_CONVERGED)) == 1


# ------------------------------------------------------------ M102

def test_m102_every_network_fit_standardises_on_its_own_rows():
    """M102 under time order on a rising target: every fit is found among the run's fits
    only when its target is standardised on its own rows (an early fold's rows have a far
    lower mean than the table's). Also held by
    `test_network.py::test_under_time_order_every_fit_standardises_on_its_own_rows`,
    `::test_f55_the_predictions_are_turned_back_to_the_targets_scale` and the regression
    case of `::test_the_final_fit_replayed_with_scikit_learn_gives_the_scored_predictions`."""
    frame = m.trending_reg(240, seed=86)
    ctx, _ = m.time_ctx(frame, ["z1", "z2"], "regression")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=3, time_col="date", group_col=False)
    assert rec.network_fits()
    for net in rec.network_fits():
        assert ctx.identify(net) is not None, "a fit not standardised on its own rows"


def test_m102_the_final_fit_is_handed_the_training_target_on_its_own_statistics():
    """M102 under the random scheme: the final fit's passes are handed its inner training
    rows' target standardised with the mean and `numpy.std` of the training rows, not of
    every usable row."""
    frame = m.scaled_reg(240, seed=87)
    ctx, split = m.random_ctx(frame, ["f1", "z1", "z2", "z3"], "regression")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=3, **SAID)
    rows = np.asarray(split["training"], dtype=int)
    got = ctx.split_of(rows)
    y_all = frame["y"].to_numpy(dtype=float)
    wrong = (y_all[rows] - y_all.mean()) / y_all.std()
    finals = [net for net in rec.network_fits()
              if net["X0"].shape == got["X_tr"].shape
              and np.allclose(net["X0"], got["X_tr"], rtol=0.0, atol=1e-12)]
    assert finals, "no final fit was handed the training rows' inner part"
    for net in finals:
        assert np.allclose(net["y0"], got["y_tr"], rtol=0.0, atol=1e-12)
        assert not np.allclose(net["y0"], wrong[got["i_tr"]], rtol=0.0, atol=1e-9)


# ------------------------------------------------------------ M103

def test_m103_only_the_configurations_that_reached_the_cap_are_named():
    """M103: a cap of 8 that some linear configurations reach and others do not. Also held
    by `test_models_warnings.py::test_the_warning_names_exactly_the_configurations_that_reached_the_cap`."""
    rec = m.Recorder()
    with rec.active():
        result = m.full(m.separable_clf(300), models=["linear"], max_iter=8, **SAID)
    hit = m.hit_configs(rec, 8)
    assert hit and len(hit) < 6, f"precondition: some but not all reach the cap ({hit})"
    named = m.configs_named(m.one_of_code(result, m.NOT_CONVERGED)["message"])
    assert set(named) == set(hit), (named, hit)


def test_m103_no_warning_where_no_fit_reached_the_cap():
    """M103 by its second route: at the default cap on an easy table, and for networks
    whose every fit patience ends long before a generous cap (computed from the recorded
    passes: the precondition), nothing is named."""
    frame = h.clf_frame(120, seed=88, n_noise=2)
    ctx, _ = m.random_ctx(frame, ["x1", "z1", "z2"], "classification")
    rec = m.Recorder()
    with rec.active():
        easy = m.run(_table(seed=88), **SAID)
        nets = m.full(frame, models=["network"], max_iter=600, **SAID)
    assert m.hit_configs(rec, 1000) == [] and m.hit_configs(rec, 600, ctx) == [], (
        "precondition: no fit reached its cap")
    assert m.of_code(easy, m.NOT_CONVERGED) == []
    assert m.of_code(nets, m.NOT_CONVERGED) == []


# ------------------------------------------------------------ M104

def _convergence(caught):
    from sklearn.exceptions import ConvergenceWarning

    return [w for w in caught if issubclass(w.category, ConvergenceWarning)]


def test_m104_no_convergence_warning_reaches_the_caller():
    """M104. Also held by `test_models_warnings.py::test_no_convergence_warning_reaches_the_caller`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.run(m.separable_clf(300), models=["linear"], max_iter=1, **SAID)
    assert _convergence(caught) == []


def test_m104_a_caller_who_turns_the_warning_into_an_error_gets_the_same_run():
    """M104 by its second route: under the caller's filter that turns `ConvergenceWarning`
    into an exception, the run is what it is without that filter."""
    from sklearn.exceptions import ConvergenceWarning

    frame = m.separable_clf(300)
    plain = m.run(frame, models=["linear"], max_iter=1, **SAID)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        strict = m.run(frame, models=["linear"], max_iter=1, **SAID)
    m.assert_same_run(plain, strict)
    assert m.models(strict)[0]["status"] == "fitted"


# ------------------------------------------------------------ M105

def test_m105_no_warning_when_every_default_family_is_named():
    """M105. Also held by `test_models_warnings.py::test_no_warning_when_nothing_is_left_out_under_fast`."""
    result = m.run(_table(seed=89), models=["linear", "tree"], **SAID)
    assert m.of_code(result, m.LEFT_OUT) == []


def test_m105_no_warning_for_a_superset_under_full():
    _, result, _ = m.all_five_run()
    assert m.of_code(result, m.LEFT_OUT) == []


# ------------------------------------------------------------ M106

@pytest.mark.parametrize("profile,text", [("fast", "linear"), ("full", "tree")])
def test_m106_a_bare_text_is_refused(profile, text):
    """M106: a bare text is not a list of names. Also held by
    `test_models_argument.py::test_an_invalid_models_is_an_input_error`."""
    err = m.raised(_table(seed=90), models=text, profile=profile, **SAID)
    m.assert_input_error(err)


def test_m106_a_bare_text_is_refused_before_loading():
    err = m.raised(_duplicate_columns(), models="linear", **SAID)
    m.assert_input_error(err)


# ------------------------------------------------------------ M107

def test_m107_true_is_not_a_cap():
    """M107. Also held by `test_models_argument.py::test_an_invalid_max_iter_is_an_input_error`."""
    err = m.raised(_table(seed=91), max_iter=True, **SAID)
    m.assert_input_error(err)


def test_m107_true_is_refused_before_loading():
    err = m.raised(_duplicate_columns(), max_iter=True, **SAID)
    m.assert_input_error(err)


# ------------------------------------------------------------ M108

def test_m108_under_the_seam_its_families_run_whatever_models_holds():
    """M108: neither filtered nor replaced. Also held by
    `test_models_argument.py::test_under_the_seam_its_families_run_whatever_models_holds`."""
    log = h.Log()
    result = m.run(_table(seed=92), families=[h.family("a", log), h.family("b", log)],
                   models=["linear"], **SAID)
    assert m.configs(result) == ["a-0", "b-0"]


def test_m108_a_seam_family_named_like_a_built_in_one_does_not_filter_the_others():
    log = h.Log()
    result = m.run(_table(seed=93), families=[h.family("linear", log),
                                              h.family("zzz", log)],
                   models=["linear"], **SAID)
    assert m.configs(result) == ["linear-0", "zzz-0"]
    assert m.input_models(result) == ["linear", "zzz"]
    assert {ev["family"] for ev in log.events if ev["kind"] == "model"} == {"linear", "zzz"}


# ------------------------------------------------------------ M109 (D93)

def test_m109_the_scored_predictions_are_those_of_the_best_pass():
    """M109: the weights of the pass with the lowest inner loss are kept, not the last
    pass's. The final fit replayed with scikit-learn (contract 4, steps 1 to 6) gives the
    run's predictions exactly; its last pass is not its best (precondition). Also held by
    `test_network.py::test_the_final_fit_replayed_with_scikit_learn_gives_the_scored_predictions`."""
    import test_network as tn

    frame = m.scaled_reg(200, seed=89)
    ctx, split = m.random_ctx(frame, ["f1", "z1", "z2", "z3"], "regression")
    rec = m.Recorder()
    with rec.active():
        result = m.full(frame, models=["network"], max_iter=200, **SAID)
    tn._replay_matches("regression", ctx, split, result, rec, 200)


def test_m109_every_fit_scores_with_the_weights_of_its_best_pass():
    """M109 by its second route: in every fit, the weights in place at its first scored
    prediction are those after its best pass (by its recorded inner losses); for some fit
    that pass is not its last (the precondition)."""
    frame = h.clf_frame(160, seed=90, n_noise=2)
    ctx, _ = m.random_ctx(frame, ["x1", "z1", "z2"], "classification")
    rec = m.Recorder(keep_weights=True)
    with rec.active():
        m.full(frame, models=["network"], max_iter=80, **SAID)
    not_last = 0
    for net in rec.network_fits():
        got = ctx.identify(net)
        assert got is not None
        _, best, _ = m.stop_rule(ctx.losses(net, got), 80)
        not_last += int(best < net["passes"] - 1)
        kept, used = net["weights"][best], net["scored"][0]["weights"]
        for a, b in zip(kept[0] + kept[1], used[0] + used[1]):
            assert np.array_equal(a, b), "the fit did not score with its best pass's weights"
    assert not_last, "precondition: some fit's last pass is not its best"


# ------------------------------------------------------------ M110 (D93)

def test_m110_every_pass_is_handed_nine_tenths_of_the_fit():
    """M110: every pass of a fit is handed the same rows, as many as `train_test_split`
    with `test_size=0.1` leaves of the fit, never the whole fit. Also held by
    `test_network.py::test_every_pass_is_handed_the_same_nine_tenths_and_the_tenth_is_never_trained_on`."""
    frame = m.scaled_reg(200, seed=91)
    ctx, _ = m.random_ctx(frame, ["f1", "z1", "z2", "z3"], "regression")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=3, **SAID)
    sizes = {len(c) for c in ctx.candidates}
    for net in rec.network_fits():
        assert net["same"]
        assert net["X0"].shape[0] in {n - int(np.ceil(0.1 * n)) for n in sizes}, \
            net["X0"].shape[0]
        assert net["X0"].shape[0] not in sizes, "a pass was handed every row of a fit"


def test_m110_the_inner_rows_are_never_trained_on():
    """M110 by its second route: the rows the loop scores after each pass are none of the
    rows its passes are handed, and the two together are the fit's rows."""
    frame = h.clf_frame(200, seed=92, n_noise=2)
    ctx, _ = m.random_ctx(frame, ["x1", "z1", "z2"], "classification")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=3, **SAID)
    for net in rec.network_fits():
        assert net["inner_X"] is not None
        trained = {tuple(r) for r in net["X0"]}
        inner = {tuple(r) for r in net["inner_X"]}
        assert not trained & inner, "an inner row was trained on"
        fits = [ctx.matrix(rows, rows) for rows in ctx.candidates]
        assert any(sorted(trained | inner) == sorted({tuple(r) for r in X}) for X in fits), \
            "the rows trained on and the inner rows are not together the rows of a fit"


# ------------------------------------------------------------ M111 (D93)

def test_m111_the_inner_tenth_is_stratified():
    """M111: in a classification the inner tenth is drawn within each class: every fit's
    passes are handed exactly the first part of `train_test_split(..., stratify=y)`, on a
    table of a rare class where a draw without regard to class differs for some fit (the
    precondition). Also held by `test_network.py::test_the_inner_tenth_is_drawn_within_each_class`."""
    import test_network as tn

    frame = tn._rare(300, seed=4)
    ctx, _ = m.random_ctx(frame, ["x1", "x2", "z1"], "classification")
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=2, **SAID)
    differs = 0
    for net in rec.network_fits():
        got = ctx.identify(net)
        assert got is not None, "a fit's passes are not the stratified split's first part"
        plain = ctx.split_of(got["rows"], stratify=False)
        differs += int(not np.array_equal(plain["i_tr"], got["i_tr"]))
    assert differs, "precondition: a draw without regard to class would be the same"


def test_m111_three_classes_keep_their_counts_in_the_inner_tenth():
    """M111 by its second route, with three classes: the count of each class among the
    rows a fit trains on is the stratified split's of some fit of the run; for some fit a
    draw without regard to class gives other counts (the precondition)."""
    import test_network as tn

    frame = tn._three_class_time(240, seed=93).drop(columns="date")
    ctx, _ = m.random_ctx(frame, ["f1", "f2", "z1"], "classification")
    pairs = [(ctx.split_of(rows), ctx.split_of(rows, stratify=False))
             for rows in ctx.candidates]
    rec = m.Recorder()
    with rec.active():
        m.full(frame, models=["network"], max_iter=2, **SAID)
    differs = 0
    for strat, plain in pairs:
        differs += int(not np.array_equal(np.bincount(plain["y_tr"], minlength=3),
                                          np.bincount(strat["y_tr"], minlength=3)))
    assert differs, "precondition: a draw without regard to class gives the same counts"
    allowed = [np.bincount(strat["y_tr"], minlength=3) for strat, _ in pairs]
    for net in rec.network_fits():
        counts = np.bincount(np.asarray(net["y0"], dtype=int), minlength=3)
        assert any(np.array_equal(counts, a) for a in allowed), counts


# ------------------------------------------------------------ M112 (D93)

def test_m112_the_network_reaching_the_cap_is_named():
    """M112: the loop's own count names the network; scikit-learn says nothing. Also held
    by `test_network.py::test_a_small_cap_names_every_network_configuration`."""
    result = m.full(h.clf_frame(160, seed=94, n_noise=2), models=["network"], max_iter=1,
                    **SAID)
    w = m.one_of_code(result, m.NOT_CONVERGED)
    assert m.configs_named(w["message"]) == m.NETWORK_NAMES


def test_m112_a_regression_network_at_a_cap_of_3_is_named():
    result = m.full(m.scaled_reg(160, seed=95), models=["network"], max_iter=3, **SAID)
    w = m.one_of_code(result, m.NOT_CONVERGED)
    assert m.configs_named(w["message"]) == m.NETWORK_NAMES
    assert m.holds_whole_number(w["message"], 3)
