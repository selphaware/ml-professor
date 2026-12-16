"""CP13 contract sections 3 and 5: `default_family_left_out` and `not_converged`, and the
capture of scikit-learn's `ConvergenceWarning` (D75, D92), task T91.

`default_family_left_out`: exactly one, `column` null, when `models` was passed and a
default family of the profile is not among those named; its message holds every default
family left out, in the fixed order, and the word `models`; never when `models` is
`None`, when every default family is named, or under the seam.

`not_converged`: exactly one, `column` null, when some fit of some configuration ended at
the cap; its message names every such configuration in table order, the cap as a whole
number in digits, and the word `max_iter`; never a `tree`, `forest`, `boosting` or ridge
configuration, nor a seam family. No `ConvergenceWarning` reaches the caller's Python
`warnings`. F51 and F52 are here.

Which fits ended at the cap is read from scikit-learn itself (`cp13_helpers.Recorder`):
a fit ended at the cap when scikit-learn said `ConvergenceWarning` for it.
"""
import warnings

import pytest

import cp13_helpers as m
import mlp_helpers as h

SAID = m.SAID


def _table(n=200, seed=0):
    return h.clf_frame(n, seed=seed, n_noise=2)


# ------------------------------------------------------------ default_family_left_out

@pytest.mark.parametrize("profile,models,left", [
    ("fast", ["linear"], ["tree"]),
    ("fast", ["tree"], ["linear"]),
    ("full", ["linear"], ["forest", "boosting"]),
    ("full", ["tree"], ["linear", "forest", "boosting"]),
    ("full", ["linear", "tree"], ["forest", "boosting"]),
], ids=["fast-linear", "fast-tree", "full-linear", "full-tree", "full-linear-tree"])
def test_a_default_family_left_out_is_named(profile, models, left):
    result = m.run(_table(seed=41), models=models, profile=profile, **SAID)
    w = m.one_of_code(result, m.LEFT_OUT)
    message = w["message"]
    for name in left:
        assert name in message, (name, message)
    positions = m.first_positions(message, left)
    assert positions == sorted(positions), ("not in the fixed order", message)
    assert "models" in message, message
    m.assert_reconciles(result, models)


def test_f51_the_fast_profile_without_its_tree_says_so():
    """F51, as the gate's `models.left_out_named` reads it."""
    result = m.run(_table(seed=42), models=["linear"], **SAID)
    w = m.one_of_code(result, m.LEFT_OUT)
    assert "tree" in w["message"] and "models" in w["message"], w


@pytest.mark.parametrize("models", [
    None, ["linear", "tree"], ("tree", "linear"), {"linear", "tree"},
    frozenset({"tree", "linear"}), ["tree", "linear", "tree"],
], ids=["none", "list", "tuple", "set", "frozenset", "repeated"])
def test_no_warning_when_nothing_is_left_out_under_fast(models):
    result = m.run(_table(seed=43), models=models, **SAID)
    assert m.of_code(result, m.LEFT_OUT) == []


def test_no_warning_when_every_default_family_is_named_with_others():
    """A superset under `full`: the five families (the shared run)."""
    _, result, _ = m.all_five_run()
    assert m.of_code(result, m.LEFT_OUT) == []


@pytest.mark.parametrize("profile", ["fast", "full"])
def test_no_warning_under_the_seam(profile):
    log = h.Log()
    result = m.run(_table(seed=44), families=[h.family("rec", log)], models=["linear"],
                   profile=profile, **SAID)
    assert m.of_code(result, m.LEFT_OUT) == []
    m.assert_reconciles(result, ["linear"], seam=True)


# ------------------------------------------------------------ not_converged

def test_f52_a_fit_stopped_at_the_cap_is_named():
    """F52, as the gate's `maxiter.cap_named` reads it: a cap of 1 under the fast profile;
    the logistic regression stops at it."""
    rec = m.Recorder()
    with rec.active():
        result = m.run(m.separable_clf(300), max_iter=1, **SAID)
    assert m.input_max_iter(result) == 1
    w = m.one_of_code(result, m.NOT_CONVERGED)
    assert m.configs_named(w["message"]) == ["linear-0"], w["message"]
    assert m.holds_whole_number(w["message"], 1), w["message"]
    assert "max_iter" in w["message"], w["message"]
    assert m.hit_configs(rec, 1) == ["linear-0"]
    m.assert_reconciles(result, None)


def test_no_warning_at_the_default_cap_on_an_easy_table():
    rec = m.Recorder()
    with rec.active():
        result = m.run(_table(seed=45), **SAID)
    assert m.hit_configs(rec, 1000) == [], "precondition: no logistic fit hits 1000"
    assert m.of_code(result, m.NOT_CONVERGED) == []


def test_the_warning_names_exactly_the_configurations_that_reached_the_cap():
    """Section 3.2, under `full` with the linear family: a cap of 8 on a table with strong
    signal, where a large `C` needs more iterations than a small one. The configurations
    named are those of which some fit (a fold or the final fit) ended at the cap, by
    scikit-learn's own word, in table order; the others are not named."""
    rec = m.Recorder()
    with rec.active():
        result = m.full(m.separable_clf(300), models=["linear"], max_iter=8, **SAID)
    hit = m.hit_configs(rec, 8)
    assert hit and len(hit) < 6, (
        f"precondition: some but not every linear configuration reaches a cap of 8 ({hit})")
    w = m.one_of_code(result, m.NOT_CONVERGED)
    assert m.configs_named(w["message"]) == hit, (w["message"], hit)
    assert m.holds_whole_number(w["message"], 8) and "max_iter" in w["message"]


def test_the_cap_reaches_every_logistic_fit_of_the_models():
    """Section 2.2: `LogisticRegression(max_iter=max_iter)`; with five folds and a final
    fit, at least six logistic fits carry the cap."""
    rec = m.Recorder()
    with rec.active():
        m.run(_table(seed=46), models=["linear"], max_iter=7, **SAID)
    assert len(rec.logistic_fits(7)) >= 6, [f["params"]["max_iter"] for f in rec.fits]


def test_never_for_ridge_regression_or_the_tree():
    """A regression under a cap of 1: ridge has no cap, the tree none: no warning, under
    `fast` and under `full` with `linear` and `tree`."""
    frame = h.reg_frame(200, seed=47)
    for profile in ("fast", "full"):
        result = m.run(frame, models=["linear", "tree"], profile=profile, max_iter=1,
                       **SAID)
        assert m.of_code(result, m.NOT_CONVERGED) == [], (profile, h.warnings_of(result))
        assert m.input_max_iter(result) == 1


def test_never_a_tree_forest_or_boosting_configuration():
    """The shared run of all five under a cap of 1: the warning names exactly the
    `linear` and `network` configurations that reached the cap, and none of the others;
    boosting's number of trees is not the cap."""
    _, result, rec = m.all_five_run()
    hit = m.hit_configs(rec, 1)
    assert hit, "precondition: some fit reaches a cap of 1"
    w = m.one_of_code(result, m.NOT_CONVERGED)
    named = m.configs_named(w["message"])
    assert named == hit, (named, hit)
    assert all(n.split("-")[0] in ("linear", "network") for n in named), named
    assert m.holds_whole_number(w["message"], 1) and "max_iter" in w["message"]


def test_never_for_a_seam_family():
    log = h.Log()
    result = m.run(m.separable_clf(300), families=[h.family("rec", log)], max_iter=1,
                   **SAID)
    assert m.of_code(result, m.NOT_CONVERGED) == []


def test_the_fit_s_result_is_used_as_it_is():
    """Section 3.2: the warning changes nothing else. The run under a cap of 1 is scored
    with the fits that stopped there: its linear configuration is fitted and chosen."""
    result = m.run(m.separable_clf(300), models=["linear"], max_iter=1, **SAID)
    record = m.models(result)[0]
    assert record["status"] == "fitted" and record["chosen"], record
    assert all(v is not None for v in record["fold_scores"]), record


# ------------------------------------------------------------ the Python warnings module

def _convergence(caught):
    from sklearn.exceptions import ConvergenceWarning

    return [w for w in caught if issubclass(w.category, ConvergenceWarning)]


@pytest.mark.parametrize("case", ["logistic_fast", "network_full"])
def test_no_convergence_warning_reaches_the_caller(case):
    """Section 3.2: scikit-learn's word is taken by the tool, never passed on."""
    frame = m.separable_clf(300)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if case == "logistic_fast":
            result = m.run(frame, max_iter=1, **SAID)
        else:
            result = m.full(frame, models=["network"], max_iter=1, **SAID)
    assert _convergence(caught) == [], [str(w.message) for w in _convergence(caught)]
    assert len(m.of_code(result, m.NOT_CONVERGED)) == 1


# ------------------------------------------------------------ reconciliation

@pytest.mark.parametrize("profile,models,max_iter", [
    ("fast", None, 1000), ("fast", ["linear"], 1), ("fast", ["tree"], 1),
    ("full", ["linear", "tree"], 2), ("full", ["tree"], 1000),
])
def test_the_run_reconciles_and_the_file_is_the_result(profile, models, max_iter, tmp_path):
    """Section 5 and spec 5.3 rule 5."""
    out = tmp_path / "out"
    result = m.run(m.separable_clf(240, seed=48), models=models, profile=profile,
                   max_iter=max_iter, out_dir=out, **SAID)
    m.assert_reconciles(result, models)
    m.assert_files_match(result, out)
    assert m.input_max_iter(result) == max_iter
