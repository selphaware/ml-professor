"""T1: the package imports and its surface has the pinned shape (spec 2)."""
import importlib
import importlib.metadata
import inspect
import re

import pytest

import mlp_helpers as h

ERRORS = [
    ("InputError", "input_error"),
    ("ColumnNotFoundError", "column_not_found"),
    ("DuplicateColumnsError", "duplicate_columns"),
    ("TargetConstantError", "target_constant"),
    ("TaskAmbiguousError", "task_ambiguous"),
    ("TaskUnsupportedError", "task_unsupported"),
    ("TimeColumnError", "time_column_invalid"),
    ("TooFewRowsError", "too_few_rows"),
    ("FastProfileError", "fast_profile_too_few_timestamps"),
    ("GapError", "gap_too_large"),
    ("NoFeaturesError", "no_features"),
    ("OneClassError", "one_class"),
    ("AllModelsFailedError", "all_models_failed"),
]


def test_package_surface_exists():
    import predictable_professor
    from predictable_professor import errors, extensions

    assert callable(predictable_professor.profile)
    assert isinstance(predictable_professor.ProfileResult, type)
    assert callable(extensions.use)
    stages = importlib.import_module("predictable_professor.stages")
    assert inspect.ismodule(stages)
    assert issubclass(errors.ProfileError, Exception)


def test_profile_signature_and_defaults():
    import predictable_professor

    params = inspect.signature(predictable_professor.profile).parameters
    expected = [
        ("data", inspect.Parameter.empty),
        ("target", inspect.Parameter.empty),
        ("task", "auto"),
        ("time_col", None),
        ("gap", 0),
        ("profile", "full"),
        ("seed", 0),
        ("out_dir", None),
        ("n_jobs", -1),
    ]
    names = list(params)
    assert [name for name, _ in expected] == names[:9]
    for name, default in expected:
        assert params[name].default == default, name
    # D59, D90: the eleventh pass adds `roles` after `group_col`.
    # D59, D92: the twelfth adds `models` and `max_iter` after `roles`.
    assert names[9:] in ([], ["duplicates"], ["duplicates", "group_col"],
                         ["duplicates", "group_col", "roles"],
                         ["duplicates", "group_col", "roles", "models", "max_iter"],
                         # D59, D108, D111: the fifteenth adds `folds` and `params`.
                         ["duplicates", "group_col", "roles", "models", "max_iter", "folds",
                          "params"]), names[9:]
    if "roles" in names[9:]:
        assert params["roles"].default is None
    if "models" in names[9:]:
        assert params["models"].default is None and params["max_iter"].default == 1000
    if "folds" in names[9:]:
        assert params["folds"].default == 5 and params["params"].default is None
    if "duplicates" in names[9:]:
        assert params["duplicates"].default == "error"
    if "group_col" in names[9:]:
        assert params["group_col"].default is None


@pytest.mark.parametrize("name,code", ERRORS)
def test_error_classes_and_codes(name, code):
    from predictable_professor import errors

    cls = getattr(errors, name)
    assert issubclass(cls, errors.ProfileError)
    assert cls.code == code


def test_help_exits_zero_and_lists_every_option():
    top = h.run_cli(["--help"])
    assert top.returncode == 0, top.stderr
    sub = h.run_cli(["profile", "--help"])
    assert sub.returncode == 0, sub.stderr
    for option in ["--data", "--target", "--out", "--task", "--time-col", "--gap",
                   "--profile", "--seed", "--n-jobs"]:
        assert option in sub.stdout, option


def test_requirements_pin_the_four_libraries():
    text = (h.REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    pins = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*==\s*([A-Za-z0-9_.\-]+)", line)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    for dist in ["pandas", "numpy", "scikit-learn", "threadpoolctl"]:
        assert dist in pins, f"{dist} is not pinned with =="
        assert pins[dist] == importlib.metadata.version(dist), dist
