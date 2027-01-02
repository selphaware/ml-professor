"""T93: the README on the twelfth pass (CP13; D92): the caller's list of model families,
the iteration cap and the network.

It judges `README.md` against the running package; it neither edits the README nor adds
files. The README is read as `test_readme_examples` reads it, and its commands are run
from the repo root with `--out` in a temporary folder and on one core, as written
otherwise (the network runs only under the full profile, so the profile is not forced).
What is asserted comes from the brief of the pass, not from the README's wording: a
section headed `## Choosing the models` between `## Overriding a column's role` and
`## Validation schemes` names the contract's words; the options table of
`## Command line` has a row for `--models` and one for `--max-iter`; every command of
the section exits 0; the command with `--profile full --models linear,network` on
`examples/customers.csv` prints the summary the README shows and writes
`input.models == ["linear", "network"]`; the README names nothing under `verify/` or
`tests/`.
"""
import re

import mlp_helpers as h
import test_readme_examples as rx

HEADING = "## Choosing the models"
BEFORE = "## Overriding a column's role"
AFTER = "## Validation schemes"
EXAMPLE_MODELS = "linear,network"
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def _section():
    text = rx._readme()
    assert HEADING + "\n" in text, f"the README has no section headed {HEADING!r}"
    start = text.index(HEADING + "\n")
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def _command_line_section():
    text = rx._readme()
    start = text.index("## Command line\n")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def _blocks(text):
    return re.findall(r"```[^\n]*\n(.*?)```", text, re.S)


def _commands():
    commands = rx._profile_commands(_section())
    assert commands, "the section shows at least one `-m predictable_professor profile` command"
    return commands


def _example():
    found = [args for args in _commands()
             if rx._option(args, "--models") == EXAMPLE_MODELS
             and rx._option(args, "--profile") == "full"]
    assert found, f"the section shows no command with --profile full --models {EXAMPLE_MODELS}"
    return found[0]


def _as_written(args, out):
    """The command as written, its output in `out` and on one core."""
    kept, skip = [], False
    for token in args:
        if skip:
            skip = False
            continue
        name = token.split("=", 1)[0]
        if name in ("--out", "--n-jobs"):
            skip = "=" not in token
            continue
        kept.append(token)
    return kept + ["--out", str(out), "--n-jobs", "1"]


def _shape(line):
    return _NUMBER.sub("N", line)


# ------------------------------------------------------------------ the words

def test_the_section_is_where_it_belongs():
    text = rx._readme()
    assert HEADING + "\n" in text, f"the README has no section headed {HEADING!r}"
    assert text.index(BEFORE) < text.index(HEADING) < text.index(AFTER)


def test_the_section_names_the_contracts_words():
    section = _section()
    for needed in ("models", "--models", "linear", "tree", "forest", "boosting", "network",
                   "default_family_left_out", "max_iter", "--max-iter", "not_converged",
                   "input.models", "input.max_iter", "full", "fast"):
        assert needed in section, f"the section does not hold {needed!r}"


def test_the_options_table_has_a_row_for_each_option():
    lines = _command_line_section().splitlines()
    for option in ("--models", "--max-iter"):
        rows = [line for line in lines if line.startswith(f"| `{option}")]
        assert len(rows) == 1, f"the options table of `## Command line` has no row for {option}"


def test_the_readme_names_nothing_under_verify_or_tests():
    found = [m.group(0) for m in rx._UNDER_JUDGE.finditer(rx._readme())]
    assert found == [], f"README.md names paths under verify/ or tests/: {found}"


# ------------------------------------------------------------------ the commands

def test_every_command_of_the_section_runs_with_exit_0(tmp_path):
    for k, args in enumerate(_commands()):
        data = rx._option(args, "--data")
        assert data is not None and rx._is_kept_in_repo(data), (k, args)
        out = tmp_path / f"run{k}"
        proc = h.run_cli(_as_written(args, out), as_given=True)
        assert proc.returncode == 0, (args, proc.stderr)
        assert h.files_in(out) == ["predictions.csv", "profile.json"]


def test_the_worked_example_prints_the_summary_the_readme_shows(tmp_path):
    args = _example()
    assert rx._option(args, "--data") == "examples/customers.csv", args
    out = tmp_path / "example"
    proc = h.run_cli(_as_written(args, out), as_given=True)
    assert proc.returncode == 0, proc.stderr

    doc = h.load_json_strict(out / "profile.json")
    assert doc["input"]["models"] == ["linear", "network"]
    assert {r["family"] for r in doc["models"]} == {"linear", "network"}

    blocks = _blocks(_section())
    first = next(k for k, b in enumerate(blocks)
                 if re.search(rf"--models[ =]{EXAMPLE_MODELS}\b", b))
    shown = [b.splitlines() for b in blocks[first + 1:] if b.startswith("task:")]
    assert shown, "the section quotes no summary after the example's command"
    shown = shown[0]
    printed = proc.stdout.splitlines()
    assert len(printed) == len(shown), (printed, shown)
    for got, want in zip(printed[:-1], shown[:-1]):
        assert _shape(got) == _shape(want), (got, want)
    assert printed[-1].startswith("wrote profile.json and predictions.csv to ")
