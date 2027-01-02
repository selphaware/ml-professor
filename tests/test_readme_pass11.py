"""T88: the README on the eleventh pass (CP12; D90): a caller's override of column roles.

It judges `README.md` against the running package; it neither edits the README nor adds
files. The README is read as `test_readme_examples` reads it, and its commands are run
from the repo root with `--out` in a temporary folder. What is asserted comes from the
contract (`docs/change-prompts/CP12-role-override.md`), not from the README's wording:
the section exists where it belongs and names the contract's words, the options table
has a row for `--role`, every command of the section runs with the exit code it states,
the first worked example prints the summary the README shows and writes what the
contract says, and the refusal example stops as the contract says.
"""
import re

import mlp_helpers as h
import test_readme_examples as rx

HEADING = "## Overriding a column's role"
BEFORE = "## Three or more classes"
AFTER = "## Validation schemes"
REFUSAL_ROLE = "signup_date=feature"
EXAMPLE_ROLE = "age=excluded"
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def _section():
    """The text of the section, from its heading to the next `## `."""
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


def _roles_of(args):
    return [args[i + 1] for i, token in enumerate(args[:-1]) if token == "--role"] + \
        [token.split("=", 1)[1] for token in args if token.startswith("--role=")]


def _commands():
    commands = rx._profile_commands(_section())
    assert commands, "the section shows at least one `-m predictable_professor profile` command"
    return commands


def _one_command(role):
    found = [args for args in _commands() if role in _roles_of(args)]
    assert found, f"the section shows no command with --role {role}"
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
    for needed in ("roles", "--role", "excluded_by_caller", "role_overridden",
                   "leak_screen_overridden", "role_override_refused", "input.roles",
                   "leak_rule", "column_not_found", "input_error", "all_missing",
                   "datetime", "numeric_with_separators", "constant", "free_text",
                   "unsupported_type"):
        assert needed in section, f"the section does not hold {needed!r}"
    for value in ("feature", "excluded"):
        assert f'"{value}"' in section or f"'{value}'" in section, \
            f"the section does not hold the value {value!r} in quotes"


def _prose_sentences(text):
    """The sentences of `text` outside its fenced blocks, white space joined."""
    prose = re.sub(r"```.*?```", " ", text, flags=re.S)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(prose.split())) if s.strip()]


def test_the_section_does_not_say_a_text_column_can_be_forced_in():
    """Contract 3 and ruling (b): a text identifier cannot be forced in. Every sentence of
    the section that speaks of forcing in or overruling a text column or text identifier
    says that it cannot be done."""
    forcing = re.compile(r"forc(e|ed|ing) in|overrul|becomes? a feature|turns? into a feature",
                         re.I)
    text_column = re.compile(r"\btext (column|identifier)s?\b", re.I)
    negation = re.compile(r"\b(cannot|can't|not|no|never|refus\w*)\b", re.I)
    found = [s for s in _prose_sentences(_section())
             if forcing.search(s) and text_column.search(s) and not negation.search(s)]
    assert found == [], f"the section says a text column can be forced in: {found}"


def test_the_section_names_the_copies_warning_and_the_date_warning():
    """Contract 11.1 (as the owner ruled it, D91) and 11.2: the run goes ahead and
    `copies_rule_bypassed` says so; the date warning is kept."""
    section = _section()
    for needed in ("copies_rule_bypassed", "duplicates", "date_column_undeclared"):
        assert needed in section, f"the section does not hold {needed!r}"


def test_the_section_does_not_say_the_copies_still_stop_the_run():
    """Contract 11.1 (D91): a table that stops for copies can finish once its identifier
    is forced in. No sentence of the section says that it still stops."""
    still = re.compile(r"\bstill stops?\b", re.I)
    found = [s for s in _prose_sentences(_section()) if still.search(s)]
    assert found == [], f"the section says the run still stops: {found}"


def test_the_options_table_has_a_row_for_role():
    rows = [line for line in _command_line_section().splitlines()
            if line.startswith("| `--role")]
    assert len(rows) == 1, "the options table of `## Command line` has no row for --role"


def test_the_readme_names_nothing_under_verify_or_tests():
    found = [m.group(0) for m in rx._UNDER_JUDGE.finditer(rx._readme())]
    assert found == [], f"README.md names paths under verify/ or tests/: {found}"


# ------------------------------------------------------------------ the commands

def test_every_command_of_the_section_runs_with_the_exit_code_it_states(tmp_path):
    """0, or 3 for the refusal example (`--role signup_date=feature`)."""
    for k, args in enumerate(_commands()):
        data = rx._option(args, "--data")
        assert data is not None and rx._is_kept_in_repo(data), (k, args)
        out = tmp_path / f"run{k}"
        proc = h.run_cli(rx._forced(args, out), as_given=True)
        if REFUSAL_ROLE in _roles_of(args):
            assert proc.returncode == 3, (args, proc.returncode, proc.stderr)
            assert h.files_in(out) == []
        else:
            assert proc.returncode == 0, (args, proc.stderr)
            assert h.files_in(out) == ["predictions.csv", "profile.json"]


def test_the_first_worked_example_prints_the_summary_the_readme_shows(tmp_path):
    args = _one_command(EXAMPLE_ROLE)
    assert rx._option(args, "--data") == "examples/customers.csv", args
    out = tmp_path / "example"
    proc = h.run_cli(_as_written(args, out), as_given=True)
    assert proc.returncode == 0, proc.stderr

    doc = h.load_json_strict(out / "profile.json")
    age = {rec["name"]: rec for rec in doc["columns"]}["age"]
    assert (age["role"], age["reason"]) == ("excluded", "excluded_by_caller"), age
    assert doc["input"]["roles"] == {"age": "excluded"}

    blocks = _blocks(_section())
    first = next(k for k, b in enumerate(blocks) if f"--role {EXAMPLE_ROLE}" in b)
    shown = [b.splitlines() for b in blocks[first + 1:] if b.startswith("task:")]
    assert shown, "the section quotes no summary after the example's command"
    shown = shown[0]
    printed = proc.stdout.splitlines()
    assert len(printed) == len(shown), (printed, shown)
    for got, want in zip(printed[:-1], shown[:-1]):
        assert _shape(got) == _shape(want), (got, want)
    assert printed[-1].startswith("wrote profile.json and predictions.csv to ")


def _refusal_command():
    """The refusal example: a fenced command with `--role signup_date=feature`, or, as the
    README may give it in words, the first example's command with that role in place of
    `--role age=excluded`."""
    found = [args for args in _commands() if REFUSAL_ROLE in _roles_of(args)]
    if found:
        return found[0]
    section = " ".join(_section().split())
    assert f"--role {REFUSAL_ROLE}" in section, "the section shows no refusal example"
    args = list(_one_command(EXAMPLE_ROLE))
    return [REFUSAL_ROLE if token == EXAMPLE_ROLE else token for token in args]


def test_the_refusal_example_stops_as_the_contract_says(tmp_path):
    args = _refusal_command()
    out = tmp_path / "refused"
    proc = h.run_cli(_as_written(args, out), as_given=True)
    assert proc.returncode == 3, (proc.returncode, proc.stderr)
    lines = [line for line in proc.stderr.splitlines() if line.strip()]
    assert len(lines) == 1, proc.stderr
    assert lines[0].startswith("error: role_override_refused:"), proc.stderr
    assert "'signup_date'" in lines[0] and "datetime" in lines[0], proc.stderr
    assert h.files_in(out) == []
    quoted = [ln.strip() for b in _blocks(_section()) for ln in b.splitlines()
              if ln.startswith("error: role_override_refused:")]
    assert quoted in ([], [lines[0]]), (quoted, lines[0])
