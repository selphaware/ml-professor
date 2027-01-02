"""T17: README.md: every command shown names things that exist, on any machine (D89)."""
import re
from pathlib import Path

import mlp_helpers as h

# A drive letter with a backslash, or the start of an absolute POSIX path of a machine.
ONE_MACHINE = re.compile(r"(?<![A-Za-z])[A-Za-z]:\\|(?<![\w.~])/(?:home|Users|usr|opt|mnt)/")


def _readme():
    path = h.REPO_ROOT / "README.md"
    assert path.is_file(), "README.md is missing"
    return path.read_text(encoding="utf-8")


def _command_lines(text):
    """Lines of fenced blocks, with continuation lines joined."""
    lines = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
        joined = re.sub(r"[ \t]*[\\`^][ \t]*\r?\n[ \t]*", " ", block)
        lines.extend(ln.strip() for ln in joined.splitlines() if ln.strip())
    return lines


def test_readme_says_how_to_run_from_a_clone_and_that_the_package_is_not_installed():
    """Until D89 the README named one machine's interpreter; it now says how to make
    the environment anywhere, and still says the clone's package is never installed."""
    text = _readme()
    assert "requirements.txt" in text and re.search(r"-m\s+venv\b", text)
    assert re.search(r"\b(not|never)\b[^.\n]{0,60}\binstall", text, re.I)


def test_no_command_names_a_folder_or_an_interpreter_of_one_machine():
    """D89: nothing in a fenced block depends on where the repo is or on one machine's
    interpreter, and every run of the tool is written `python -m predictable_professor ...`."""
    lines = _command_lines(_readme())
    for line in lines:
        assert not ONE_MACHINE.search(line), line
    runs = [ln for ln in lines if re.search(r"-m\s+predictable_professor\b", ln)]
    assert runs
    for line in runs:
        assert line.startswith("python -m predictable_professor "), line


def test_every_command_names_things_that_exist():
    text = _readme()
    commands = [ln for ln in _command_lines(text) if re.search(r"-m\s+predictable_professor\b", ln)]
    assert any(re.search(r"-m\s+predictable_professor\s+profile\b", ln) for ln in commands)

    # Each command is held to its own options (the thirteenth pass has two commands, the
    # fifteenth a third, `params`: D59, D94, D110).
    known = {}
    for name in ("profile", "forecast", "params"):
        help_out = h.run_cli([name, "--help"])
        assert help_out.returncode == 0 or name != "profile"
        known[name] = set(re.findall(r"--[a-z][a-z-]*", help_out.stdout)) | {"--help"}
    for line in commands:
        used = re.search(r"-m\s+predictable_professor\s+(profile|forecast|params)\b", line)
        for option in re.findall(r"(?<![\w-])--[a-z][a-z-]*", line):
            assert option in known[used.group(1) if used else "profile"], (option, line)
        for raw in re.findall(r"--data[ =]+(\"[^\"]+\"|'[^']+'|\S+)", line):
            data = Path(raw.strip("\"'"))
            if not data.is_absolute():
                data = h.REPO_ROOT / data
            assert data.is_file(), (raw, line)
