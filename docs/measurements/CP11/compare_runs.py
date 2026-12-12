"""Binary and regression runs must be what they were before the tenth pass (contract 0).

Usage: python compare_runs.py BASELINE_RUNS NEW_RUNS

Each folder holds one sub-folder per gate run with `profile.json` and
`predictions.csv`. For every run present in BASELINE_RUNS the new files must be
identical, apart from: `meta.timing`; one new key, `headline.class_scores`, which
must be null; and the one warning text of contract 1.4. Prints one line per run and
exits 1 when any run differs or is missing.
"""
import json
import os
import sys

OLD_TEXT = "declare task='classification' only if it has two values."
NEW_TEXT = "declare task='classification' if its values are classes."


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def differences(old, new, path=""):
    if isinstance(old, dict) and isinstance(new, dict):
        found = []
        for key in sorted(set(old) | set(new)):
            if key not in old:
                found.append(f"{path}.{key}: new key")
            elif key not in new:
                found.append(f"{path}.{key}: key lost")
            else:
                found.extend(differences(old[key], new[key], f"{path}.{key}"))
        return found
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{path}: {len(old)} items became {len(new)}"]
        return [d for i, (a, b) in enumerate(zip(old, new))
                for d in differences(a, b, f"{path}[{i}]")]
    if isinstance(old, str) and isinstance(new, str) and old != new:
        if old.replace(OLD_TEXT, NEW_TEXT) == new:
            return []
    if type(old) is not type(new) or old != new:
        return [f"{path}: {old!r} became {new!r}"]
    return []


def main():
    baseline, fresh = sys.argv[1], sys.argv[2]
    bad = 0
    for run in sorted(os.listdir(baseline)):
        old_json = os.path.join(baseline, run, "profile.json")
        new_json = os.path.join(fresh, run, "profile.json")
        if not os.path.isfile(old_json):
            if os.path.isfile(new_json):
                print(f"DIFF {run}: stopped before, finishes now")
                bad += 1
            else:
                print(f"same {run} (no result, before and now)")
            continue
        if not os.path.isfile(new_json):
            print(f"DIFF {run}: finished before, no profile.json now")
            bad += 1
            continue
        old, new = load(old_json), load(new_json)
        old["meta"].pop("timing", None)
        new["meta"].pop("timing", None)
        found = []
        if "class_scores" not in new["headline"]:
            found.append(".headline.class_scores: key missing")
        elif new["headline"].pop("class_scores") is not None:
            found.append(".headline.class_scores: not null in a binary or regression run")
        found.extend(differences(old, new))
        with open(os.path.join(baseline, run, "predictions.csv"), "rb") as handle:
            old_bytes = handle.read()
        with open(os.path.join(fresh, run, "predictions.csv"), "rb") as handle:
            new_bytes = handle.read()
        if old_bytes != new_bytes:
            found.append("predictions.csv: bytes differ")
        if found:
            bad += 1
            print(f"DIFF {run}: " + "; ".join(found[:6])
                  + (f"; and {len(found) - 6} more" if len(found) > 6 else ""))
        else:
            print(f"same {run}")
    print(f"{'FAIL' if bad else 'PASS'}: {bad} run(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
