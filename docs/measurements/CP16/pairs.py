"""Each new check seen to fail on the broken copy of the mode it names (P25 to P33), by hand:
the judge's whole self-test, which does this for every mode, is for GitHub's runners (D89).

    python docs/measurements/CP16/pairs.py [P25,P26,...]
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verify"))
import forecast_check as judge  # noqa: E402

NEW = [f"P{i}" for i in range(25, 34)]
judge.gate.root = Path(__file__).resolve().parents[3]     # the runs go where the judge's own go

if __name__ == "__main__":
    wrong = 0
    for fault in (sys.argv[1].split(",") if len(sys.argv) > 1 else NEW):
        with tempfile.TemporaryDirectory(prefix="pairs-") as folder:
            results = judge.gate.run(judge.copy_package(folder, fault))
        failed = [r for r in results if not r["ok"]]
        named = [r["id"] for r in failed if fault in r["catches"]]
        claims = [c["id"] for c in judge.gate._checks.values() if fault in c["catches"]]
        right = bool(named) and sorted(named) == sorted(claims)
        wrong += not right
        print(f"{'ok   ' if right else 'WRONG'} {fault}: {judge.FAULTS[fault][0]}")
        print(f"      claimed by {', '.join(claims)}")
        for r in failed:
            print(f"      FAIL {r['id']}: {' '.join(str(r['message']).split())[:230]}")
        sys.stdout.flush()
    print(f"{wrong} wrong")
    sys.exit(1 if wrong else 0)
