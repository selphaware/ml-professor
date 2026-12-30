"""Every parameter of the catalogue, given each of many odd values: a result or an InputError, never another error."""
import resource, sys, collections
root = sys.argv[1]
sys.path.insert(0, root)
import numpy as np, pandas as pd
from fractions import Fraction
from decimal import Decimal
import datetime as dt, enum
big = 10 ** 400
class Colour(str, enum.Enum):
    A = "rbf"
class Strange:
    def __iter__(self): raise RuntimeError("no")
ODD = [big, -big, 10**30, -10**30, 10**5000, 2**63, 2**63 - 1, 2**64, 0, -1, 1, 1.0, -0.0, 5e-324, 1.7976931348623157e308, float("nan"), float("inf"), -float("inf"),
       True, False, np.bool_(True), np.int8(3), np.uint64(2**64 - 1), np.float16(0.5), np.float32(0.1), np.float64("nan"), np.longdouble("1e4000"), np.longdouble("0.5"),
       Fraction(1, 3), Fraction(10**400, 1), Fraction(1, 10**400), Decimal("0.1"), Decimal("NaN"), Decimal("sNaN"), complex(1, 0), np.complex64(1),
       None, "", " ", "none", "None", "x", "xx", "1x", "x1", "64x32", "64X32", "1e3x5", "1e400", "1e400x2", "nanx3", "infx3", "9" * 400, "9" * 5000, "0x10", "rbf", "RBF", "auto", "scale", "sqrt", "\x00", "é", np.str_("rbf"), Colour.A, b"rbf", bytearray(b"1"),
       (), (1,), (1, 2), (1, (2, 3)), ((1, 2), (3, 4)), (1, None), (None,), ("rbf",), ((),), (big,), (1, big), (0.5, float("nan")), tuple(range(300)),
       [], [1], [1, 2], [1, [2, 3]], [[1, 2], [3, 4]], [None], [[]], [()], [[1, big]], [big], [float("nan")], list(range(300)), [list(range(300))], [[None]], [["a"]], [[[1]]], [{}], [{"min": 1}], [np.array([1, 2])], [np.array(5)], [np.array([[1, 2]])],
       range(0), range(1, 4), *((range(10**9),) if 'long' in sys.argv else ()), range(10**30), range(5, 1), range(1, 300),
       np.array(5), np.array(0.5), np.array("rbf"), np.array(None), np.array([]), np.array([1, 2]), np.array([0.5, 0.25]), np.array(["rbf", "linear"]), np.array([1, None], dtype=object), np.array([[1, 2], [3, 4]]), np.array([1, 2], dtype="datetime64[D]"),
       {1, 2}, frozenset([1]), {}, {"min": 1}, {"min": 1, "max": 3, "step": 1}, {"min": 1, "max": big, "step": 1}, {"min": 1, "max": 10**30, "step": 10**29}, {"min": 1, "max": 10**30, "times": 10}, {"min": -big, "max": 1, "step": big},
       {"min": 1, "max": 3, "step": big}, {"min": 1, "max": 3, "times": big}, {"min": 1, "max": 3, "times": 1e308}, {"min": 5e-324, "max": 1e308, "times": 1.0000001}, {"min": 5e-324, "max": 1e308, "step": 5e-324}, {"min": 1, "max": 3, "step": 10**5000},
       {"min": Fraction(1, 3), "max": 1, "step": Fraction(1, 3)}, {"min": Fraction(10**400), "max": 1, "step": 1}, {"min": np.float32(0.1), "max": 1, "step": np.float32(0.1)}, {"min": np.int64(1), "max": np.int64(9), "step": np.int64(2)}, {"min": np.longdouble("0.1"), "max": 1, "step": 0.1},
       {"min": Decimal(1), "max": 2, "step": 1}, {"min": [1], "max": 2, "step": 1}, {"min": np.array([1, 2]), "max": 3, "step": 1}, {"min": np.array(1), "max": 3, "step": 1}, {"min": None, "max": None, "step": None}, {"min": "1", "max": "2", "step": "1"},
       {"min": 1, "max": 2, "step": 1, 3: 4}, {1: 1, 2: 2, 3: 3}, {"min": True, "max": 3, "step": 1}, {"min": float("nan"), "max": 1, "step": 1}, {None: 1}, {(1,): 1, "min": 1, "max": 2}, collections.OrderedDict(min=1, max=3, step=1),
       pd.NA, pd.NaT, pd.Timestamp("2020-01-01"), pd.Timedelta(1, "D"), dt.date(2020, 1, 1), pd.Series([1, 2]), pd.Series([], dtype=float), pd.DataFrame({"a": [1]}), pd.Index([1, 2]), pd.array([1, None], dtype="Int64"),
       object(), object, len, lambda: 1, iter([1, 2]), (i for i in range(3)), Strange(), type, NotImplemented, Ellipsis, memoryview(b"12"), slice(1, 2)]
def show(v):
    try:
        text = repr(v).replace("\n", " ")
    except Exception as e:
        text = f"<{type(v).__name__} whose repr raises {type(e).__name__}>"
    return text if len(text) < 60 else text[:28] + " ... " + text[-20:]
raw, tried = collections.OrderedDict(), 0
which = sys.argv[2]
if which == "app":
    from mlprofessor import params, errors
    read = [(f, t, p.name, lambda f, t, asked, c=c: params.check({f: asked}, list(c), [t], c)) for c in (params.PROFILE, params.FORECAST) for f in c for t in c[f] for p in c[f][t]]
else:
    from mlprofessor import asked, errors
    read = [(f, t, n, lambda f, t, a: asked.check_params({f: a}, list(asked.KNOBS), t)) for f in asked.KNOBS for i, t in enumerate(asked.TASKS) for n in asked.KNOBS[f][i]]
taken = collections.Counter()
for f, t, n, call in read:
    for at, v in enumerate(ODD):
        tried += 1
        if hasattr(v, "__next__"):
            v = iter([1, 2])
        try:
            got = call(f, t, {n: v})
            taken[at] += 1
        except errors.ProfileError as e:
            pass
        except BaseException as e:
            raw.setdefault((at, type(e).__name__, str(e)[:90]), []).append((f, t, n))
print(which, len(read), "parameters by task", len(ODD), "values", tried, "tried")
for (at, kind, text), where in raw.items():
    print(f"  {show(ODD[at]):62s} {kind}: {text}  | {len(where)} parameters, e.g. {'.'.join(where[0])}")
print("raw:", len(raw), "kinds, of", len({k[0] for k in raw}), "values")
