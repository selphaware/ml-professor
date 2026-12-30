"""What one build reads of each value and range, one line each, so that two builds can be compared."""
import sys, random
root, which = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
src = open("docs/measurements/CP17/odd_values.py").read().split("raw, tried")[0]
argv, sys.argv = sys.argv, ["x", root, which, "long"]
exec(src)
sys.argv = argv
if which == "app":
    from mlprofessor import params, errors
    places = [(f, t, p.name) for f in params.PROFILE for t in params.PROFILE[f] for p in params.PROFILE[f][t]]
    read = lambda f, t, n, v: params.check({f: {n: v}}, list(params.PROFILE), [t])[t]
else:
    from mlprofessor import asked, errors
    places = [(f, t, n) for f in asked.KNOBS for i, t in enumerate(asked.TASKS) for n in asked.KNOBS[f][i]]
    read = lambda f, t, n, v: asked.check_params({f: {n: v}}, list(asked.KNOBS), t)[t]
places.sort()
rng = random.Random(5)
def number():
    kind = rng.randrange(8)
    if kind == 0: return rng.randrange(0, 30)
    if kind == 1: return rng.randrange(-5, 3000)
    if kind == 2: return round(rng.random(), rng.randrange(1, 6))
    if kind == 3: return rng.random()
    if kind == 4: return round(rng.uniform(0, 100), rng.randrange(0, 4))
    if kind == 5: return 10.0 ** rng.randrange(-8, 9)
    if kind == 6: return rng.choice([0, 0.0, 1, 1.0, 0.5, 2, 2.0, 100, 255, 256, 5000])
    return rng.uniform(-2, 50)
def a_range():
    low = number()
    if rng.random() < 0.5:
        by = rng.choice([1, 2, 3, 0.1, 0.05, 0.01, 0.25, 10, 100, number()])
        high = low + by * rng.choice([0, 1, 2, 3, 4.5, 7, 12, 40, 199, 200, 201]) if rng.random() < 0.7 else number()
        return {"min": low, "max": high, "step": by}
    by = rng.choice([2, 3, 10, 1.5, 3.1622776601683795, 1.1, 100, 1.01, number()])
    try:
        high = low * by ** rng.choice([0, 1, 2, 3, 4.5, 7, 12]) if rng.random() < 0.7 else number()
    except (OverflowError, ZeroDivisionError):
        high = number()
    return {"min": low, "max": high if not isinstance(high, complex) else 1, "times": by}
n = 0
for f, t, name in places:
    for at, v in enumerate(ODD):
        if hasattr(v, "__next__"): v = iter([1, 2])
        try: out = repr(read(f, t, name, v))
        except errors.InputError: out = "refused"
        print(f, t, name, "odd", at, out.replace(str(big), "BIG")); n += 1
for i in range(60000):
    f, t, name = places[rng.randrange(len(places))]
    v = a_range() if rng.random() < 0.7 else [number() for _ in range(rng.randrange(1, 5))]
    try: out = repr(read(f, t, name, v))
    except errors.InputError: out = "refused"
    print(f, t, name, repr(v), out); n += 1
print("lines", n)
