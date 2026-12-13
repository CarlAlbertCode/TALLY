"""Recompute the later TALLY comparisons from the supplied tables."""

from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median
import csv
import json


root = Path(__file__).resolve().parent


def read(name):
    path = root / name
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def near(predicted, observed):
    return bool(predicted and observed and .5 <= float(predicted) / float(observed) <= 2)


def forecast():
    measures = ("quadratic", "first_order", "transport", "norm", "rotated")

    def score(rows):
        return [sum(near(r[key + "_first_error"], r["first_neural_error"]) for r in rows)
                for key in measures]

    cases = read("prediction.csv")
    periodic = [r for r in cases if r["family"] not in ("biased", "uniform")]
    assert len(cases) == 480 and len(periodic) == 320
    families = {
        "identity_initial": [80, 79, 69],
        "identity_context": [80, 79, 76],
        "nonidentity_initial": [79, 78, 74],
        "nonidentity_context": [79, 78, 74],
    }
    for family, expected in families.items():
        subset = [r for r in periodic if r["family"] == family]
        assert len(subset) == 80
        counts = score(subset)
        assert [counts[i] for i in (0, 2, 3)] == expected
    assert score(periodic) == [318, 293, 314, 293, 306]
    for family, n, a, b in [("uniform", 78, 40, 61), ("biased", 75, 40, 58)]:
        random = [r for r in cases if r["family"] == family and r["first_neural_error"]]
        assert len(random) == n and score(random)[2:4] == [a, b]
    trials = read("scales.csv")
    assert score([r for r in trials if float(r["scale"])])[:3] == [128, 121, 128]
    zero = [r for r in trials if not float(r["scale"])]
    assert len(zero) == 32 and not any(r["first_neural_error"] for r in zero)

    controls = read("controls.csv")
    mixed = [r for r in controls if r["branch"] == "profiles"]
    assert score(mixed) == [119, 106, 118, 103, 116]
    assert all(int(r["local_transition_errors"]) == 0 for r in mixed)
    contrasts = [r for r in read("contrasts.csv") if r["method"] == "quadratic_first_error"]
    ratios = [float(r["observed_ratio"]) for r in contrasts]
    assert (len(ratios), sum(t > 1 for t in ratios), ratios.count(1)) == (32, 24, 1)
    large = [r for r in contrasts if float(r["predicted_ratio"]) >= 2]
    assert len(large) == 9 and sum(float(r["observed_ratio"]) >= 2 for r in large) == 8
    gru = [r for r in controls if r["branch"] == "gru" and r["family"] not in ("biased", "uniform")]
    assert score([r for r in gru if r["model"] != "randomized"]) == [64] * 5
    assert score([r for r in gru if r["model"] == "randomized"])[0] == 0
    trials = read("random_signs.csv")
    for model, expected in zip(sorted({r["model"] for r in trials}),
                               [(4.36, .53), (7.93, .89), (7.27, .59), (2.18, .25)]):
        samples = [r for r in trials if r["model"] == model and r["arm"].startswith("iid_")]
        for random, value in enumerate(expected):
            group = [float(r["restricted_horizon_ratio"]) for r in samples
                     if (r["family"] in ("uniform", "biased")) == random]
            assert round(median(group), 2) == value
    loops = [r for model in read("loop_predictions.json").values() for r in model]
    assert len(loops) == 640
    for field, endpoint, any_token in [("quadratic_prediction", 638, 636),
                                       ("directional_prediction", 616, 600), ("magnitude_proxy", 510, 574)]:
        assert sum(near(r[field], r["first_neural_endpoint_repetition"]) for r in loops) == endpoint
        assert sum(near((r[field] or 0) * len(r["word"]), r["first_neural_error"]) for r in loops) == any_token
    searches = read("search.csv")
    for k, expected in [("quadratic", 284), ("first_order", 287), ("magnitude", 264), ("random_relations", 608)]:
        assert round(geometric_mean(float(r["capped_cost"]) for r in searches if r["method"] == k)) == expected
    print("Forecasts checked on 320 periodic cases, 160 random cases and 640 loop cases.")


def repair():
    assert sum(r["repaired_error_free_cases"] for r in read("first_attempt.json")) == 145
    pilot = read("initial_repair.csv")
    arms = ("positive", "matched_shrink", "aligned_shrink", "installed_head", "exact")
    assert [sum(not r["first_neural_error"] for r in pilot if r["arm"] == a) for a in arms] == [1, 173, 211, 321, 322]
    data = read("repair.csv")
    cohorts = ("discovery", "confirmation", "transfer")
    passed = {}
    for arm, expected in [("original", [0, 10, 0]), ("repair", [184, 180, 123]),
                          ("state", [184, 180, 123]), ("matrix", [136, 180, 123])]:
        rows = [r for r in data if r["arm"] == arm]
        assert len(rows) == 528
        passed[arm] = {(r["model"], r["index"]) for r in rows if not r["first_neural_error"]}
        assert len(passed[arm]) == sum(expected)
        assert [sum(r["stage"] == c and not r["first_neural_error"] for r in rows) for c in cohorts] == expected
        assert len({(r["model"], r["index"]) for r in rows}) == 528
        tabulated = {"original": 39.5405, "repair": 99.6709, "state": 99.6770}
        if arm in tabulated:
            pct = 100 * sum(float(r["accuracy"]) for r in rows) / len(rows)
            assert round(pct, 4) == tabulated[arm]
        if arm == "state":
            failures = Counter(r["family"] for r in rows if r["first_neural_error"])
            assert failures == {"biased": 38, "periodic": 2, "periodic_context": 1}
            assert all(not r["first_actual_transport_error"] for r in rows if r["first_neural_error"])
    assert passed["repair"] == passed["state"]
    print("Complete streams checked. Original 10/528, both state fits 487/528, matrix fit 439/528.")


def history():
    rows = read("history.csv")
    assert len(rows) == 2816
    assert sorted(Counter(r["model"] for r in rows).values()) == [704] * 4
    cols = list(rows[0])[6:]
    for sample, expected in [("coarse", [766,652,768,765,768,768,580,768]),
                              ("stress", [2031,1699,2048,2042,2048,2048,1574,2048])]:
        subset = [r for r in rows if r["stratum"] == sample]
        assert [sum(r[c] == r["expected"] for r in subset) for c in cols] == expected
    def changes(a, b):
        return (sum(r[a] != r["expected"] == r[b] for r in rows),
                sum(r[a] == r["expected"] != r[b] for r in rows))
    assert changes("noappend", "identity80") == (5, 451)
    assert changes("identity80", "identity_then_identity") == (10, 207)
    assert changes("identity80", "identity_then_uniform") == (465, 0)
    swaps = read("memory_swap.json")
    assert len(swaps) == 16
    for pair in swaps:
        assert len(pair) == 4
        for source, hits in pair.items():
            assert hits == [int(source.startswith("uniform80"))] * 8 + [1] * 120
    gru = read("gru_history.json")
    assert [sum(r[a] == r["expected"] for r in gru) for a in
            ("original", "custom", "ordinary", "identity80", "uniform80", "identity_then_uniform", "canonical")] == [140,702,702,698,704,704,704]
    print("History checked on 2,816 endpoints, 16 memory swaps and 704 GRU endpoints.")


def check_reset(machine, edge_outputs=False):
    start = machine["initial"]
    todo = [(0, start)]
    seen = set()
    while todo:
        q, z = todo.pop()
        if (q, z) in seen:
            continue
        seen.add((q, z))
        if not edge_outputs and machine["readout"][z] != q:
            return False
        for a, target in enumerate(((q + 2) % 12, q ^ 1, q - q % 2)):
            if edge_outputs:
                if machine["output_after_token"][a][z] != target:
                    return False
                nxt = machine["transitions"][a][z]
            else:
                nxt = machine["table"][a][z]
            if nxt < 0:
                return False
            todo.append((target, nxt))
    return True


def reset():
    modes = ("prediction_centres", "empirical_centres", "direct_output_table", "kmeans12")
    tests = read("reset.json")
    for arm, expected in [("baseline", [0,0,2,0]), ("hard", [1,1,2,1]),
                          ("linear", [1,1,1,0]), ("hard_linear", [0,0,2,0])]:
        cohort = [v for k, v in tests.items() if k.split("/")[1] == arm]
        assert len(cohort) == 2
        assert [sum(check_reset(m[k]) for m in cohort) for k in modes] == expected
    assert check_reset(read("reset_development.json")["hard_linear"]["prediction_centres"])
    assert [k for k, v in read("products.json").items() if check_reset(v)] == ["prefix+prediction"]
    assert check_reset(read("nfsm.json")["identity-anchored"], True)
    print("Reset tables checked for all eight runs, the development fit, graph products and anchored NFSM.")


def dot(a, b):
    return sum(x*y for x, y in zip(a, b)) % 2


def verify_register(name, m):
    start = (1, 1, 1)
    eq = name.startswith("equality")
    weighted = "transitions" in m
    todo = [(start, tuple(m["initial" if weighted else "start"]))]
    seen = set()
    while todo:
        q, z = todo.pop()
        if (q, z) in seen:
            continue
        seen.add((q, z))
        y = dot(z, m["readout"]) if weighted else (int(z == start) if eq else z[0])
        if y != (int(q == start) if eq else q[0]):
            return False
        x, y, w = q
        for a, target in enumerate(((1-x,y,w), (x^y,y,w), (y,w,x))):
            if weighted:
                nxt = tuple(dot(z, col) for col in zip(*m["transitions"][str(a)]))
            else:
                nxt = tuple(dot(z, row)^c for row, c in zip(m["matrix"][a], m["offset"][a]))
            todo.append((target, nxt))
    return True


def registers():
    candidates = read("registers.json")
    passed = {n for n, m in candidates.items() if verify_register(n, m)}
    assert passed == {"bit7/hankel", "equality11/hankel", "equality11/synthesis",
                      "bit7/shortlist_learned", "bit7/operator_warm_soft"}, passed
    print("Checked", len(candidates), "register candidates by reachable state pairs.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run Python without -O so that the checks run.")
    forecast()
    repair()
    history()
    reset()
    registers()
