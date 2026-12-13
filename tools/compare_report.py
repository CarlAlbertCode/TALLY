"""Report the registered noise tolerant comparison from results/COMPARE-*.json.

Structural recovery requires the correct start and a bijection preserving every transition.
Output correctness is a separate requirement. The relative rule and K1b rule are both reported.
"""
import glob, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARMS = ("internal", "robust", "faithful")


def recovered(arm, order):
    s = arm.get("structure", {})
    return (arm.get("status") == "ok" and arm.get("K") == order and bool(s.get("bijective"))
            and s.get("transitions_correct") == 1.0 and s.get("start_correct") is True)


def task_correct(arm, order):
    """Require verified outputs as well as the recovered transition structure."""
    return recovered(arm, order) and arm.get('structure', {}).get('outputs_correct') == 1.0


def _order(recs):
    return sorted(recs, key=lambda r: ({"a7": 0, "a5": 1, "a6": 2}.get(r["group"], 9), r["seed"]))


def load():
    """Load the original records without the registered amendments."""
    paths = [p for p in glob.glob(str(ROOT / "results" / "black_box_comparison" / "COMPARE-*-orbit-gdp-s*.json"))
             if not pathlib.Path(p).name.startswith("COMPARE-R")]
    return _order([json.loads(pathlib.Path(p).read_text()) for p in paths])


def load_amend(tag):
    return _order([json.loads(pathlib.Path(p).read_text())
                   for p in glob.glob(str(ROOT / "results" / "black_box_comparison" /
                                          f"COMPARE-{tag}-*-orbit-gdp-s*.json"))])


def load_r1():
    return load_amend("R1")


def amendment_verdicts(recs, frozen, arm):
    """An amended black-box arm, scored against the frozen internal arm on the same checkpoints."""
    rec = lambda r, rule: recovered(r["arms"].get(f"{arm}_{rule}", {}), r["order"])
    controls = [r for r in recs if r["group"] in ("a5", "a6")]
    a7 = [r for r in recs if r["group"] == "a7"]
    internal = sum(recovered(r["arms"]["internal_relative"], r["order"]) for r in frozen if r["group"] == "a7")
    amended = sum(rec(r, "relative") for r in a7)
    exact_somewhere = [any(c.get("K") == r["order"] and c.get("structure", {}).get("bijective")
                           and c.get("structure", {}).get("transitions_correct") == 1.0
                           for c in r["arms"].get(f"{arm}_relative", {}).get("candidates", [])) for r in a7]
    return {"controls": len(controls) == 6 and all(rec(r, rule) for r in controls for rule in ("k1b", "relative")),
            "a7_amended_relative": amended, "a7_amended_k1b": sum(rec(r, "k1b") for r in a7),
            "a7_internal_relative": internal, "matches": len(a7) == 3 and amended >= internal,
            "a7_exact_at_some_rho": exact_somewhere}


def r1_verdicts(r1, frozen):
    """Amendment R1: the gate-free robust arm."""
    v = amendment_verdicts(r1, frozen, "robust_nogate")
    return dict(v, R1a=v["controls"], R1b=v["matches"])


def verdicts(recs):
    by = lambda g: [r for r in recs if r["group"] == g]
    rec = lambda r, arm, rule: recovered(r["arms"].get(f"{arm}_{rule}", {}), r["order"])
    controls = [r for r in recs if r["group"] in ("a5", "a6")]
    a7 = by("a7")
    out = {
        "NT1": (len(controls) == 6 and all(rec(r, "robust", rule) for r in controls for rule in ("k1b", "relative"))),
        "NT2": (len(a7) == 3 and all(r["arms"]["faithful_k1b"]["status"] != "ok"
                                     and all(c["status"] == "over budget" for c in r["arms"]["faithful_k1b"]["candidates"])
                                     for r in a7)),
    }
    for rule in ("relative", "k1b"):
        out[f"a7_{rule}"] = {arm: sum(rec(r, arm, rule) for r in a7) for arm in ARMS}
    rob, internal = out["a7_relative"]["robust"], out["a7_relative"]["internal"]
    out["NT3"] = len(a7) == 3 and rob >= internal
    out["decision"] = ("robust matches or beats internal on A7: retire A7 as evidence for an internal-access advantage"
                       if rob >= internal else
                       "internal retains a structural selection advantage on A7; this does not imply correct outputs")
    return out



def output_audit(frozen):
    """Separate structural selection from all-state readout correctness."""
    print("\n## Selected structure and output audit\n")
    print("| checkpoint | arm | structure | all outputs | zero errors at 131072 |")
    print("| --- | --- | --- | --- | --- |")
    groups = [(frozen, "internal_relative"), (frozen, "faithful_relative"),
              (load_amend("R2"), "robust_wide_relative")]
    for records, arm in groups:
        for r in records:
            a = r['arms'].get(arm, {})
            outputs = a.get('structure', {}).get('outputs_correct')
            checked = ('not checked' if outputs is None else str(outputs == 1.0))
            print(f"| {r['group']} s{r['seed']} | {arm} | {recovered(a, r['order'])} | {checked} | "
                  f"{a.get('131072', {}).get('errors') == 0} |")
    print("Geometry keeps the neural decoder; its structure score alone does not certify deployed answers.")
    print("Black box task correctness requires the correct start, all transitions and all state outputs.")


def main():
    recs = load()
    print("## Transition structure and fresh sequence errors\n")
    print("| checkpoint | arm | rule | K | structure recovered | L2048 errors | L131072 errors (tail) | agree teacher @2048 "
          "| tokens | extraction s | storage bytes | inference s / 131k seq |")
    print("| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in recs:
        tag = f"{r['group'].upper()} s{r['seed']}"
        t = r["teacher"]
        print(f"| {tag} | teacher | -- | -- | -- | {t['2048']['errors']:,} | {t['131072']['errors']:,} "
              f"({t['131072']['tail_errors']}) | 1.0000 | -- | -- | -- | -- |")
        for arm in ARMS:
            for rule in ("relative", "k1b"):
                a = r["arms"].get(f"{arm}_{rule}")
                if a is None:
                    continue
                if a["status"] != "ok":
                    print(f"| {tag} | {arm} | {rule} | -- | **no** ({a['status']}) | -- | -- | -- | "
                          f"{a['tokens'] / 1e6:.2f}M | {a['wall_s']:.0f} | -- | -- |")
                    continue
                ok = recovered(a, r["order"])
                print(f"| {tag} | {arm} | {rule} | {a['K']} | {'yes' if ok else '**no**'} | {a['2048']['errors']:,} | "
                      f"{a['131072']['errors']:,} ({a['131072']['tail_errors']}) | {a['2048']['agree_teacher']:.4f} | "
                      f"{a['tokens'] / 1e6:.2f}M | {a['wall_s']:.0f} | {a['storage_bytes']:,} | "
                      f"{a['131072']['inference_s_per_seq']:.2f} |")
    v = verdicts(recs)
    print("\n## Verdicts\n")
    print(f"* NT1 (controls recovered by the robust arm, both rules): {'PASS' if v['NT1'] else 'FAIL'}")
    print(f"* NT2 (faithful WL* over budget on all three A7): {'PASS' if v['NT2'] else 'FAIL'}")
    print(f"* A7 recovered, relative rule: {v['a7_relative']}   K1b rule: {v['a7_k1b']}")
    print(f"* NT3 (robust matches internal on A7, relative rule): {'PASS' if v['NT3'] else 'FAIL'}")
    print(f"* Decision: {v['decision']}")
    output_audit(recs)
    r1 = load_r1()
    if r1:
        amendment_section(r1, recs, "R1", "robust_nogate",
                          "the robust arm without the confidence gate")
    r2 = load_amend("R2")
    if r2:
        amendment_section(r2, recs, "R2", "robust_wide", "the gate-free arm with the rho grid extended to 0.6")


def amendment_section(r1, recs, tag, arm, what):
    """One amendment's table and verdicts, scored against the frozen internal arm."""
    print(f"\n## Amendment {tag} -- {what} (beside the frozen result, not in place of it)\n")
    print("| checkpoint | rule | K | structure recovered | L2048 errors | L131072 errors (tail) | agree teacher @2048 | tokens "
          "| extraction s | storage bytes |")
    print("| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for r in r1:
        label = f"{r['group'].upper()} s{r['seed']}"
        for rule in ("relative", "k1b"):
            a = r["arms"][f"{arm}_{rule}"]
            if a["status"] != "ok":
                print(f"| {label} | {rule} | -- | **no** ({a['status']}) | -- | -- | -- | {a['tokens'] / 1e6:.2f}M | "
                      f"{a['wall_s']:.0f} | -- |")
                continue
            print(f"| {label} | {rule} | {a['K']} | {'yes' if recovered(a, r['order']) else '**no**'} | "
                  f"{a['2048']['errors']:,} | {a['131072']['errors']:,} ({a['131072']['tail_errors']}) | "
                  f"{a['2048']['agree_teacher']:.4f} | {a['tokens'] / 1e6:.2f}M | {a['wall_s']:.0f} | {a['storage_bytes']:,} |")
    w = amendment_verdicts(r1, recs, arm)
    if tag == "R2":
        for r in [x for x in r1 if x["group"] == "a7"]:
            cs = r["arms"][f"{arm}_relative"]["candidates"]
            print(f"  A7 s{r['seed']} per rho: " + "  ".join(
                f"{c['rho']}: {c['K']}{' STRUCTURE' if c.get('K') == r['order'] and c.get('structure', {}).get('bijective') and c.get('structure', {}).get('transitions_correct') == 1.0 else ''}"
                if c.get("K") else f"{c['rho']}: {c['status']}" for c in cs))
    print(f"\n* {tag}a (controls recovered, both rules): {'PASS' if w['controls'] else 'FAIL'}")
    print(f"* A7 recovered, relative rule: amended {w['a7_amended_relative']} / internal {w['a7_internal_relative']}"
          f"   (K1b rule, amended: {w['a7_amended_k1b']})")
    if not w["controls"]:
        print(f"* {tag}b: not scored -- the amended arm fails its controls, so it is not a working baseline")
    else:
        print(f"* {tag}b (amended arm matches internal on A7, relative rule): {'PASS' if w['matches'] else 'FAIL'}")
    if tag == "R2":
        print(f"* R2c (some rho recovers each A7 transition structure): {w['a7_exact_at_some_rho']}")


if __name__ == "__main__":
    main()
