"""Summary of the frame certificates and frame execution: counts, certificate times and exactness at L1,048,576."""
import argparse
import json
import statistics as st
from pathlib import Path

TASKS, SEEDS = ("a5", "s5", "a6", "a7"), (12311, 12312, 12313, 12314, 12315)
HIST = [(t, s) for t in ("a5", "a6", "a7", "s7") for s in (12301, 12302, 12303)]
PROD = [(t, s) for t in ("a5xz7", "a5xa5") for s in (12301, 12302, 12303)]


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tail(d, L, mode):
    return (d or {}).get("lengths", {}).get(str(L), {}).get(mode, {}).get("tail64")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--regenerative", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cert = {n: load(a.directory / f"CERT-{n}.json") for n in
            [f"{t}-orbit-gdp-nh4-s{s}" for t in TASKS for s in SEEDS]
            + [f"{t}-{arm}-s{s}" for t in TASKS for s in SEEDS for arm in ("orbit-gdp-nh4-b1p99", "orbit-gdp-nh4-dense")]
            + [f"{t}-orbit-gdp-s{s}" for t, s in HIST + PROD]}
    ev = {n: load(a.directory / f"PERM-{n}.json") for n in cert}
    ok = lambda n: bool((cert.get(n) or {}).get("certified"))
    conf = [f"{t}-orbit-gdp-nh4-s{s}" for t in TASKS for s in SEEDS]
    b99 = [f"{t}-orbit-gdp-nh4-b1p99-s{s}" for t in TASKS for s in SEEDS]
    dense = [f"{t}-orbit-gdp-nh4-dense-s{s}" for t in TASKS for s in SEEDS]
    hist = [f"{t}-orbit-gdp-s{s}" for t, s in HIST]
    prod = [f"{t}-orbit-gdp-s{s}" for t, s in PROD]

    certified_conf = [n for n in conf if ok(n)]
    times = {n: c["seconds_cpu"] for n, c in cert.items() if c and "seconds_cpu" in c}
    a5t = [v for n, v in times.items() if n.startswith("a5-orbit-gdp-nh4-s")]
    a7t = [v for n, v in times.items() if n.startswith("a7-orbit-gdp-nh4-s")]

    exact_1m = [n for n in certified_conf
                if ev.get(n) and ev[n]["lengths"]["1048576"]["perm"]["hits"] == ev[n]["lengths"]["1048576"]["perm"]["positions"]]
    a7_faster, a7_pairs = 0, 0
    for s in SEEDS:
        n = f"a7-orbit-gdp-nh4-s{s}"
        codebook = load(a.regenerative / f"REGEN-a7-orbit-gdp-nh4-s{s}.json")
        if ev.get(n) and codebook:
            a7_pairs += 1
            a7_faster += ev[n]["lengths"]["1048576"]["perm"]["seconds"] < codebook["lengths"]["1048576"]["regen"]["seconds"]
    b99_cert = [n for n in b99 if ok(n)]
    b99_128 = sum((tail(ev.get(n), 128, "perm") or 0) >= .99 for n in b99_cert)
    b99_131k = sum((tail(ev.get(n), 131072, "perm") or 0) >= .99 for n in b99_cert)
    prod_cert = [n for n in prod if ok(n)]
    prod_low = sum((tail(ev.get(n), 131072, "perm") or 1) <= .50 for n in prod_cert)

    report = {
        "certified": {"confirmation": len(certified_conf), "beta1p99": len(b99_cert), "dense": sum(ok(n) for n in dense),
                      "historical_groups": sum(ok(n) for n in hist), "products": len(prod_cert)},
        "certificate_seconds": {"min": min(times.values()), "max": max(times.values()),
                                "median_a5": st.median(a5t) if a5t else None, "median_a7": st.median(a7t) if a7t else None},
        "confirmation_exact_at_1m": len(exact_1m), "a7_faster_than_codebook": f"{a7_faster}/{a7_pairs}",
        "beta1p99_exact_L128": f"{b99_128}/{len(b99_cert)}", "beta1p99_exact_L131072": f"{b99_131k}/{len(b99_cert)}",
        "products_below_half": f"{prod_low}/{len(prod_cert)}",
        "rows": {n: {"certified": ok(n), "rank": (cert[n] or {}).get("subspace_rank"),
                     "token_residual": ((cert[n] or {}).get("certificate") or {}).get("token_residual_max"),
                     "seconds_cpu": (cert[n] or {}).get("seconds_cpu"),
                     "perm": {L: tail(ev.get(n), L, "perm") for L in (128, 8192, 131072, 1048576)},
                     "plain": {L: tail(ev.get(n), L, "plain") for L in (128, 8192, 131072)},
                     "perm_seconds_1m": ((ev.get(n) or {}).get("lengths", {}).get("1048576", {}).get("perm") or {}).get("seconds")}
                 for n in cert},
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        if k != "rows":
            print(f"  {k}: {json.dumps(v) if not isinstance(v, str) else v}")


if __name__ == "__main__":
    main()
