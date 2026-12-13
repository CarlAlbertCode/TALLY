"""Every number and table in the paper, from results/."""
import argparse
import glob
import json
import re
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--results", type=pathlib.Path, default=ROOT / "results")
ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("paper-numbers"))
ap.add_argument("--history", type=pathlib.Path, default=ROOT / "history" / "results")
args = ap.parse_args()
R, OUT, HIST = args.results, args.out, args.history
OUT.mkdir(parents=True, exist_ok=True)
macros = {}


def num(name, value):
    macros[name] = value


def load(p):
    return json.loads((R / p).read_text())


def comma(n):
    return f"{n:,}".replace(",", "{,}")


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


GROUPS = {"a5": ("A_5", 60), "s5": ("S_5", 120), "a6": ("A_6", 360), "a7": ("A_7", 2520)}

pb = load("pushback/pushback-summary.json")
arms = pb["arms"]
orbit, base = arms["orbit-gdp-nh4"], arms["gated-deltaproduct-nh4-ev1-h4"]
num("PooledBase", f3(base["pooled_L2048_median"]))
num("PooledOrbit", f3(orbit["pooled_L2048_median"]))
params = {t: (orbit["per_task"][t]["parameters"], base["per_task"][t]["parameters"]) for t in GROUPS}
extra = {o - b for o, b in params.values()}
assert len(extra) == 1, extra
num("TransportParams", comma(extra.pop()))
num("TransportParamPct", f"{100 * (params['a5'][0] - params['a5'][1]) / params['a5'][1]:.1f}")
pairs = pb["paired_vs_orbit"]["gated-deltaproduct-nh4-ev1-h4"]
num("PairsWon", f"{pairs['orbit_wins']}/{pairs['pairs']}")
rows = []
for t, (tex, order) in GROUPS.items():
    o, b = orbit["per_task"][t], base["per_task"][t]
    rows.append(f"${tex}$ & {comma(order)} & {f3(b['L2048_median'])} & \\textbf{{{f3(o['L2048_median'])}}} & "
                f"{f3(o['L8192_median'])} \\\\")
ctrl = [("orbit-gdp-nh4-b1p99", r"$\beta=1.99$ (not orthogonal)"),
        ("orbit-gdp-nh4-dense", r"dense $8\times 8$ transport"),
        ("orbit-gdp-nh4-1refl", r"one reflection"),
        ("lstm-h80", r"LSTM (matched)")]
def cohort(summary):
    return "$" + ",".join(GROUPS[t][0] for t in GROUPS if t in summary["per_task"]) + "$"


crow = [f"{name} & {cohort(arms[a])} & {arms[a]['fit_L128_total']}/{arms[a]['n']} & {f3(arms[a]['pooled_L2048_median'])} \\\\" for a, name in ctrl]
(OUT / "tab_transport.tex").write_text(
    '\\begin{tabular}{@{}lrccc@{}}\n\\toprule\ntask & $|G|$ & DeltaProduct & \\textbf{+ transport} & \\shortstack{+ transport\\\\$64\\times$} \\\\\n'
    "\\midrule\n" + "\n".join(rows) + "\n\\midrule\npooled & & " + f3(base["pooled_L2048_median"]) + " & \\textbf{"
    + f3(orbit["pooled_L2048_median"]) + "} & \\\\\n\\bottomrule\n\\end{tabular}\n")
(OUT / "tab_controls.tex").write_text(
    '\\begin{tabular}{@{}llcc@{}}\n\\toprule\ncontrol & tasks & fits & $16\\times$ \\\\\n\\midrule\n'
    f"transport ($\\beta=2$) & {cohort(orbit)} & {orbit['fit_L128_total']}/{orbit['n']} & \\textbf{{{f3(orbit['pooled_L2048_median'])}}} \\\\\n"
    + "\n".join(crow) + "\n\\bottomrule\n\\end{tabular}\n")
num("BOnePointNineNine", f3(arms["orbit-gdp-nh4-b1p99"]["pooled_L2048_median"]))


reps = [json.loads(pathlib.Path(p).read_text()) for p in sorted(glob.glob(str(R / "representation/REPR-*-orbit-gdp-nh4-s*.json")))]
reps = [r for r in reps if r["task"] in GROUPS]
iso = sum("ISOMORPHIC" in r["verdict"] for r in reps)
std = sum(r["character_max_deviation_standard"] < 0.1 for r in reps)
num("ReprIso", f"{iso}/{len(reps)}")
num("ReprStandard", f"{std}/{len(reps)}")
rg = load("regenerative/regenerative-summary.json")
assert rg["cells"] == 20
num("RegenCertified", f"{rg['certified']}/{rg['cells']}")
num("RegenExact", f"{rg['regen_1m_at_least_99']}/{rg['cells']}")
num("PlainMedian", f4(rg["plain_131k_median"]))
hits = pos = 0
for p in glob.glob(str(R / "regenerative/REGEN-*.json")):
    L = json.loads(pathlib.Path(p).read_text())["lengths"]["1048576"]["regen"]
    hits, pos = hits + L["hits"], pos + L["positions"]
num("RegenHits", comma(hits))
num("RegenPositions", comma(pos))
grow = []
for t, (tex, order) in GROUPS.items():
    rr = [r for r in rg["rows"] if r["task"] == t]
    ranks = sorted({r["subspace_ranks"][0] for r in rr})
    ratio = max(r["closure_over_margin"][0] for r in rr)
    grow.append(f"${tex}$ & {len(rr)}/{len(rr)} & {comma(order)} & {'--'.join(map(str, (ranks[0], ranks[-1]))) if len(ranks) > 1 else ranks[0]} "
                f"& {ratio:.3f} & {st.median(r['last64']['131072']['plain'] for r in rr):.3f} & "
                f"\\textbf{{{min(r['last64']['1048576']['regen'] for r in rr):.3f}}} \\\\")
(OUT / "tab_regeneration.tex").write_text(
    '\\begin{tabular}{@{}lcrcccc@{}}\n\\toprule\nGroup & certified & \\shortstack{codebook\\\\size} & rank & \\shortstack{closure /\\\\margin (max)} & \\shortstack{unaltered\\\\$1024\\times$} '
    '& \\shortstack{\\textbf{snapped}\\\\\\textbf{$8192\\times$ (min)}} \\\\\n\\midrule\n' + "\n".join(grow) + "\n\\bottomrule\n\\end{tabular}\n")


pf = load("permframe/permframe-summary.json")
axis = [json.loads(pathlib.Path(p).read_text()) for p in glob.glob(str(R / "permframe/AXIS-*-orbit-gdp-nh4-s*.json"))]
num("FrameCertified", f"{sum(a['certified'] for a in axis)}/{len(axis)}")
num("FrameSecLo", f"{min(a['seconds_cpu'] for a in axis):.1f}")
num("FrameSecHi", f"{max(a['seconds_cpu'] for a in axis):.1f}")
execs = [json.loads(pathlib.Path(p).read_text()) for p in glob.glob(str(R / "permframe/PERMAXIS-*-orbit-gdp-nh4-s*.json"))]
counts = [(v["perm"]["positions"] - v["perm"]["hits"], v["perm"]["positions"]) for e in execs for v in e["lengths"].values()]
num("FrameExecWrong", f"{sum(w for w, _ in counts)}")
num("FrameExecPositions", f"{sum(n for _, n in counts):,}".replace(",", "{,}"))
num("FrameExecWrongModels", f"{sum(any(v['perm']['hits'] < v['perm']['positions'] for v in e['lengths'].values()) for e in execs)}")
num("BetaFrameCertified", f"{pf['certified']['beta1p99']}/20")
num("SimplexFrameCertified", f"{pf['certified']['confirmation']}/20")
beta = [json.loads(pathlib.Path(p).read_text()) for p in glob.glob(str(R / "permframe/PERM-*-orbit-gdp-nh4-b1p99-s*.json"))]
beta = [(v["perm"]["positions"] - v["perm"]["hits"], v["perm"]["positions"]) for e in beta for v in e["lengths"].values()]
num("BetaFrameExecWrong", str(sum(w for w, _ in beta)))
num("BetaFrameExecPositions", comma(sum(n for _, n in beta)))
ex = [json.loads(pathlib.Path(p).read_text()) for p in glob.glob(str(R / "exact/EXACT-*-s*.json"))]
ex = [e for e in ex if not e.get("from_scratch")]
num("ExactCount", f"{sum(e['fine_tuned']['1048576']['tail64'] >= .99 for e in ex)}/{len(ex)}")
num("ExactSecLo", f"{min(e['fine_tune_seconds'] for e in ex):.0f}")
num("ExactSecHi", f"{max(e['fine_tune_seconds'] for e in ex):.0f}")
scale = [json.loads(pathlib.Path(p).read_text()) for p in sorted(glob.glob(str(R / "scale/CERT-axis-*.json")))]
num("ScaleSecLo", f"{min(c['seconds_cpu'] for c in scale):.1f}")
num("ScaleSecHi", f"{max(c['seconds_cpu'] for c in scale):.1f}")


ORDER = {"a5d200": 60, "s5d200": 120, "a5xa5": 3600, "a5xz7": 420, "a5": 60, "s5": 120, "a6": 360, "a7": 2520, "a7d200": 2520}
NREL = {"a5d200": 3, "s5d200": 4}
runs = {}
for d in ("state-collapse", "state-collapse-confirmation", "language-and-seeds"):
    for log in (R / d).glob("*-orbit-gdp-nh4-sc-*.log"):
        n = log.stem
        if n.split("-")[0] not in ("DIST", "PROD", "PB"):
            continue
        task = n.split("-")[1]
        text = log.read_text()
        import re
        m = re.search(r"^  L128\b.*?last-64 ([\d.]+)", text, re.M)
        fit = m is not None and float(m.group(1)) >= .99
        ok = False
        c = R / d / f"CERT-{n}.json"
        if c.exists():
            c = json.loads(c.read_text())
            ok = bool(c.get("certified")) and c.get("certified_states") == ORDER[task]
            if ok and task in NREL:
                P, S = c["token_permutations"], c["token_signs"]
                I = list(range(len(P[0])))
                ok = all(P[k] == I and all(x > 0 for x in S[k]) for k in range(NREL[task], len(P)))
        runs[(d, n)] = (task, fit, fit and ok)
pool = {}
for task, fit, ok in runs.values():
    a = pool.setdefault(task, [0, 0, 0])
    a[0] += 1; a[1] += fit; a[2] += ok
num("ProdCarried", f"{pool['a5xa5'][2]}/{pool['a5xa5'][0]}")
num("DistCarried", f"{pool['a5d200'][2] + pool['s5d200'][2]}/{pool['a5d200'][0] + pool['s5d200'][0]}")
num("DistCarriedAFive", f"{pool['a5d200'][2]}/{pool['a5d200'][0]}")
num("DistCarriedSFive", f"{pool['s5d200'][2]}/{pool['s5d200'][0]}")
num("AFiveZSevenCarried", f"{pool['a5xz7'][2]}/{pool['a5xz7'][0]}")
labels = {"a5": "$A_5$", "s5": "$S_5$", "a6": "$A_6$", "a7": "$A_7$", "a5xa5": "$A_5\\times A_5$",
          "a5xz7": "$A_5\\times\\mathbb{Z}_7$", "a5d200": "$A_5$ + 200 distractors", "s5d200": "$S_5$ + 200 distractors",
          "a7d200": "$A_7$ + 200 distractors"}
standard = {"a5xa5": "60 states (0/3 at width 8 and 16)", "a5xz7": "60 states", "a5d200": "0/5 (identity init 0/5)",
            "s5d200": "--", "a7d200": "0/5", "a5": "20/20 pooled", "s5": "", "a6": "", "a7": ""}
srow = [f"{labels[t]} & {comma(ORDER[t])} & {a[1]}/{a[0]} & \\textbf{{{a[2]}/{a[0]}}} \\\\" for t, a in
        sorted(pool.items(), key=lambda kv: list(labels).index(kv[0]))]
(OUT / "tab_collapse.tex").write_text(
    '\\begin{tabular}{@{}lrcc@{}}\n\\toprule\ntask & $|G|$ & fits at 128 & \\shortstack{\\textbf{certified with}\\\\\\textbf{$|G|$ states}} \\\\\n\\midrule\n'
    + "\n".join(srow) + "\n\\bottomrule\n\\end{tabular}\n")


rd_hits = rd_pos = rd_n = 0
for d in ("state-collapse", "state-collapse-confirmation", "language-and-seeds"):
    for p in (R / d).glob("READ-*-orbit-gdp-nh4-sc-*.json"):
        L = json.loads(p.read_text())["lengths"]
        rd_n += 1
        for k in ("131072", "1048576"):
            rd_hits += L[k]["hits"]; rd_pos += L[k]["positions"]
num("ReadoutN", str(rd_n))
num("ReadoutHits", comma(rd_hits))
num("ReadoutPositions", comma(rd_pos))
proofs = {}
for p in (R / "proof").glob("PROOF-*.json"):
    g = next(x for x in ("state-collapse", "self-supervised", "confirmation", "scale", "control") if p.name.startswith(f"PROOF-{x}-"))
    proofs.setdefault(g, []).append(json.loads(p.read_text()))
main = [r for g in ("state-collapse", "self-supervised", "confirmation", "scale") for r in proofs[g]]
num("ProvedN", str(sum(r["proved"] for r in main)))
num("ProvedOf", str(len(main)))
num("ProvedTransitions", comma(sum(r["transitions_checked"] for r in main if r["proved"])))
num("ProvedStates", comma(sum(r["reachable_states"] for r in main if r["proved"])))
num("ControlsRefused", f"{sum(not r['proved'] for r in proofs['control'])}/{len(proofs['control'])}")
prow = []
names = {"confirmation": "standard training (confirmation)", "state-collapse": "state collapse",
         "self-supervised": "prediction-based collapse", "scale": "$A_8$, $S_8$ (standard training)",
         "control": "controls: wrong state count"}
for g in ("confirmation", "state-collapse", "self-supervised", "scale", "control"):
    rs = proofs[g]
    states = sorted({r["reachable_states"] for r in rs})
    span = comma(states[0]) if states[0] == states[-1] else f"{comma(states[0])}--{comma(states[-1])}"
    prow.append(f"{names[g]} & {len(rs)} & {span} & {comma(sum(r['transitions_checked'] for r in rs))} & "
                f"\\textbf{{{sum(r['proved'] for r in rs)}/{len(rs)}}} \\\\")
(OUT / "tab_proof.tex").write_text(
    '\\begin{tabular}{@{}L{0.38\\linewidth}crrc@{}}\n\\toprule\ncheckpoints & $n$ & \\shortstack{reachable\\\\states} & \\shortstack{transitions\\\\checked} & \\textbf{proved} \\\\\n'
    "\\midrule\n" + "\n".join(prow) + "\n\\bottomrule\n\\end{tabular}\n")
num("ProofMarginMin", f"{min(r['smallest_readout_margin'] for r in main if r['proved']):.3f}")


fd = load("iclr_figures/state-collapse-data.json")["a5d200"]
sc = fd["state collapse"]
worst = max(r["max"] for r in sc)
exp = int(f"{worst:.0e}".split("e")[1])
num("CollapseDistWorst", f"{worst / 10 ** exp:.0f}\\times 10^{{{exp}}}")
num("CollapseDistN", f"{sum(r['max'] < 1e-3 for r in sc)}/{len(sc)}")
num("CollapseRankThreeCertified", f"{sum(r['carried'] for r in sc if r['rank'] == 3)}/{sum(r['rank'] == 3 for r in sc)}")
num("CollapseRankFourCertified", f"{sum(r['carried'] for r in sc if r['rank'] == 4)}/{sum(r['rank'] == 4 for r in sc)}")
others = [r["max"] for k in ("standard", "quiet start") for r in fd[k] if r["rank"] > 1]
num("OthersDistWorstMin", f"{min(others):.1f}")


ctrl_u131 = []
for p in (R / "privileged-supervision").glob("PLAIN-*-gated-deltaproduct-nh4-ev1-h4-sc-*.json"):
    ctrl_u131.append(json.loads(p.read_text())["lengths"]["131072"]["plain"]["tail64"])
num("ControlMaxAtOneThirtyOneK", f"{max(ctrl_u131):.3f}")
lm = {a: [json.loads(p.read_text()) for p in (R / "language-and-seeds").glob(f"LM-{a}-s*.json")]
      for a in ("gated-deltaproduct-nh4-ev1-h4", "orbit-gdp-nh4")}
mb = lambda a, k: st.mean(r[k] for r in lm[a])
num("LMValBase", f4(mb("gated-deltaproduct-nh4-ev1-h4", "val_bpb")))
num("LMValOrbit", f4(mb("orbit-gdp-nh4", "val_bpb")))
num("LMTestBase", f4(mb("gated-deltaproduct-nh4-ev1-h4", "test_bpb")))
num("LMTestOrbit", f4(mb("orbit-gdp-nh4", "test_bpb")))
num("LMSlowdown", f"{mb('orbit-gdp-nh4', 'train_seconds') / mb('gated-deltaproduct-nh4-ev1-h4', 'train_seconds'):.1f}")
num("LMParams", comma(lm["orbit-gdp-nh4"][0]["parameters"]))
diag = [json.loads(p.read_text()) for p in sorted((R / "language-diagnosis").glob("DIAG-*.json"))]
off = [d["val_bpb_transport_off"] - d["val_bpb"] for d in diag]
num("LMOffLo", f"{min(off):.3f}")
num("LMOffHi", f"{max(off):.3f}")
share = [c["read_over_hidden"] for d in diag for c in d["contribution"]]
num("LMReadLo", f"{100 * min(share):.0f}")
num("LMReadHi", f"{100 * max(share):.0f}")
eig = [e for d in diag for c in d["contribution"] for e in c["state_eigenvalues"]]
num("LMEigLo", f"{min(eig):.2f}")
num("LMEigHi", f"{max(eig):.2f}")
num("LMNearIdentity", str(sum(d["layer0_operators"]["near_identity_under_0.1"] for d in diag)))


def carried(d, n):
    """Fitted, certified with |G| states, and (distractor tasks) every distractor the identity."""
    task = n.split("-")[1]
    order, nrel = {"a5d200": 60, "a5t256": 60, "a5xa5": 3600}[task], {"a5d200": 3, "a5t256": 3}.get(task)
    m = re.search(r"^  L128\b.*?last-64 ([\d.]+)", (d / f"{n}.log").read_text(), re.M)
    path = d / f"CERTA-{n}.json" if (d / f"CERTA-{n}.json").exists() else d / f"CERT-{n}.json"
    if not (m and float(m.group(1)) >= .99 and path.exists()):
        return False
    c = json.loads(path.read_text())
    if not (c.get("certified") and c.get("certified_states") == order):
        return False
    if nrel:
        P, S = c["token_permutations"], c["token_signs"]
        symbols = c.get("alphabet", list(range(len(P))))[nrel:]
        return all(P[k] == list(range(len(P[0]))) and min(S[k]) > 0 for k in symbols)
    return True


def rate(d, pattern):
    """Carried over the runs whose name matches the regular expression exactly."""
    names = sorted(p.stem for p in d.glob("*.log") if re.fullmatch(pattern, p.stem))
    return f"{sum(carried(d, n) for n in names)}/{len(names)}"


G = R / "self-supervised-gated"
num("GatedConfProd", rate(G, r"PROD-a5xa5-orbit-gdp-nh4-ssc-conf-s\d+"))
num("GatedLateProd", rate(G, r"PROD-a5xa5-orbit-gdp-nh4-ssc-late-s\d+"))
num("GatedConfDist", rate(G, r"DIST-a5d200-orbit-gdp-nh4-ssc-conf-s\d+"))
num("GatedLateDist", rate(G, r"DIST-a5d200-orbit-gdp-nh4-ssc-late-s\d+"))
own = [json.loads(p.read_text()) for p in G.glob("PROOF-own-*.json")]
num("GatedProved", f"{sum(r['proved'] for r in own)}/{len(own)}")
num("GatedMarginMin", f"{min(r['smallest_readout_margin'] for r in own):.2f}")
TS = R / "natural-text-and-scale"
num("TextCarried", rate(TS, r"DIST-a5t256-orbit-gdp-nh4-sc-s\d+"))
num("TextBaseline", rate(TS, r"DIST-a5t256-orbit-gdp-nh4-s\d+"))
text_alphabet = json.loads(next(TS.glob("CERT*-DIST-a5t256-*sc-s12313.json")).read_text())["alphabet_size"]
num("TextSymbols", str(text_alphabet - 3))
num("WideCarried", rate(TS, r"DIST-a5d200-orbit-gdp-nh4-sc-w256l4-s\d+"))
num("WideBaseline", rate(TS, r"DIST-a5d200-orbit-gdp-nh4-w256l4-s\d+"))
proofs = [json.loads(p.read_text()) for p in TS.glob("PROOF-*.json")]
num("TextScaleProved", f"{sum(r['proved'] for r in proofs)}/{len(proofs)}")
reads = [json.loads(p.read_text())["lengths"] for d in (G, TS) for p in d.glob("READ-*.json")]
num("NewReadoutN", str(len(reads)))
num("NewReadoutWrong", str(sum(v["positions"] - v["hits"] for L in reads for v in L.values())))
num("NewReadoutPositions", comma(sum(v["positions"] for L in reads for v in L.values())))
X = R / "exact-from-scratch"
scratch = lambda kind: [json.loads((X / f"SCRATCH-a5-s{s}-{kind}.json").read_text())["certified_states_after"]
                        for s in range(12311, 12316)]
states = scratch("none")
num("ScratchStates", ", ".join(map(str, states[:-1])) + f" and {states[-1]}")
collapsed = scratch("sccontinuous") + scratch("scexact")
num("ScratchCollapseLo", str(min(collapsed)))
num("ScratchCollapseHi", str(max(collapsed)))


F = R / "forgetting"
forget = {}
for p in sorted(F.glob("MONOID-RESET-*.json")):
    d = json.loads(p.read_text())
    task, arm_seed = p.stem.replace("MONOID-RESET-", "").split("-", 1)
    arm = arm_seed.rsplit("-s", 1)[0]
    forget.setdefault((task, arm), []).append(d)
collapse = [(t, a) for t, a in forget if a.endswith("-sc")]
gated = [(t, a) for t, a in forget if a in ("orbit-gdp-nh4-reset", "orbit-gdp-nh4-set4")]
control = [(t, a) for t, a in forget if a == "orbit-gdp-nh4"]
score = lambda keys: (sum(bool(d.get("proved")) for k in keys for d in forget[k]),
                      sum(len(forget[k]) for k in keys))
num("ForgetProvedCollapse", "%d/%d" % score(collapse))
num("ForgetProvedGated", "%d/%d" % score(gated))
num("ForgetProvedControl", "%d/%d" % score(control))
proved = [d for k in forget for d in forget[k] if d.get("proved")]
num("ForgetMarginLo", f"{min(d['margin'] for d in proved):.2f}")
num("ForgetEpsilonHi", f"{max(d['epsilon'] for d in proved):.3f}")
num("ForgetStates", ", ".join(str(s) for s in sorted({d["states"] for d in proved})))
runs = [json.loads(p.read_text())["lengths"] for p in F.glob("EXEC-RESET-*.json")]
num("ForgetExecWrong", str(sum(v["positions"] - v["hits"] for L in runs for v in L.values())))
num("ForgetExecPositions", comma(sum(v["positions"] for L in runs for v in L.values())))
plain = [json.loads(p.read_text())["lengths"] for p in F.glob("PLAIN-RESET-*.json")]
num("ForgetPlainHi", f"{max(L['2048']['plain']['tail64'] for L in plain):.2f}")
num("ForgetPlainLongHi", f"{max(L['131072']['plain']['tail64'] for L in plain):.2f}")
num("ForgetPlainN", str(len(plain)))
order = {"a5r1": ("$A_5$, resets at 1\\%", 60), "s5r1": ("$S_5$, resets at 1\\%", 120),
         "a6r1": ("$A_6$, resets at 1\\%", 360), "a5ff": ("$A_5$, flip-flop", 60)}
label = {"orbit-gdp-nh4-reset-sc": "reset gate + collapse", "orbit-gdp-nh4-reset": "reset gate",
         "orbit-gdp-nh4-set4-sc": "set-4 gate + collapse", "orbit-gdp-nh4-set4": "set-4 gate",
         "orbit-gdp-nh4": "no gate (control)"}
rows = []
for task in ("a5r1", "s5r1", "a6r1", "a5ff"):
    for arm in ("orbit-gdp-nh4-reset-sc", "orbit-gdp-nh4-set4-sc", "orbit-gdp-nh4-reset", "orbit-gdp-nh4-set4",
                "orbit-gdp-nh4"):
        ds = forget.get((task, arm))
        if not ds:
            continue
        states = sorted({d["states"] for d in ds})
        rows.append(f"{order[task][0]} & {label[arm]} & {comma(order[task][1])} & "
                    f"{states[0] if len(states) == 1 else f'{min(states)}--{max(states)}'} & "
                    f"\\textbf{{{sum(bool(d.get('proved')) for d in ds)}/{len(ds)}}} \\\\")
(OUT / "tab_forget.tex").write_text(
    '\\begin{tabular}{@{}L{0.23\\linewidth}L{0.27\\linewidth}rcc@{}}\n\\toprule\ntask & transport & $|G|$ & \\shortstack{certified\\\\states} & \\textbf{proved} \\\\\n'
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

minutes = [json.loads(pathlib.Path(p).read_text())["elapsed_seconds"] / 60
           for p in glob.glob(str(R / "pushback/PB-*-orbit-gdp-nh4-lr1e-3-s*.json"))]
num("TrainMinLo", f"{min(minutes):.0f}")
num("TrainMinHi", f"{max(minutes):.0f}")


limits = [json.loads(p.read_text()) for p in sorted((R / "forgetting-limits").glob("MONOID-*.json"))]
num("ForgetLimitRuns", str(len(limits)))
num("ForgetLimitProved", str(sum(bool(d.get("proved")) for d in limits)))
num("ForgetLimitClusterLo", str(min(d["states"] for d in limits)))
num("ForgetLimitClusterHi", str(max(d["states"] for d in limits)))
num("ForgetLimitTasks", str(len({d["task"] for d in limits})))
num("ForgetLimitArms", str(len({p.stem.split("-orbit")[-1].rsplit("-s", 1)[0] for p in
                                (R / "forgetting-limits").glob("MONOID-*.json") if "-orbit" in p.stem})))


# Matched internal and black box extraction comparison on earlier checkpoints.
bb_dir = R / "black_box_comparison"
bb_frozen = [json.loads(p.read_text()) for p in sorted(bb_dir.glob("COMPARE-*-orbit-gdp-s*.json"))
             if not p.name.startswith("COMPARE-R")]
bb_r2 = [json.loads(p.read_text()) for p in sorted(bb_dir.glob("COMPARE-R2-*-orbit-gdp-s*.json"))]
assert len(bb_frozen) == len(bb_r2) == 9


def bb_selected(record, arm):
    result = record["arms"].get(arm, {})
    structure = result.get("structure", {})
    return (result.get("status") == "ok" and result.get("K") == record["order"]
            and structure.get("bijective") is True and structure.get("transitions_correct") == 1.0
            and structure.get("start_correct") is True)


def bb_exact_in_grid(record, arm):
    for candidate in record["arms"].get(arm, {}).get("candidates", []):
        structure = candidate.get("structure", {})
        if (candidate.get("K") == record["order"] and structure.get("bijective") is True
                and structure.get("transitions_correct") == 1.0):
            return True
    return False


bb_controls = [r for r in bb_frozen if r["group"] in {"a5", "a6"}]
bb_a7 = [r for r in bb_frozen if r["group"] == "a7"]
bb_r2_controls = [r for r in bb_r2 if r["group"] in {"a5", "a6"}]
bb_r2_a7 = [r for r in bb_r2 if r["group"] == "a7"]
assert len(bb_controls) == len(bb_r2_controls) == 6 and len(bb_a7) == len(bb_r2_a7) == 3

bb_rows = [
    ("operator geometry", bb_frozen, "internal_relative", bb_a7, "internal_relative", None),
    (r"faithful WL$^\ast$ style", bb_frozen, "faithful_relative", bb_a7, "faithful_relative", "faithful_relative"),
    ("tolerant black box", bb_r2, "robust_wide_relative", bb_r2_a7,
     "robust_wide_relative", "robust_wide_relative"),
]
table_rows = []
for label, records, control_arm, a7_records, a7_arm, grid_arm in bb_rows:
    controls = [r for r in records if r["group"] in {"a5", "a6"}]
    control_hits = sum(bb_selected(r, control_arm) for r in controls)
    selected_hits = sum(bb_selected(r, a7_arm) for r in a7_records)
    grid_hits = selected_hits if grid_arm is None else sum(bb_exact_in_grid(r, grid_arm) for r in a7_records)
    queries = [r["arms"][control_arm]["tokens"] for r in controls]
    queries += [r["arms"][a7_arm]["tokens"] for r in a7_records]
    qrange = f"{min(queries) / 1e6:.2f}--{max(queries) / 1e6:.2f}M"
    if label == "operator geometry":
        qrange += " + weights"
    no_errors = sum(r['arms'][a7_arm].get('131072', {}).get('errors') == 0 for r in a7_records)
    table_rows.append(f"{label} & {control_hits}/6 & {selected_hits}/3 & {grid_hits}/3 & {no_errors}/3 & {qrange} \\\\")

num("BBInternalASeven", str(sum(bb_selected(r, "internal_relative") for r in bb_a7)))
num("BBFaithfulASeven", str(sum(bb_selected(r, "faithful_relative") for r in bb_a7)))
num("BBWideSelectedASeven", str(sum(bb_selected(r, "robust_wide_relative") for r in bb_r2_a7)))
num("BBWideGridASeven", str(sum(bb_exact_in_grid(r, "robust_wide_relative") for r in bb_r2_a7)))
(OUT / "tab_blackbox.tex").write_text(
    '\\begin{tabular}{@{}L{0.20\\linewidth}ccccL{0.24\\linewidth}@{}}\n\\toprule\nmethod & \\shortstack{$A_5/A_6$\\\\structure} & \\shortstack{$A_7$\\\\structure} & \\shortstack{$A_7$\\\\grid} & \\shortstack{$A_7$\\\\zero errors} & query tokens \\\\\n'
    "\\midrule\n" + "\n".join(table_rows) + "\n\\bottomrule\n\\end{tabular}\n")


tails, arm = {}, None
for line in (HIST / "finite-horizon/unbounded.log").read_text().splitlines():
    m = re.match(r"=== UNB \S+ (\S+) s\d+ ===", line)
    if m:
        arm = m.group(1)
        continue
    m = re.match(r"\s+L(\d+)\s+\(\s*\d+x\)\s+acc [0-9.]+\s+last-64 ([0-9.]+)", line)
    if m:
        tails.setdefault((arm, int(m.group(1))), []).append(float(m.group(2)))
span = lambda v: f"{min(v):.2f}--{max(v):.2f}"
num("HistHorizonTwoK", span(tails[("orbit-gdp", 2048)]))
num("HistHorizonThirtyTwoK", span(tails[("orbit-gdp", 32768)]))
num("HistHorizonOneM", f"{max(tails[('orbit-gdp', 1048576)]):.2f}")
num("HistBaseFiveTwelve", span(tails[("gated-deltaproduct-nh2-ev1-h4", 512)]))
rep = [json.loads(p.read_text()) for p in sorted((HIST / "repair").glob("SCALE-*.json"))]
ok = [d for d in rep if d.get("K")]
num("HistExtracted", f"{len(ok)}/{len(rep)}")
num("HistRepaired", f"{sum(d['A131072'][1] >= .99 for d in ok)}/{len(ok)}")
num("HistDefectLo", f"{min(d['hom_defect_learned'] for d in ok):.2f}")
num("HistDefectHi", f"{max(d['hom_defect_learned'] for d in ok):.2f}")
num("HistDefectMedian", f"{st.median(d['hom_defect_learned'] for d in ok):.2f}")
num("HistRepairOrigMax", f"{max(d['O131072'][1] for d in rep):.2f}")
pb = lambda a: json.loads((HIST / f"crystal-and-consistent/PB-a5-{a}-lr1e-3-s12311.json").read_text())
crystal = [pb(a) for a in ("crystal0-gdp-nh4", "crystal-gdp-nh4")]
num("HistCrystalSnapped", " and ".join(f"{c['evaluation_snapped']['128']['tail64']:.3f}" for c in crystal))
errors = [max(v["max_crystal_error"] for v in c["evaluation_snapped"].values()) for c in crystal]
num("HistCrystalError", f"{min(errors):.2f}--{max(errors):.2f}")
consistent = pb("consistent0-gdp-nh4")
pilot = json.loads((HIST / "restoration/restoration-summary.json").read_text())["pilot"]
num("HistConsistentThirtyTwoK", f"{consistent['evaluation_unsnapped_long']['32768']['tail64']:.2f}")
num("HistOrbitThirtyTwoK", f"{pilot['PB-a5-orbit-gdp-nh4-lr1e-3-s12311']['unrestored']['32768']:.2f}")
hd = consistent["horizon_diagnostic"]
num("HistDevEarly", f"{hd['deviation_L128_mean']:.3f}")
num("HistDevLate", f"{hd['deviation_1024_2048_mean']:.3f}")
num("HistDevMargin", f"{hd['margin_half_min_centre_distance']:.3f}")
num("HistRestorePilot", f"{sum(all(v == 1.0 for v in r['restored'].values()) for r in pilot.values())}/{len(pilot)}")
conf = [json.loads(p.read_text()) for p in (HIST / "restoration").glob("RESTORE-CONF-*.json")]
restored = [v["restored"] for c in conf for v in c["lengths"].values()]
num("HistRestoreModels", str(len(conf)))
num("HistRestoreWrong", str(sum(v["positions"] - v["hits"] for v in restored)))
num("HistRestorePositions", comma(sum(v["positions"] for v in restored)))

(OUT / "numbers.tex").write_text("% generated by make_numbers.py from the result JSON -- do not edit\n" +
                                 "".join(f"\\newcommand{{\\N{k}}}{{{v}}}\n" for k, v in macros.items()))
for k, v in macros.items():
    print(f"{k:28s} {v}")
