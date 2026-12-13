"""Rerun the training and evaluation behind the included results, with the same seeds and settings."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PY = os.environ.get("TALLY_PYTHON", sys.executable)
ENV = {"ZOOLOGY_STRICT_DETERMINISM": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "2",
       "MKL_NUM_THREADS": "2"}
CONFIRMATION = [(t, s) for t in ("a5", "s5", "a6", "a7") for s in range(12311, 12316)]
LONG = "128:64,8192:64,131072:16,1048576:4"
DIST_PROD = re.compile(r"^(DIST|PROD|RESET|DFA|FORCED|RATE)-([a-z0-9]+)-(.+?)(-w(\d+)l(\d+))?(-e(\d+))?-s(\d+)\.log$")


def models():
    """(subdirectory, name, task, seed, arm, training command) for every training record under results/."""
    for sub in sorted(p for p in RESULTS.iterdir() if p.is_dir()):
        for p in sorted(sub.glob("PB-*.json")):
            d = json.loads(p.read_text())
            if d.get("status") != "completed":
                continue
            batch = d.get("batch") or int((d.get("regime") or {}).get("REGIME_BATCH") or 64)
            cmd = ["tools/iclr_pushback_run.py", "--arm", d["arm"], "--task", d["task"], "--seed", str(d["seed"]),
                   "--lr", d["lr"], "--lengths", ",".join(map(str, d["lengths"])), "--batch", str(batch)]
            yield sub.name, p.stem, d["task"], d["seed"], d["arm"], cmd, {}
        for p in sorted(sub.glob("*.log")):
            m = DIST_PROD.match(p.name)
            if m:
                kind, task, arm, _, width, layers, _, epochs, seed = m.groups()
                env = {"ARM": arm, "SAVE_CONFIG": "1", **({"D_MODEL": width, "N_LAYERS": layers} if width else {}),
                       **({"EPOCHS": epochs} if epochs else {})}
                tool = "tools/product_train.py" if kind == "PROD" else "tools/distract_train.py"
                yield sub.name, p.stem, task, int(seed), arm, [tool, task, seed, "1e-3", "128,2048"], env


def certified(path):
    return path.exists() and json.loads(path.read_text()).get("certified") is True


class Runner:
    def __init__(self, out, dry):
        self.out, self.dry = out, dry

    def __call__(self, cmd, log=None, env=None, cpu=False, skip_if=None):
        if skip_if is not None and skip_if.exists():
            return
        env = {**ENV, "ZOOLOGY_RESULTS_DIR": str(self.out), **(env or {})}
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        line = " ".join(f"{k}={v}" for k, v in (env.items() - ENV.items()) if k != "ZOOLOGY_RESULTS_DIR")
        print(f"{line} {' '.join(map(str, cmd))}".strip() + (f" > {log}" if log else ""), flush=True)
        if self.dry:
            return
        with open(log, "w") if log else open(os.devnull, "w") as fh:
            code = subprocess.run([PY, *map(str, cmd)], cwd=ROOT, env={**os.environ, **env},
                                  stdout=fh if log else None, stderr=subprocess.STDOUT if log else None).returncode
        if code:
            raise RuntimeError(f"command failed with exit {code}: {cmd}")


def wikitext(out, run):
    """WikiText-2 raw as bytes under OUT/wikitext2 (the language-model data, and the text of the natural-text task)."""
    data = out / "wikitext2"
    if not (data / "wikitext2-train.bytes").exists() or run.dry:
        data.mkdir(parents=True, exist_ok=True)
        run(["-c", "import sys; from datasets import load_dataset; ds = load_dataset('Salesforce/wikitext', "
             "'wikitext-2-raw-v1'); [open(f'{sys.argv[1]}/wikitext2-{s}.bytes', 'wb').write(''.join(ds[s]['text'])"
             ".encode()) for s in ('train', 'validation', 'test')]", data])
    os.environ.setdefault("TALLY_TEXT_BYTES", str(data / "wikitext2-train.bytes"))
    return data


def train(out, run):
    wikitext(out, run)
    for sub, name, task, seed, arm, cmd, env in models():
        (out / sub).mkdir(parents=True, exist_ok=True)
        if cmd[0] == "tools/iclr_pushback_run.py":
            run(cmd + ["--out-dir", out / sub], skip_if=out / sub / f"{name}.json")
        else:
            run(cmd, log=out / sub / f"{name}.log", env={**env, "SAVE_CKPT": str(out / sub / f"{name}.pt")},
                skip_if=out / sub / f"{name}.pt")


def evaluate(out, run):
    wikitext(out, run)
    pb = lambda t, arm, s: out / "pushback" / f"PB-{t}-{arm}-lr1e-3-s{s}.pt"
    for d in ("regenerative", "regeneration-controls", "regeneration-sensitivity", "permframe", "representation",
              "exact"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for t, s in CONFIRMATION:
        ck, n = pb(t, "orbit-gdp-nh4", s), f"{t}-orbit-gdp-nh4-s{s}"
        common = ["--checkpoint", ck, "--task", t, "--seed", s]
        run(["tools/regenerative_eval.py", *common, "--lengths", LONG, "--inner-segment", 131072, "--modes",
             "regen,plain,project", "--out", out / f"regenerative/REGEN-{n}.json"])
        for setting, flags in (("tau0.25", ["--tau", 0.25]), ("tau1.0", ["--tau", 1.0]),
                               ("rank0.01", ["--rank-floor", 0.01]), ("rank0.2", ["--rank-floor", 0.2]),
                               ("ex256", ["--codebook-examples", 256]), ("ex64", ["--codebook-examples", 64]),
                               ("freshwords", ["--codebook-seed", 99991])):
            run(["tools/regenerative_eval.py", *common, *flags, "--lengths", "128:16,131072:4", "--modes", "regen",
                 "--out", out / f"regeneration-sensitivity/SENS-{setting}-{n}.json"])
        run(["tools/representation_diagnostic.py", *common, "--out", out / f"representation/REPR-{n}.json"])
        for frame, cert, perm in (("simplex", "CERT", "PERM"), ("axis", "AXIS", "PERMAXIS")):
            c = out / f"permframe/{cert}-{n}.json"
            run(["tools/permframe_certify.py", *common, "--frame", frame, "--out", c], cpu=True)
            if certified(c) or run.dry:
                run(["tools/permframe_eval.py", *common, "--certificate", c, "--lengths", LONG, "--inner-segment",
                     131072, "--out", out / f"permframe/{perm}-{n}.json"])
        c = out / f"permframe/AXIS-{n}.json"
        if certified(c) or run.dry:
            run(["tools/exact_finetune.py", *common, "--certificate", c, "--steps", 400, "--batch", 32, "--lr", 1e-4,
                 "--frame-weight", 1.0, "--lengths", "128:64,8192:32,131072:8,1048576:2",
                 "--out", out / f"exact/EXACT-{t}-s{s}.json"])
    (out / "exact-from-scratch").mkdir(parents=True, exist_ok=True)
    for s in range(12311, 12316):
        for variant, flags in (("none", []), ("sccontinuous", ["--collapse-weight", 1.0, "--collapse-state", "continuous"]),
                               ("scexact", ["--collapse-weight", 1.0, "--collapse-state", "exact"])):
            run(["tools/exact_finetune.py", "--from-scratch", "--task", "a5", "--seed", s, "--steps", 4000, "--batch", 32,
                 "--lr", 1e-3, "--frame-weight", 1.0, "--rank", 4, *flags, "--lengths", "128:64,8192:32,131072:8,1048576:2",
                 "--out", out / f"exact-from-scratch/SCRATCH-a5-s{s}-{variant}.json"])
    for arm in ("orbit-gdp-nh4-b1p99", "orbit-gdp-nh4-dense"):
        for t, s in CONFIRMATION:
            ck, n = pb(t, arm, s), f"{t}-{arm}-s{s}"
            common = ["--checkpoint", ck, "--task", t, "--seed", s]
            run(["tools/regenerative_eval.py", *common, "--lengths", "128:64,8192:64,131072:16", "--modes",
                 "regen,plain,project", "--out", out / f"regeneration-controls/REGEN-{n}.json"])
            for frame, cert, perm in (("simplex", "CERT", "PERM"), ("axis", "AXIS", None)):
                c = out / f"permframe/{cert}-{n}.json"
                run(["tools/permframe_certify.py", *common, "--frame", frame, "--out", c], cpu=True)
                if perm and (certified(c) or run.dry):
                    run(["tools/permframe_eval.py", *common, "--certificate", c, "--lengths", LONG,
                         "--inner-segment", 131072, "--out", out / f"permframe/{perm}-{n}.json"])
    for sub, name, task, seed, arm, _, _ in models():
        if sub == "pushback" or sub == "scale" and "orbit" not in arm:
            continue
        d, common = out / sub, ["--checkpoint", out / sub / f"{name}.pt", "--task", task, "--seed", seed]
        if sub == "scale":
            for frame in ("simplex", "axis"):
                short = f"{task}-{arm}-s{seed}"
                c = d / f"CERT-{frame}-{short}.json"
                run(["tools/permframe_certify.py", *common, "--frame", frame, "--out", c], cpu=True)
                if certified(c) or run.dry:
                    run(["tools/permframe_eval.py", *common, "--certificate", c, "--lengths",
                         "128:32,8192:32,131072:8,1048576:2", "--out", d / f"PERM-{frame}-{short}.json"])
            continue
        run(["tools/regenerative_eval.py", *common, "--modes", "plain", "--lengths", "2048:64,8192:32,131072:8",
             "--out", d / f"PLAIN-{name}.json"])
        if "orbit" not in arm:
            continue
        c = d / f"CERT-{name}.json"
        run(["tools/permframe_certify.py", *common, "--frame", "axis", "--out", c], cpu=True)
        if certified(c) or run.dry:
            run(["tools/permframe_eval.py", *common, "--certificate", c, "--lengths",
                 "128:64,8192:32,131072:8,1048576:2", "--out", d / f"PERM-{name}.json"])
            run(["tools/transport_readout.py", *common, "--certificate", c, "--out", d / f"READ-{name}.json"], cpu=True)
    for sub, name, task, seed, arm, _, _ in models():
        if sub not in ("forgetting", "forgetting-limits"):
            continue
        d = out / sub
        cert = d / f"MONOID-{name}.json"
        run(["tools/state_monoid.py", "--checkpoint", d / f"{name}.pt", "--task", task, "--seed", seed,
             "--out", cert], cpu=True)
        if not run.dry and not (cert.exists() and json.loads(cert.read_text()).get("proved")):
            continue
        run(["tools/monoid_eval.py", "--certificate", cert, "--task", task, "--seed", seed,
             "--lengths", "128:64,8192:32,131072:8,1048576:2", "--out", d / f"EXEC-{name}.json"], cpu=True)
        run(["tools/regenerative_eval.py", "--checkpoint", d / f"{name}.pt", "--task", task, "--seed", seed,
             "--modes", "plain", "--lengths", "2048:64,8192:32,131072:8", "--out", d / f"PLAIN-{name}.json"])
    ck = out / "scale/PB-a8-orbit-gdp-nh4-lr1e-3-s12311.pt"
    for words in (1024, 4096, 16384):
        suffix = "" if words == 1024 else f"-w{words}"
        run(["tools/regenerative_eval.py", "--checkpoint", ck, "--task", "a8", "--seed", 12311, "--codebook-examples",
             words, "--max-codebook", 65536, "--lengths", "128:8" if words == 1024 else "128:8,131072:4", "--modes",
             "regen", "--out", out / f"scale/CODEBOOK-a8-s12311{suffix}.json"])


def proof(out, run):
    (out / "proof").mkdir(parents=True, exist_ok=True)
    found = {p.name: p for p in out.rglob("*.pt")}
    for row in (RESULTS / "proof/PROOF_LIST.tsv").read_text().splitlines():
        group, ck, cert, task, seed, protos = row.split("\t")
        ck, cert = found.get(Path(ck).name, Path(ck).name), next(out.rglob(Path(cert).name), Path(cert).name)
        run(["tools/prove_all_lengths.py", "--checkpoint", ck, "--certificate", cert, "--task", task, "--seed", seed,
             "--prototype-examples", protos, "--out", out / f"proof/PROOF-{group}-{Path(str(ck)).stem}.json"], cpu=True)
    wikitext(out, run)
    for p in sorted(RESULTS.glob("*/PROOF-*.json")):
        if p.parent.name == "proof":
            continue
        d = json.loads(p.read_text())
        ck = out / p.parent.name / d["checkpoint"]
        cert = out / p.parent.name / d["certificate"].replace("CERTA-", "CERT-")
        names = ["--prototype-names", "own"] if d.get("prototype_names") == "own" else []
        run(["tools/prove_all_lengths.py", "--checkpoint", ck, "--certificate", cert, "--task", d["task"], "--seed",
             d["seed"], "--prototype-examples", 1024, *names, "--out", out / p.parent.name / p.name],
            cpu=not names)


def lm(out, run):
    data = wikitext(out, run)
    (out / "language-and-seeds").mkdir(parents=True, exist_ok=True)
    (out / "language-diagnosis").mkdir(parents=True, exist_ok=True)
    for seed in (12311, 12312, 12313):
        for arm in ("gated-deltaproduct-nh4-ev1-h4", "orbit-gdp-nh4"):
            save = ["--save", out / f"language-diagnosis/LM-{arm}-s{seed}.pt"] if arm == "orbit-gdp-nh4" else []
            run(["tools/lm_check.py", "--data", data, "--seed", seed, *save,
                 "--out", out / f"language-and-seeds/LM-{arm}-s{seed}.json"], env={"ARM": arm})
            if save:
                run(["tools/lm_diagnose.py", "--checkpoint", save[1], "--data", data,
                     "--out", out / f"language-diagnosis/DIAG-LM-{arm}-s{seed}.json"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("train", "evaluate", "proof", "lm"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    a = ap.parse_args()
    runner = Runner(a.out.resolve(), a.dry_run)
    globals()[a.stage](a.out.resolve(), runner)
