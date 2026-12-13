"""Repeat product frame search without training or changing model parameters."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from verify import HERE, ROOT, audit, check, enumerate_maps, load, sha, task_names
from tools import permframe


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def searches():
    functions = []
    for name in ("original_search.py", "augmented_search.py"):
        scope = dict(permframe.__dict__)
        exec((HERE / "source" / name).read_text(), scope)
        functions.append(scope["find_axis_frame"])
    return functions


def exact_action(name):
    from zoology.data.word_problems import build_group
    identity, generators, _ = build_group(name)
    n = len(identity)
    basis = np.linalg.qr(np.column_stack([np.eye(n)[:, i] - np.eye(n)[:, -1]
                                         for i in range(n - 1)]))[0]
    actions = []
    for g in [identity] + list(generators):
        matrix = np.zeros((n, n))
        matrix[np.asarray(g), np.arange(n)] = 1
        actions.append(basis.T @ matrix @ basis)
    return np.asarray(actions)


def exact_product():
    actions = []
    for a in exact_action("a5"):
        matrix = np.eye(6)
        matrix[:4, :4] = a
        actions.append(matrix)
    angle = 2 * np.pi / 7
    matrix = np.eye(6)
    matrix[4:, 4:] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    actions.append(matrix)
    return np.asarray(actions)


def learned_action(seed):
    from zoology.config import ModelConfig
    from zoology.model import LanguageModel
    from tools.permframe_certify import layer0_token_operators
    stem = ROOT / "studies/rebuttal/results/reproductions" / f"a5xz7-orbit-gdp-nh4-sc-{seed}"
    checkpoint = torch.load(str(stem) + ".pt", map_location="cpu", weights_only=False)
    model = LanguageModel(ModelConfig(**checkpoint["config"]["model"])).to("cpu").eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    with torch.no_grad():
        _, operators, _ = layer0_token_operators(model, 4)
    with np.load(str(stem) + "-diagnostic.npz", allow_pickle=False) as data:
        basis = data["subspace"].astype(float)
    return np.einsum("ji,ajk,kl->ail", basis, operators.numpy(), basis)


def main(output):
    audit()
    original, augmented = searches()
    inputs = {"synthetic-exact": exact_product()}
    inputs.update({f"a5xz7-{seed}-raw": learned_action(seed)
                   for seed in (12311, 12312, 12313)})
    records = []
    for case in load(HERE / "cases.json"):
        name = case["name"]
        order = None
        if "base" in case:
            a = inputs[case["base"]]
            rng = np.random.default_rng(case["seed"])
            basis = np.linalg.qr(rng.normal(size=(a.shape[-1], a.shape[-1])))[0]
            order = rng.permutation(len(a))
            actions = np.einsum("ji,ajk,kl->ail", basis, a[order], basis)
        else:
            actions = inputs[name]
        with np.load(HERE / case["frame"], allow_pickle=False) as previous:
            assert np.allclose(actions, previous["actions"], rtol=1e-10, atol=1e-10), name
        old, old_info = original(torch.tensor(actions))
        new, new_info = augmented(torch.tensor(actions))
        assert old is None and new is not None, name
        maps, certificate = permframe.axis_maps(torch.tensor(actions), new)
        assert maps is not None, (name, certificate)
        permutations, signs = maps
        path = output / (name + ".npz")
        np.savez_compressed(path, frame=new.numpy(), actions=actions,
                            permutations=permutations.numpy(), signs=signs.numpy())
        record = {"name": name, "old_frame_found": False, "new_frame_found": True,
                  "old_search": old_info, "new_search": new_info,
                  "certificate": certificate, "structure_sha256": sha(path),
                  "token_order": None if order is None else order.tolist()}
        save(output / (name + ".json"), record)
        records.append(record)
    save(output / "frozen-structures.json", {r["name"]: sha(output / (r["name"] + ".json"))
                                             for r in records})
    for record in records:
        name = record["name"]
        path = output / (name + ".npz")
        assert sha(path) == record["structure_sha256"]
        with np.load(path, allow_pickle=False) as data:
            delta = enumerate_maps(data["permutations"], data["signs"])
        readout = task_names(delta, record["token_order"])
        result = check(delta, readout, 0, record["token_order"])
        assert result["proved"] and delta.shape == (4, 420), (name, result)
        record["task_check"] = result
        np.savez_compressed(output / (name + "-executor.npz"), delta=delta, readout=readout, start=0)
    regression = {}
    for name in ("a5", "s5"):
        actions = torch.tensor(exact_action(name))
        old, _ = original(actions)
        new, _ = augmented(actions)
        assert old is not None and torch.equal(old, new)
        regression[name] = "identical frame"
    result = {"records": records, "exact_group_regression": regression,
              "naming": "Task specification applied after all structures were frozen"}
    save(output / "summary.json", result)
    print(json.dumps({"cases": len(records), "all_proved": True, "output": str(output)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == HERE or HERE in output.parents:
        parser.error("Use an output directory outside the stored evidence")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("The output directory must be empty")
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        main(output)
