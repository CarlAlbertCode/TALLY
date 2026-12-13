"""Build the product frame table from the recorded checks."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path,
                    default=HERE.parents[1] / "paper/generated/tab_frame_diagnostic.tex")
args = parser.parse_args()
checks = json.loads((HERE / "summary.json").read_text())["original_task_checks"]
names = [("synthetic-exact", "Exact action")]
names += [(f"a5xz7-{seed}-raw", f"Seed {seed}") for seed in (12311, 12312, 12313)]
lines = ['\\begin{tabular}{@{}lccrrr@{}}', r"\toprule",
         'Input & Original & Extended & States & \\shortstack{Max.\\\\residual} & \\shortstack{Half\\\\separation} \\\\', r"\midrule"]
for name, label in names:
    row = checks[name]
    source = json.loads((HERE / "records" / (name + ".json")).read_text())
    assert row["proved"] and not source["old_frame_found"] and source["new_frame_found"]
    residual = row["maximum_axis_residual"]
    if residual < 1e-10:
        mantissa, exponent = f"{residual:.1e}".split("e")
        value = f"${mantissa}\\times10^{{{int(exponent)}}}$"
    else:
        value = f"{residual:.4f}"
    lines.append(f"{label} & fail & pass & {row['states']} & {value} & "
                 f"{row['half_axis_distance']:.4f} " + r"\\")
lines += [r"\bottomrule", r"\end{tabular}"]
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text("\n".join(lines) + "\n")
print(args.out)
