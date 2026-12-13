"""Train orbit-gdp on a product word problem."""
import math, os, pathlib, sys, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from zoology.config import DataConfig, ModelConfig, TrainConfig
from zoology.experiments.architectures import ARCHITECTURES
from zoology.experiments import iclr_protocol as P
from zoology.train import train, Trainer
from tools.product_task import ProductConfig, build_product_problem, product_automaton

SPEC, SEED, LR = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ARM = os.environ.get("ARM", "orbit-gdp")
LENS = [int(v) for v in sys.argv[4].split(",")]
DATA_SEED = int(os.environ.get("DATA_SEED", SEED))
_, _, INFO = product_automaton(SPEC)
ORDER, NTOK = INFO["order"], INFO["tokens"]
VOCAB = 1 << (max(ORDER, 16) - 1).bit_length()

held = {}
_fit = Trainer.fit


def fit(self):
    _fit(self)
    held["m"] = self.model
    held["d"] = self.device


Trainer.fit = fit
seg = lambda L, n: ProductConfig(spec=SPEC, vocab_size=VOCAB, input_seq_len=L, num_examples=n)
model_cfg = ModelConfig(block_type="TransformerBlock", vocab_size=VOCAB, d_model=P.D_MODEL,
                        n_layers=P.N_LAYERS, sequence_mixer=ARCHITECTURES[ARM](P.D_MODEL),
                        max_position_embeddings=0, name=ARM)
train(TrainConfig(
    model=model_cfg,
    data=DataConfig(train_configs=[seg(128, 20_000)], validation_configs=[seg(128, 1_000)],
                    test_configs=[], batch_size=(64, 64, 32), seed=DATA_SEED),
    learning_rate=float(LR), seed=SEED, max_epochs=12, selection_metric="validation/loss",
    selection_mode="min", early_stopping_metric=None, slice_keys=[],
    run_id=f"PROD-{SPEC}-{ARM}-lr{LR}-s{SEED}"))
model, dev = held["m"].eval(), held["d"]
if os.environ.get("SAVE_CKPT"):
    pathlib.Path(os.environ["SAVE_CKPT"]).parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("SAVE_CONFIG") == "1":
        torch.save({"config": {"model": model_cfg.model_dump()}, "state_dict": model.state_dict()}, os.environ["SAVE_CKPT"])
    else:
        torch.save(model.state_dict(), os.environ["SAVE_CKPT"])
    print(f"  saved checkpoint -> {os.environ['SAVE_CKPT']}")

chance = 1.0 / ORDER
print(f"\n### {ARM}  product {SPEC} (order {ORDER}, {NTOK} tokens)  seed {SEED}  trained@128  chance {chance:.5f}")
for L in LENS:
    n_ex = 64 if L <= 32768 else (16 if L <= 262144 else 8)
    pr = build_product_problem(spec=SPEC, vocab_size=VOCAB, num_examples=n_ex, input_seq_len=L, seed=SEED + 555)
    x, y = pr.inputs, pr.labels
    hit = None
    for step in (8, 4, 2, 1):
        try:
            hit = torch.zeros(L, device=dev)
            with torch.no_grad():
                for i in range(0, n_ex, step):
                    xb, yb = x[i:i + step].to(dev), y[i:i + step].to(dev)
                    hit += (model(xb).argmax(-1) == yb).float().sum(0)
                    del xb, yb
            break
        except torch.cuda.OutOfMemoryError:
            hit = None
            torch.cuda.empty_cache()
    if hit is None:
        print(f"  L{L:<8d} OOM even at microbatch 1")
        continue
    a = (hit / n_ex).cpu().numpy()
    tail = float(a[-64:].mean())
    se = math.sqrt(max(tail * (1 - tail), 1e-12) / (64 * n_ex))
    print(f"  L{L:<8d} ({L // 128:>5}x)  acc {a.mean():.4f}   last-64 {tail:.4f} +-{1.96 * se:.4f}   "
          f"n={64 * n_ex}   vs chance {a.mean() / chance:>8.1f}x")
    del hit
    torch.cuda.empty_cache()
