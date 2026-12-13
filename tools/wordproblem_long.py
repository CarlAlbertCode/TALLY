"""Train one arm on a group word problem at length 128 and evaluate at longer lengths."""
import os, pathlib, sys, torch, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from zoology.config import DataConfig, ModelConfig, TrainConfig
from zoology.data.word_problems import WordProblemConfig, build_word_problem, build_group
from zoology.experiments.architectures import ARCHITECTURES
from zoology.experiments import iclr_protocol as P
from zoology.train import train, Trainer

ARM, SEED, GROUP = sys.argv[1], int(sys.argv[2]), sys.argv[3]
LENS = [int(v) for v in sys.argv[5].split(",")]
DATA_SEED = int(os.environ.get("DATA_SEED", SEED))
BATCH = int(os.environ.get("BATCH", "64"))
order = len(build_group(GROUP)[2])
VOCAB = 1 << (max(order, 16) - 1).bit_length()

held = {}
_fit = Trainer.fit
def fit(self):
    _fit(self); held["m"] = self.model; held["d"] = self.device
Trainer.fit = fit
seg = lambda L, n: WordProblemConfig(group=GROUP, vocab_size=VOCAB,
                                     input_seq_len=L, num_examples=n)
train(TrainConfig(
    model=ModelConfig(block_type="TransformerBlock", vocab_size=VOCAB,
        d_model=P.D_MODEL, n_layers=P.N_LAYERS,
        sequence_mixer=ARCHITECTURES[ARM](P.D_MODEL), max_position_embeddings=0, name=ARM),
    data=DataConfig(train_configs=[seg(128, 20_000)], validation_configs=[seg(128, 1_000)],
                    test_configs=[], batch_size=(BATCH, 64, 32), seed=DATA_SEED),
    learning_rate=float(sys.argv[4]), seed=SEED, max_epochs=12,
    selection_metric="validation/loss", selection_mode="min",
    early_stopping_metric=None, slice_keys=[], run_id=f"WPLR-{GROUP}-{ARM}-lr{sys.argv[4]}-s{SEED}"))
model, dev = held["m"].eval(), held["d"]

chance = 1.0 / order
print(f"\n### {ARM}  group {GROUP} (order {order})  seed {SEED}  trained@128  "
      f"chance {chance:.4f}")
for L in LENS:
    pr = build_word_problem(group=GROUP, vocab_size=VOCAB, num_examples=64,
                            input_seq_len=L, seed=SEED + 555)
    x, y = pr.inputs.to(dev), pr.labels.to(dev)
    a = None
    for step in (8, 4, 2, 1):
        try:
            hit = torch.zeros(L, device=dev)
            with torch.no_grad():
                for i in range(0, 64, step):
                    hit += (model(x[i:i+step]).argmax(-1) == y[i:i+step]).float().sum(0)
            a = (hit / 64).cpu().numpy()
            break
        except torch.cuda.OutOfMemoryError:
            del hit
            torch.cuda.empty_cache()
    if a is None:
        print(f"  L{L:<5d} OOM even at microbatch 1")
        continue
    print(f"  L{L:<5d} acc {a.mean():.4f}   last-64 {a[-64:].mean():.4f}   "
          f"vs chance {a.mean()/chance:>6.1f}x")
