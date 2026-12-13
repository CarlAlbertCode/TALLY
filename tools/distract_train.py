"""Train an arm on a word problem embedded in distractor symbols, or on one whose modifier symbols make roles depend on context."""
import math, os, pathlib, sys, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from zoology.config import DataConfig, ModelConfig, TrainConfig
from zoology.experiments.architectures import ARCHITECTURES
from zoology.experiments import iclr_protocol as P
from zoology.train import train, Trainer
from zoology.data.word_problems import (AutomatonTaskConfig, DistractorConfig, ModifierConfig, ResetConfig,
                                        build_automaton_problem, build_distractor_problem, build_modifier_problem,
                                        build_reset_problem, parse_automaton_task, parse_modifier_task,
                                        parse_reset_task)
from regenerative_eval import task_order, task_vocab

TASK, SEED, LR = sys.argv[1], int(sys.argv[2]), sys.argv[3]
LENS = [int(v) for v in sys.argv[4].split(",")]
ARM = os.environ.get("ARM", "orbit-gdp-nh4")
D_MODEL = int(os.environ.get("D_MODEL", P.D_MODEL))
N_LAYERS = int(os.environ.get("N_LAYERS", P.N_LAYERS))
EPOCHS = int(os.environ.get("EPOCHS", 12))
ORDER, VOCAB = task_order(TASK), task_vocab(TASK)

held = {}
_fit = Trainer.fit


def fit(self):
    _fit(self)
    held["m"] = self.model
    held["d"] = self.device


Trainer.fit = fit
from zoology.data.word_problems import parse_partial_task  # noqa: E402
SEG, BUILD = ((AutomatonTaskConfig, build_automaton_problem) if (parse_automaton_task(TASK) or parse_partial_task(TASK))
              else (ResetConfig, build_reset_problem) if parse_reset_task(TASK)
              else (ModifierConfig, build_modifier_problem) if parse_modifier_task(TASK)
              else (DistractorConfig, build_distractor_problem))
seg = lambda L, n: SEG(task=TASK, vocab_size=VOCAB, input_seq_len=L, num_examples=n)
model_cfg = ModelConfig(block_type="TransformerBlock", vocab_size=VOCAB, d_model=D_MODEL, n_layers=N_LAYERS,
                        sequence_mixer=ARCHITECTURES[ARM](D_MODEL), max_position_embeddings=0, name=ARM)
train(TrainConfig(
    model=model_cfg,
    data=DataConfig(train_configs=[seg(128, 20_000)], validation_configs=[seg(128, 1_000)],
                    test_configs=[], batch_size=(64, 64, 32), seed=SEED),
    learning_rate=float(LR), seed=SEED, max_epochs=EPOCHS, selection_metric="validation/loss",
    selection_mode="min", early_stopping_metric=None, slice_keys=[],
    run_id=f"DIST-{TASK}-{ARM}-lr{LR}-s{SEED}"))
model, dev = held["m"].eval(), held["d"]
if os.environ.get("SAVE_CKPT"):
    torch.save({"config": {"model": model_cfg.model_dump()}, "state_dict": model.state_dict()}, os.environ["SAVE_CKPT"])
    print(f"  saved checkpoint -> {os.environ['SAVE_CKPT']}")

chance = 1.0 / ORDER
print(f"\n### {ARM}  {TASK} (order {ORDER}, vocab {VOCAB})  seed {SEED}  trained@128  chance {chance:.5f}")
for L in LENS:
    n_ex = 64 if L <= 32768 else 16
    pr = BUILD(task=TASK, vocab_size=VOCAB, num_examples=n_ex, input_seq_len=L, seed=SEED + 555)
    hit = torch.zeros(L, device=dev)
    with torch.no_grad():
        for i in range(0, n_ex, 8):
            hit += (model(pr.inputs[i:i + 8].to(dev)).argmax(-1) == pr.labels[i:i + 8].to(dev)).float().sum(0)
    a = (hit / n_ex).cpu().numpy()
    tail = float(a[-64:].mean())
    print(f"  L{L:<8d} acc {a.mean():.4f}   last-64 {tail:.4f}   vs chance {a.mean() / chance:>8.1f}x")
