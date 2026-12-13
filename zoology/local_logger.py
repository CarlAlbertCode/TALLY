"""Write every run's metrics to disk, not only to wandb."""
from __future__ import annotations

import json
import os
import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

from zoology.config import TrainConfig
from zoology.logger import WandbLogger
from zoology.model import LanguageModel


RESULT_SCHEMA_VERSION = 2


def _source_fingerprint() -> tuple[str, int]:
    """Hash every Python source file in the local Zoology package."""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    count = 0
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
        count += 1
    return digest.hexdigest(), count


def _git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _package_versions() -> dict[str, str | None]:
    packages = [
        "torch", "numpy", "pandas", "pydantic", "wandb",
        "flash-linear-attention", "causal-conv1d", "transformers",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _provenance() -> dict:
    source_hash, source_count = _source_fingerprint()
    cuda_devices = []
    if torch.cuda.is_available():
        cuda_devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_revision(),
        "source_sha256": source_hash,
        "source_python_files": source_count,
        "packages": _package_versions(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_devices": cuda_devices,
        "strict_determinism_env": os.environ.get("ZOOLOGY_STRICT_DETERMINISM"),
        "torch_deterministic_algorithms": _deterministic_state(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "git_tree_dirty": _git_tree_dirty(),
    }


def _deterministic_state():
    """Whether torch's deterministic contract is actually in force at run time."""
    try:
        return bool(torch.are_deterministic_algorithms_enabled())
    except Exception:
        return None


def _git_tree_dirty():
    """Check for tracked source changes; return None outside Git."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             "zoology", "tools", "tests", "scripts"],
            capture_output=True, text=True, timeout=10,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except Exception:
        return None


def _serialized_config(config: TrainConfig) -> tuple[dict, str]:
    """Return the lossless JSON config and its canonical checksum."""
    full_config = config.model_dump(mode="json", serialize_as_any=True)
    config_json = json.dumps(full_config, sort_keys=True, separators=(",", ":"))
    return full_config, hashlib.sha256(config_json.encode()).hexdigest()


def write_failure_record(
    config: TrainConfig,
    error: BaseException | str,
    *,
    out_dir: str | os.PathLike | None = None,
) -> Path:
    """Append a machine-readable row for a configuration that did not complete."""
    destination = Path(out_dir or os.getenv("ZOOLOGY_RESULTS_DIR", "results"))
    destination.mkdir(parents=True, exist_ok=True)
    launch_id = config.launch_id or config.run_id or "default"
    path = destination / f"{launch_id}.jsonl"
    full_config, config_sha256 = _serialized_config(config)
    record = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "failed",
        "run_id": config.run_id,
        "launch_id": config.launch_id,
        "model_name": config.model.name,
        "learning_rate": config.learning_rate,
        "seed": config.seed,
        "config": full_config,
        "config_sha256": config_sha256,
        "provenance": _provenance(),
        "error": {
            "type": type(error).__name__ if isinstance(error, BaseException) else "Error",
            "message": str(error),
        },
        "checkpoint_selection": None,
        "final_test": None,
        "final_test_evaluations": 0,
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return path


class LocalLogger:
    def __init__(self, config: TrainConfig, out_dir: str | os.PathLike | None = None):
        self.out_dir = Path(out_dir or os.getenv("ZOOLOGY_RESULTS_DIR", "results"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        launch_id = config.launch_id or config.run_id or "default"
        self.path = self.out_dir / f"{launch_id}.jsonl"
        full_config, config_sha256 = _serialized_config(config)
        explicit_validation = config.data.validation_configs is not None
        explicit_test = explicit_validation and bool(config.data.test_configs)
        evaluation_configs = config.data.test_configs
        first_evaluation = evaluation_configs[0] if evaluation_configs else None
        self.record: dict = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "status": "completed",
            "run_id": config.run_id,
            "launch_id": getattr(config, "launch_id", None),
            "model_name": config.model.name,
            "d_model": config.model.d_model,
            "n_layers": config.model.n_layers,
            "sequence_mixer": config.model.sequence_mixer.name,
            "learning_rate": config.learning_rate,
            "seed": config.seed,
            "max_epochs": config.max_epochs,
            "input_seq_len": getattr(first_evaluation, "input_seq_len", None),
            "num_kv_pairs": getattr(first_evaluation, "num_kv_pairs", None),
            "vocab_size": config.model.vocab_size,
            "evaluation_protocol": (
                "train-validation-test"
                if explicit_test
                else "train-validation-only"
                if explicit_validation
                else "legacy-validation-only"
            ),
            "config": full_config,
            "config_sha256": config_sha256,
            "provenance": _provenance(),
            "validation_history": [],
            "final_test": None,
            "final_test_evaluations": 0,
            "history": [],
        }

    def log_model(self, model: LanguageModel, config: TrainConfig):
        all_evaluation_configs = (
            list(config.data.validation_configs or []) + list(config.data.test_configs)
        )
        max_seq_len = max(c.input_seq_len for c in all_evaluation_configs)
        try:
            elements = model.state_elements(sequence_length=max_seq_len)
        except Exception as exc:
            elements = None
            self.record["state_size_error"] = f"{type(exc).__name__}: {exc}"
        fp32_bytes = None if elements is None else int(elements) * 4
        bf16_bytes = None if elements is None else int(elements) * 2
        self.record["state_elements"] = None if elements is None else int(elements)
        self.record["state_bytes_fp32"] = fp32_bytes
        self.record["state_bytes_bf16"] = bf16_bytes
        self.record["state_size"] = fp32_bytes
        self.record["state_bytes"] = bf16_bytes
        self.record["num_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)

    def log_data_fingerprints(self, fingerprints: dict[str, str | None]):
        self.record["data_fingerprints"] = dict(fingerprints)

    def log(self, metrics: dict):
        if "train/loss" in metrics:
            self._last_train_loss = metrics["train/loss"]
        if "validation/accuracy" in metrics:
            entry = {
                k: v for k, v in metrics.items()
                if k.startswith("validation/") or k == "epoch"
            }
            if getattr(self, "_last_train_loss", None) is not None:
                entry["train/loss"] = self._last_train_loss
            self.record["validation_history"].append(entry)
            self.record["history"].append(entry)
        if "test/accuracy" in metrics:
            if self.record["final_test_evaluations"]:
                raise RuntimeError("final test was evaluated more than once for this run")
            self.record["final_test_evaluations"] += 1
            self.record["final_test"] = {
                k: v for k, v in metrics.items()
                if k.startswith("test/") or k == "epoch"
            }

    def set_selection(self, metric: str, mode: str, score: float, epoch: int):
        self.record["checkpoint_selection"] = {
            "split": "validation",
            "metric": metric,
            "mode": mode,
            "score": score,
            "epoch": epoch,
        }

    def finish(self):
        accuracies = [
            h["validation/accuracy"] for h in self.record["validation_history"]
            if "validation/accuracy" in h
        ]
        selection = self.record.get("checkpoint_selection") or {}
        self.record["selected_validation_score"] = selection.get("score")
        self.record["best_validation_accuracy"] = max(accuracies) if accuracies else None
        self.record["final_validation_accuracy"] = accuracies[-1] if accuracies else None
        final_test = self.record.get("final_test") or {}
        self.record["final_test_accuracy"] = final_test.get("test/accuracy")
        self.record["best_accuracy"] = self.record["best_validation_accuracy"]
        self.record["final_accuracy"] = self.record["final_validation_accuracy"]
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.record) + "\n")


class TeeLogger:
    """Fan out to wandb (if configured) and always to disk."""

    def __init__(self, config: TrainConfig):
        self.wandb = WandbLogger(config)
        self.local = LocalLogger(config)

    def log_config(self, config: TrainConfig):
        self.wandb.log_config(config)

    def log_model(self, model, config: TrainConfig):
        self.wandb.log_model(model, config=config)
        self.local.log_model(model, config)

    def log_data_fingerprints(self, fingerprints: dict[str, str | None]):
        self.local.log_data_fingerprints(fingerprints)

    def log(self, metrics: dict):
        self.wandb.log(metrics)
        self.local.log(metrics)

    def set_selection(self, metric: str, mode: str, score: float, epoch: int):
        self.local.set_selection(metric, mode, score, epoch)

    def finish(self):
        self.wandb.finish()
        self.local.finish()
