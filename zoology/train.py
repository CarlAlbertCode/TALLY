from typing import List, Optional, Union
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from zoology.data.utils import (
    dataloader_fingerprint,
    prepare_data_splits,
    prepare_continuous_data_splits,
)
from zoology.config import TrainConfig
from zoology.model import LanguageModel, ContinuousInputModel
from zoology.local_logger import TeeLogger
from zoology.utils import set_determinism
from zoology.metrics import compute_mse, compute_ce_with_embeddings


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        validation_dataloader: DataLoader,
        test_dataloader: DataLoader | None = None,
        input_type: str = "discrete",
        max_epochs: int = 100,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.1,
        early_stopping_metric: str = None,
        early_stopping_threshold: float = None,
        selection_metric: str = "validation/accuracy",
        selection_mode: str = "max",
        loss_type: str = "ce",
        slice_keys: Optional[List[str]] = None,
        device: Union[str, int] = "cuda",
        logger: TeeLogger = None,
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader
        self.test_dataloader = test_dataloader
        self.input_type = input_type
        self.logger = logger

        self.device = device
        self.max_epochs = max_epochs
        self.early_stopping_metric = early_stopping_metric
        self.early_stopping_threshold = early_stopping_threshold
        self.selection_metric = self._canonical_metric(selection_metric)
        if selection_mode not in {"max", "min"}:
            raise ValueError("selection_mode must be 'max' or 'min'")
        self.selection_mode = selection_mode
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.slice_keys = list(slice_keys or [])
        self.loss_type = loss_type

    @staticmethod
    def _canonical_metric(name: str | None) -> str | None:
        if name is not None and name.startswith("valid/"):
            return "validation/" + name.removeprefix("valid/")
        return name

    def compute_loss(self, inputs, targets):
        if self.input_type == "continuous":

            all_embeddings = self.model.backbone.embeddings.word_embeddings.weight
            vocab_size = all_embeddings.shape[0]
            embed_dim = all_embeddings.shape[1]
            value_embeddings = all_embeddings[vocab_size // 2:]

            outputs = self.model(inputs, return_embeddings=True)
            num_kv_pairs = targets.shape[1]
            outputs = outputs[:, -num_kv_pairs:]

            outputs_flat = outputs.reshape(-1, embed_dim)
            targets_flat = targets.reshape(-1)

            if self.loss_type == "mse":
                target_embeds = value_embeddings[targets_flat]
                loss, _ = compute_mse(outputs_flat, target_embeds)
            else:
                loss, _ = compute_ce_with_embeddings(
                    outputs_flat, targets_flat, value_embeddings
                )

            logits = outputs_flat @ value_embeddings.T
            preds = (logits).argmax(dim=-1).view(targets.shape)
            return loss, preds

        else:
            if self.loss_type == "ce":
                logits = self.model(inputs, return_embeddings=False)
                loss = self.loss_fn(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.flatten()
                )
                preds = logits.argmax(dim=-1)
                self._last_logits = logits.detach()
                return loss, preds

            elif self.loss_type == "mse":
                embeddings = self.model(inputs, return_embeddings=True)
                target_embeds = self.model.backbone.embeddings.word_embeddings(targets)
                mask = (targets != -100).unsqueeze(-1)
                loss, _ = compute_mse(
                    embeddings[mask.expand_as(embeddings)].view(-1, embeddings.size(-1)),
                    target_embeds[mask.expand_as(target_embeds)].view(-1, target_embeds.size(-1)),
                )
                logits = embeddings @ self.model.backbone.embeddings.word_embeddings.weight.T
                preds = logits.argmax(dim=-1)
                self._last_logits = logits.detach()
                return loss, preds

            elif self.loss_type == "ce_embed":
                embeddings = self.model(inputs, return_embeddings=True)
                value_embeddings = self.model.backbone.embeddings.word_embeddings.weight
                flat_embeds = embeddings.reshape(-1, embeddings.size(-1))
                flat_targets = targets.flatten()
                mask = flat_targets != -100
                loss, _ = compute_ce_with_embeddings(
                    flat_embeds[mask], flat_targets[mask], value_embeddings,
                )
                logits = embeddings @ value_embeddings.T
                preds = logits.argmax(dim=-1)
                self._last_logits = logits.detach()
                return loss, preds

    @staticmethod
    def _module_diagnostics(model: nn.Module) -> dict[str, float]:
        """Collect scalar TALLY diagnostics without coupling Trainer to one mixer."""
        diagnostics: dict[str, float] = {}
        for module_name, module in model.named_modules():
            if module.__class__.__name__ not in {
                "TallyAdaptivePreAttention",
                "TallyBreadcrumbMixer",
                "TallySaliencePyramidMixer",
                "TallySalienceScaleMixer",
                "TallyTrustLedgerMixer",
                "TallyTriangulationMixer",
                "TallyMemoryPalaceMixer",
                "TallyScoutPalaceMixer",
            }:
                continue
            for key, value in getattr(module, "last_stats", {}).items():
                diagnostics[f"{module_name}/{key}"] = float(value)
        return diagnostics

    def train_epoch(self, epoch_idx: int):
        self.model.train()
        iterator = tqdm(
            self.train_dataloader,
            total=len(self.train_dataloader),
            desc=f"Train Epoch {epoch_idx}/{self.max_epochs}",
        )

        for inputs, targets, slices in iterator:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            for module in self.model.modules():
                if getattr(module, "wants_state_targets", False):
                    module.current_targets = targets

            loss, preds = self.compute_loss(inputs, targets)
            for module in self.model.modules():
                if getattr(module, "wants_prediction_targets", False):
                    answers = preds.detach()
                    if getattr(module, "collapse_confidence", 0.0) > 0:
                        confidence = self._last_logits.float().softmax(-1).amax(-1)
                        answers = torch.where(confidence >= module.collapse_confidence, answers, -1)
                    module.current_targets = answers


            if self.input_type == "discrete":
                auxiliary_loss = []
                def get_auxiliary_loss(module):
                    if hasattr(module, "get_auxiliary_loss"):
                        auxiliary_loss.append(module.get_auxiliary_loss())
                self.model.apply(get_auxiliary_loss)
                if auxiliary_loss:
                    loss = loss + sum(auxiliary_loss)

            loss.backward()
            self.optimizer.step()
            iterator.set_postfix({"loss": loss.item()})
            self.logger.log({"train/loss": loss.item(), "epoch": epoch_idx})

    def evaluate(self, dataloader: DataLoader, split: str, epoch_idx: int):
        self.model.eval()
        evaluation_loss = 0
        results = []
        diagnostic_sums: dict[str, float] = {}
        diagnostic_weight = 0

        with torch.no_grad(), tqdm(
            total=len(dataloader),
            desc=f"{split.title()} Epoch {epoch_idx}/{self.max_epochs}",
            postfix={"loss": "-", "acc": "-"},
        ) as iterator:
            for inputs, targets, slices in dataloader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                loss, preds = self.compute_loss(inputs, targets)
                evaluation_loss += loss / len(dataloader)
                results.extend(compute_metrics(preds.cpu(), targets.cpu(), slices))
                batch_weight = int(inputs.shape[0])
                for key, value in self._module_diagnostics(self.model).items():
                    diagnostic_sums[key] = (
                        diagnostic_sums.get(key, 0.0) + value * batch_weight
                    )
                diagnostic_weight += batch_weight
                iterator.update(1)

            results = pd.DataFrame(results)
            evaluation_accuracy = results["accuracy"].mean()


            metrics = {
                f"{split}/loss": evaluation_loss.item(),
                f"{split}/accuracy": evaluation_accuracy.item(),
            }
            if diagnostic_weight:
                metrics.update({
                    f"{split}/diagnostics/{key}": value / diagnostic_weight
                    for key, value in diagnostic_sums.items()
                })


            for key in self.slice_keys:
                acc_by_slice = results.groupby(key)["accuracy"].mean()
                for value, accuracy in acc_by_slice.items():
                    metrics[f"{split}/{key}/accuracy-{value}"] = float(accuracy)

            iterator.set_postfix(metrics)
            self.logger.log({"epoch": epoch_idx, **metrics})
        return metrics

    def test(self, epoch_idx: int):
        """Deprecated validation alias retained for downstream callers."""
        return self.evaluate(self.validation_dataloader, "validation", epoch_idx)

    def fit(self):
        self.model.to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.max_epochs, eta_min=0.0
        )
        best_score = None
        best_epoch = None
        best_state = None
        for epoch_idx in range(self.max_epochs):
            self.train_epoch(epoch_idx)
            metrics = self.evaluate(
                self.validation_dataloader, "validation", epoch_idx
            )

            score = metrics.get(self.selection_metric)
            if score is None:
                raise KeyError(
                    f"selection metric {self.selection_metric!r} was not produced; "
                    f"available: {sorted(metrics)}"
                )

            is_better = (
                best_score is None
                or (self.selection_mode == "max" and score >= best_score)
                or (self.selection_mode == "min" and score <= best_score)
            )
            if is_better:
                best_score = float(score)
                best_epoch = epoch_idx

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }


            early_metric = self._canonical_metric(self.early_stopping_metric)
            if (early_metric is not None) and metrics[
                early_metric
            ] > self.early_stopping_threshold:
                print(
                    f"Early stopping triggered at epoch {epoch_idx} with "
                    f"{early_metric} {metrics[early_metric]} > {self.early_stopping_threshold}"
                )
                break

            self.scheduler.step()

        if best_state is None:
            raise RuntimeError("training produced no validation checkpoint")
        self.model.load_state_dict(best_state)
        self.logger.set_selection(
            metric=self.selection_metric,
            mode=self.selection_mode,
            score=best_score,
            epoch=best_epoch,
        )
        if self.test_dataloader is not None:
            self.evaluate(self.test_dataloader, "test", best_epoch)


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    slices: List[dict],
    ignore_index: int = -100,
):
    results = []
    for pred, target, slc in zip(preds, targets, slices):
        results.append(
            {
                "accuracy": (pred == target)[target != ignore_index].to(float).mean().item(),
                **slc
            }
        )
    return results


def train(config: TrainConfig):
    set_determinism(config.seed)

    logger = TeeLogger(config)
    logger.log_config(config)
    config.print()

    if config.input_type == "continuous":
        model = ContinuousInputModel(config.model)
        train_dataloader, validation_dataloader, test_dataloader = prepare_continuous_data_splits(
            config.data,
            embeddings=model.backbone.embeddings.word_embeddings.weight.detach(),
        )
    else:
        model = LanguageModel(config.model)
        train_dataloader, validation_dataloader, test_dataloader = prepare_data_splits(
            config.data
        )

    logger.log_data_fingerprints({
        "train": dataloader_fingerprint(train_dataloader),
        "validation": dataloader_fingerprint(validation_dataloader),
        "test": dataloader_fingerprint(test_dataloader),
    })
    set_determinism(config.seed)
    logger.log_model(model, config=config)


    set_determinism(config.seed)

    task = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        validation_dataloader=validation_dataloader,
        test_dataloader=test_dataloader,
        input_type=config.input_type,
        max_epochs=config.max_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        early_stopping_metric=config.early_stopping_metric,
        early_stopping_threshold=config.early_stopping_threshold,
        selection_metric=config.selection_metric,
        selection_mode=config.selection_mode,
        slice_keys=config.slice_keys,
        loss_type=config.loss_type,
        device="cuda" if torch.cuda.is_available() else "cpu",
        logger=logger,
    )
    task.fit()
    logger.finish()


if __name__ == "__main__":
    config = TrainConfig.from_cli()
    train(config)
