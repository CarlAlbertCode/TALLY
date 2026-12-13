"""Shared training constants and builders."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, TypeVar

from zoology.config import DataConfig, ModelConfig, TrainConfig
from zoology.data.state_machines import StateMachineConfig, VOCAB_SIZE
from zoology.experiments.architectures import ARCHITECTURES


D_MODEL = 64
N_LAYERS = 2
TRAIN_LENGTH = 32
EXTRAPOLATION_LENGTHS = (32, 64, 128, 256, 512)
FIXED_LEARNING_RATE = 3e-4

_T = TypeVar("_T")


@dataclass(frozen=True)
class FamilySpec:
    label: str
    family: str
    modulus: int = 3


FAMILY_SPECS = (
    FamilySpec("parity", "parity", 2),
    FamilySpec("modulo3", "modulo", 3),
    FamilySpec("flip-flop", "flip_flop", 2),
    FamilySpec("overwrite-stale", "overwrite_stale", 2),
    FamilySpec("permutation-s3", "permutation_s3", 6),
)

ABLATION_FAMILIES = tuple(
    spec
    for spec in FAMILY_SPECS
    if spec.label in {"parity", "overwrite-stale", "permutation-s3"}
)

SENSITIVITY_FAMILIES = tuple(
    spec
    for spec in FAMILY_SPECS
    if spec.label in {"parity", "modulo3", "overwrite-stale"}
)

BOUNDARY_FAMILIES = (
    FamilySpec("parity", "parity", 2),
    FamilySpec("modulo3", "modulo", 3),
    FamilySpec("modulo5", "modulo", 5),
    FamilySpec("modulo7", "modulo", 7),
    FamilySpec("flip-flop", "flip_flop", 2),
    FamilySpec("overwrite-stale", "overwrite_stale", 2),
    FamilySpec("permutation-s3", "permutation_s3", 6),
)

HEADLINE_FIELD_DIM = 2

_FIELD = HEADLINE_FIELD_DIM

HEADLINE_ARMS = (
    "sliding-w8",
    f"tally-f{_FIELD}-positive-before",
    f"tally-f{_FIELD}-signed-before",
    f"tally-f{_FIELD}-pointwise-before",
    "gdn2-negeig-ev0.25-h2",
    "gated-deltaproduct-nh1-ev0.5-h4",
    "gdn2-negeig-ev1-h4",
    "gated-deltaproduct-nh1-ev1-h4",
    "gdn2-negeig-ev2-h4",
)

MECHANISM_ARMS = (
    "sliding-w8",
    f"tally-f{_FIELD}-positive-before",
    f"tally-f{_FIELD}-signed-before",
    f"tally-f{_FIELD}-pointwise-before",
    f"tally-f{_FIELD}-reset-before",
    f"tally-f{_FIELD}-signed-fixed-before",
    f"tally-f{_FIELD}-signed-after",
    f"tally-f{_FIELD}-signed-parallel",
    f"tally-f{_FIELD}-signed-standalone",
)

CAPACITY_ARMS = tuple(
    f"tally-f{dimension}-signed-before" for dimension in (1, 2, 4, 8, 16, 32)
) + ("gated-deltaproduct-nh1-ev1-h4",)

SENSITIVITY_ARMS = (
    f"tally-f{_FIELD}-positive-before", f"tally-f{_FIELD}-signed-before",
)
SENSITIVITY_DATA_SEEDS = {
    spec.label: 12280 + index for index, spec in enumerate(SENSITIVITY_FAMILIES)
}

HEADLINE_PROFILE_SETTINGS = {
    "smoke": {
        "seeds": (12100,), "train": 512, "validation": 128, "test": 128,
        "epochs": 2, "lengths": (32, 64),
    },
    "confirm": {
        "seeds": (12110, 12111, 12112, 12113, 12114),
        "train": 20_000, "validation": 1_000, "test": 1_000,
        "epochs": 12, "lengths": EXTRAPOLATION_LENGTHS,
    },
}

MECHANISM_PROFILE_SETTINGS = {
    "smoke": {"seeds": (12150,), "train": 512, "validation": 128, "epochs": 2},
    "full": {
        "seeds": (12151, 12152, 12153, 12154, 12155),
        "train": 10_000, "validation": 1_000, "epochs": 10,
    },
}

SENSITIVITY_PROFILE_SETTINGS = {
    "smoke": {
        "seeds": (12200,), "rates": (3e-4,),
        "train": 512, "validation": 128, "epochs": 2,
    },
    "full": {
        "seeds": (12201, 12202, 12203, 12204, 12205),
        "rates": (1e-4, 3e-4, 1e-3),
        "train": 10_000, "validation": 1_000, "epochs": 10,
    },
}

BOUNDARY_PROFILE_SETTINGS = {
    "smoke": {"seeds": (12300,), "train": 512, "validation": 128, "epochs": 2},
    "full": {
        "seeds": (12301, 12302, 12303, 12304, 12305),
        "train": 20_000, "validation": 1_000, "epochs": 12,
    },
}


def env_subset(
    values: tuple[_T, ...],
    variable: str,
    *,
    parse: Callable[[str], object] = str,
    key: Callable[[_T], object] = lambda value: value,
) -> tuple[_T, ...]:
    """Select a stable comma-separated subset for resumable experiment shards."""
    raw = os.getenv(variable)
    if raw is None:
        return values
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"{variable} was set but contains no values")
    try:
        requested = {parse(token) for token in tokens}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{variable} contains an invalid value: {raw!r}") from exc
    available = {key(value) for value in values}
    unknown = requested - available
    if unknown:
        raise ValueError(
            f"{variable} contains values outside this profile: {sorted(unknown)!r}; "
            f"available={sorted(available)!r}"
        )
    selected = tuple(value for value in values if key(value) in requested)
    if not selected:
        raise ValueError(f"{variable} selected no configurations")
    return selected


def data_config(
    *,
    spec: FamilySpec,
    seed: int,
    train_examples: int,
    validation_examples: int,
    test_examples: int = 0,
    train_length: int = TRAIN_LENGTH,
    evaluation_lengths: tuple[int, ...] = (TRAIN_LENGTH,),
    batch_size: int = 64,
) -> DataConfig:
    def segment(length: int, examples: int) -> StateMachineConfig:
        return StateMachineConfig(
            family=spec.family,
            modulus=spec.modulus,
            vocab_size=VOCAB_SIZE,
            input_seq_len=length,
            num_examples=examples,
        )

    return DataConfig(
        train_configs=[segment(train_length, train_examples)],
        validation_configs=[segment(train_length, validation_examples)],
        test_configs=(
            [segment(length, test_examples) for length in evaluation_lengths]
            if test_examples
            else []
        ),
        batch_size=(batch_size, batch_size, min(batch_size, 32)),
        seed=seed,
    )


def train_config(
    *,
    architecture: str,
    family: FamilySpec,
    data: DataConfig,
    seed: int,
    epochs: int,
    run_prefix: str,
    learning_rate: float = FIXED_LEARNING_RATE,
) -> TrainConfig:
    if architecture not in ARCHITECTURES:
        raise RuntimeError(f"required ICLR architecture is unavailable: {architecture}")
    return TrainConfig(
        model=ModelConfig(
            block_type="TransformerBlock",
            vocab_size=VOCAB_SIZE,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            sequence_mixer=ARCHITECTURES[architecture](D_MODEL),
            max_position_embeddings=0,
            name=architecture,
        ),
        data=data,
        learning_rate=learning_rate,
        seed=seed,
        max_epochs=epochs,
        selection_metric="validation/loss",
        selection_mode="min",
        early_stopping_metric=None,
        slice_keys=["input_seq_len"],
        run_id=(
            f"{run_prefix}-{family.label}-{architecture}-lr{learning_rate:g}-s{seed}"
        ),
    )
