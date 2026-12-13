import os
import hashlib
from pathlib import Path
import json
import pickle
from dataclasses import dataclass, asdict
from typing import Any, Dict, Tuple, List, Optional
import numpy as np

import torch
from torch.utils.data import DataLoader, Dataset

from zoology.config import DataConfig, DataSegmentConfig

@dataclass
class DataSegment:
    inputs: torch.Tensor
    labels: torch.Tensor
    slices: Dict[str, Any] = None

    def __len__(self):
        assert len(self.inputs) == len(self.labels)
        return len(self.inputs)

    @classmethod
    def from_config(
        cls,
        config: DataSegmentConfig,
        cache_dir: str = None,
        force_cache: bool = False,
        seed: int = 123
    ):
        """Loads a data segment."""
        def _get_cache_path(config: DataSegmentConfig):
            if cache_dir is None:
                return None
            config_hash = hashlib.md5(
                json.dumps({**config.model_dump(), "_seed": seed}, sort_keys=True).encode()
            ).hexdigest()

            return os.path.join(
                cache_dir,
                f"data_{config_hash}.pt",
            )

        if cache_dir is not None:
            try:
                Path(cache_dir).mkdir(exist_ok=True, parents=True)
            except:
                print(f"Could not create cache directory {cache_dir}")
                cache_dir = None
        cache_path = _get_cache_path(config)

        if cache_dir is not None and os.path.exists(cache_path) and not force_cache:

            print(f"Loading data from on-disk cache at {cache_path}...")


            MAX_RETRIES = 10
            last_error = None
            data = None
            for _ in range(MAX_RETRIES):
                try:
                    data = cls(**torch.load(
                        cache_path,
                        map_location="cpu",
                        weights_only=True,
                    ))
                    break
                except pickle.UnpicklingError as e:

                    last_error = e
                    break
                except (RuntimeError, OSError, EOFError) as e:
                    last_error = e
                    print(e)
            if data is None:
                raise RuntimeError(
                    f"Could not safely load dataset cache {cache_path} after "
                    f"{MAX_RETRIES} attempts. Re-run with force_cache=True to regenerate it."
                ) from last_error
        else:
            print(f"Generating dataset...")

            data: DataSegment = config.build(seed=seed)

            if cache_dir is not None:
                print(f"Saving dataset to on-disk cache at {cache_path}...")
                temporary_path = f"{cache_path}.{os.getpid()}.tmp"
                torch.save(asdict(data), temporary_path)
                os.replace(temporary_path, cache_path)
        return data


def _batch_sizes(config: DataConfig) -> tuple[int, int, int]:
    if isinstance(config.batch_size, int):
        return (config.batch_size, config.batch_size, config.batch_size)
    if len(config.batch_size) == 2:
        train_batch_size, evaluation_batch_size = config.batch_size
        return (train_batch_size, evaluation_batch_size, evaluation_batch_size)
    if len(config.batch_size) == 3:
        return tuple(config.batch_size)
    raise ValueError("batch_size must be an int, a pair, or a triple")


def _segment_seeds(seed: int, count: int, low: int, high: int) -> np.ndarray:
    """Generate split-local seeds without changing NumPy's global RNG."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high, size=count, dtype=np.uint32)


def _loader(
    configs: List[DataSegmentConfig],
    seeds: np.ndarray,
    batch_size: int,
    factory_kwargs: dict,
) -> Optional[DataLoader]:
    if not configs:
        return None
    dataset = _SyntheticDataset([
        DataSegment.from_config(segment_config, seed=int(seed), **factory_kwargs)
        for segment_config, seed in zip(configs, seeds)
    ], batch_size=batch_size)
    return DataLoader(dataset, batch_size=None, num_workers=0, shuffle=False)


def prepare_data_splits(
    config: DataConfig,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build deterministic train/validation/test loaders."""
    train_batch_size, validation_batch_size, test_batch_size = _batch_sizes(config)
    validation_configs = config.validation_configs
    final_test_configs = config.test_configs
    if validation_configs is None:
        validation_configs = config.test_configs
        final_test_configs = []

    max_seed = 2 ** 32
    third = max_seed // 3
    train_seeds = _segment_seeds(config.seed, len(config.train_configs), 0, third)
    validation_seeds = _segment_seeds(
        config.seed + 1, len(validation_configs), third, 2 * third
    )
    test_seeds = _segment_seeds(
        config.seed + 2, len(final_test_configs), 2 * third, max_seed
    )
    factory_kwargs = {"cache_dir": config.cache_dir, "force_cache": config.force_cache}
    return (
        _loader(config.train_configs, train_seeds, train_batch_size, factory_kwargs),
        _loader(validation_configs, validation_seeds, validation_batch_size, factory_kwargs),
        _loader(final_test_configs, test_seeds, test_batch_size, factory_kwargs),
    )


def prepare_data(config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    """Backward-compatible two-loader API returning train plus validation."""
    train_loader, validation_loader, _ = prepare_data_splits(config)
    return train_loader, validation_loader


def dataloader_fingerprint(loader: Optional[DataLoader]) -> str | None:
    """Hash the materialized examples behind one synthetic-data loader."""
    if loader is None:
        return None
    dataset = loader.dataset
    segments = getattr(dataset, "segments", None)
    if segments is None:
        raise TypeError("cannot fingerprint a loader whose dataset exposes no segments")

    digest = hashlib.sha256()
    for index, segment in enumerate(segments):
        digest.update(index.to_bytes(8, "big"))
        for name, tensor in (("inputs", segment.inputs), ("labels", segment.labels)):
            value = tensor.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("utf-8"))
            digest.update(json.dumps(list(value.shape)).encode("utf-8"))
            digest.update(value.numpy().tobytes(order="C"))
        digest.update(
            json.dumps(segment.slices or {}, sort_keys=True, default=str).encode("utf-8")
        )
    return digest.hexdigest()


def prepare_continuous_data_splits(
    config: DataConfig,
    embeddings: torch.Tensor,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    train_batch_size, validation_batch_size, test_batch_size = _batch_sizes(config)
    validation_configs = config.validation_configs
    final_test_configs = config.test_configs
    if validation_configs is None:
        validation_configs = config.test_configs
        final_test_configs = []

    max_seed = 2 ** 32
    third = max_seed // 3
    train_seeds = _segment_seeds(config.seed, len(config.train_configs), 0, third)
    validation_seeds = _segment_seeds(
        config.seed + 1, len(validation_configs), third, 2 * third
    )
    test_seeds = _segment_seeds(
        config.seed + 2, len(final_test_configs), 2 * third, max_seed
    )


    def with_embeddings(configs):
        return [cfg.model_copy(update={"embeddings": embeddings}) for cfg in configs]

    factory_kwargs = {"cache_dir": None, "force_cache": False}
    return (
        _loader(with_embeddings(config.train_configs), train_seeds,
                train_batch_size, factory_kwargs),
        _loader(with_embeddings(validation_configs), validation_seeds,
                validation_batch_size, factory_kwargs),
        _loader(with_embeddings(final_test_configs), test_seeds,
                test_batch_size, factory_kwargs),
    )


def prepare_continuous_data(
    config: DataConfig,
    embeddings: torch.Tensor,
) -> Tuple[DataLoader, DataLoader]:
    """Backward-compatible continuous-data two-loader API."""
    train_loader, validation_loader, _ = prepare_continuous_data_splits(config, embeddings)
    return train_loader, validation_loader


class _SyntheticDataset(Dataset):
    """Simple torch dataset that returns batches instead of individual examples."""
    def __init__(self, segments: List[DataSegment], batch_size: int):
        self.segments = segments
        self.batch_size = batch_size
        self.batches = [
            (segment_idx, batch_start)
            for segment_idx, segment in enumerate(self.segments)
            for batch_start in range(0, len(segment), self.batch_size)
        ]

    def __getitem__(self, batch_idx: int):
        segment_idx, batch_start = self.batches[batch_idx]
        segment = self.segments[segment_idx]
        slc = slice(batch_start, batch_start + self.batch_size)

        slices = [segment.slices if segment.slices is not None else {}] * self.batch_size
        return segment.inputs[slc], segment.labels[slc], slices

    def __len__(self):
        return len(self.batches)
