import random
from typing import List, Tuple
import math
from .configs import TrainingConfig

Dataset = List[Tuple[List[float], List[float]]]


def split_dataset(data: Dataset, rng: random.Random, t_cfg: TrainingConfig) -> Tuple[Dataset, Dataset, Dataset]:
    """Create a training, validation, and test split"""
    props = (
        t_cfg.training_dataset_prop,
        t_cfg.validation_dataset_prop,
        t_cfg.test_dataset_prop,
    )
    if not math.isclose(sum(props), 1.0, abs_tol=1e-9):
        raise ValueError("training + validation + test proportions must sum to 1.0")

    n = len(data)
    indices = list(range(n))
    rng.shuffle(indices)

    sizes = [int(p * n) for p in props]
    remainder = n - sum(sizes)
    for i in range(remainder):
        sizes[i] += 1

    n_train, n_val, _ = sizes

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    training_data    = [data[i] for i in train_idx]
    validation_data  = [data[i] for i in val_idx]
    test_data        = [data[i] for i in test_idx]

    return training_data, validation_data, test_data
