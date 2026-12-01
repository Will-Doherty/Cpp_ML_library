from dataclasses import dataclass


@dataclass(slots=True)
class ModelConfig:
    n_inputs = 1
    n_hidden = 8
    n_outputs = 1


@dataclass(slots=True)
class TrainingConfig:
    n_data_instances = 10000
    training_dataset_prop = 0.8
    validation_dataset_prop = 0.1
    test_dataset_prop = 0.1
    random_seed = 17
    grad_accum_steps = 32
    num_epochs = 10
    optimizer_learning_rate = 1e-6
