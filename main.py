import random

from basic_compiler._C import NN, generate_regression_problem, test_model
from basic_compiler.python.configs import ModelConfig, TrainingConfig
from basic_compiler.python.data import split_dataset
from basic_compiler.python.training import train

if __name__ == "__main__":
    model_cfg, training_cfg = ModelConfig(), TrainingConfig()
    seed = training_cfg.random_seed
    data = generate_regression_problem(training_cfg.n_data_instances, seed)
    rng = random.Random(seed)
    training_data, validation_data, test_data = split_dataset(data, rng, training_cfg)
    model = NN(model_cfg.n_inputs, model_cfg.n_hidden, model_cfg.n_outputs, seed)
    print(f"Initial validation half-MSE: {test_model(model, validation_data):.2f}")
    trained_model = train(model, training_data, validation_data, training_cfg)
    print(f"Test half-MSE: {test_model(trained_model, test_data):.2f}")
