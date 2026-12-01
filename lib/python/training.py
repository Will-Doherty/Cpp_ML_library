from time import perf_counter

from .._C import SGD, mse_loss, test_model


def train(model, training_data, validation_data, t_cfg):
    optimizer = SGD(model.get_params(), t_cfg.optimizer_learning_rate)
    training_size = len(training_data)
    start_time = perf_counter()
    for epoch in range(1, t_cfg.num_epochs + 1):
        total_loss = 0.0
        for i, (x, y) in enumerate(training_data, start=1):
            output = model.forward_pass(x)
            loss = mse_loss(output, y)
            loss.backward()
            total_loss += loss.item()
            if i % t_cfg.grad_accum_steps == 0 or i == training_size:
                optimizer.step()
                optimizer.zero_grad()

        validation_loss = test_model(model, validation_data)
        print(
            f"Epoch {epoch} training half-MSE: {total_loss / training_size:.2f}, "
            f"validation half-MSE: {validation_loss:.2f}"
        )

    print(f"Training time: {perf_counter() - start_time:.2f}s")
    return model
