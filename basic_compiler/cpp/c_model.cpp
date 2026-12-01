#include "c_model.h"
#include <numeric>
#include <iostream>

NN::NN(int n_inputs, int n_hidden, int n_outputs, unsigned int seed)
    : n_inputs(n_inputs), n_hidden(n_hidden), n_outputs(n_outputs), rng(seed) {
    initialize_weights();
}

void NN::initialize_weights() {
    std::uniform_real_distribution<double> dist(-0.2, 0.2);

    Tensor2D layer1_weights;
    for (int i = 0; i < n_inputs; ++i) {
        Tensor1D row;
        for (int j = 0; j < n_hidden; ++j) {
            row.push_back(std::make_shared<Parameter>(dist(rng)));
        }
        layer1_weights.push_back(row);
    }
    parameters_2d["layer1_weights"] = layer1_weights;

    Tensor1D hidden_bias;
    for (int i = 0; i < n_hidden; ++i) {
        hidden_bias.push_back(std::make_shared<Parameter>(0.0f));
    }
    parameters_1d["hidden_bias"] = hidden_bias;

    Tensor2D layer2_weights;
    for (int i = 0; i < n_hidden; ++i) {
        Tensor1D row;
        for (int j = 0; j < n_outputs; ++j) {
            row.push_back(std::make_shared<Parameter>(dist(rng)));
        }
        layer2_weights.push_back(row);
    }
    parameters_2d["layer2_weights"] = layer2_weights;
}

Tensor1D NN::forward_pass(const std::vector<double>& inputs) const {
    const auto& layer1_weights = parameters_2d.at("layer1_weights");
    const auto& hidden_bias = parameters_1d.at("hidden_bias");
    const auto& layer2_weights = parameters_2d.at("layer2_weights");

    Tensor1D hidden_preactivations;
    for (int i = 0; i < n_hidden; ++i) {
        auto preactivation = hidden_bias[i];
        for (int j = 0; j < n_inputs; ++j) {
            auto input_param = std::make_shared<Parameter>(inputs[j]);
            auto weight = layer1_weights[j][i];
            preactivation = add(preactivation, mul(input_param, weight));
        }
        hidden_preactivations.push_back(preactivation);
    }

    Tensor1D hidden_activations;
    for (const auto& h : hidden_preactivations) {
        hidden_activations.push_back(relu(h));
    }

    Tensor1D output;
    for (int i = 0; i < n_outputs; ++i) {
        auto out_val = std::make_shared<Parameter>(0.0f);
        for (int j = 0; j < n_hidden; ++j) {
             auto weight = layer2_weights[j][i];
             out_val = add(out_val, mul(hidden_activations[j], weight));
        }
        output.push_back(out_val);
    }
    return output;
}

std::vector<std::shared_ptr<Parameter>> NN::get_params() {
    std::vector<std::shared_ptr<Parameter>> params;
    
    for (const auto& row : parameters_2d.at("layer1_weights")) {
        params.insert(params.end(), row.begin(), row.end());
    }
    
    const auto& hidden_bias = parameters_1d.at("hidden_bias");
    params.insert(params.end(), hidden_bias.begin(), hidden_bias.end());

    for (const auto& row : parameters_2d.at("layer2_weights")) {
        params.insert(params.end(), row.begin(), row.end());
    }

    return params;
}

void NN::zero_grad() {
    for (auto& p : get_params()) {
        p->grad = 0.0;
    }
}

Tensor1D NN::operator()(const std::vector<double>& inputs) const {
    return forward_pass(inputs);
}

void NN::set_params(const std::vector<std::shared_ptr<Parameter>>& params) {
    auto model_params = this->get_params();
    if (params.size() != model_params.size()) {
        throw std::runtime_error("Mismatched parameter count for set_params");
    }
    for (size_t i = 0; i < params.size(); ++i) {
        model_params[i]->param = params[i]->param;
    }
}