#pragma once

#include "c_autodiff.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <random>

using Tensor1D = std::vector<std::shared_ptr<Parameter>>;
using Tensor2D = std::vector<Tensor1D>;

class NN {
public:
    NN(int n_inputs, int n_hidden, int n_outputs, unsigned int seed);

    void initialize_weights();
    Tensor1D forward_pass(const std::vector<double>& inputs) const;
    std::vector<std::shared_ptr<Parameter>> get_params();
    void zero_grad();
    void set_params(const std::vector<std::shared_ptr<Parameter>>& params);
    Tensor1D operator()(const std::vector<double>& inputs) const;

private:
    int n_inputs;
    int n_hidden;
    int n_outputs;
    std::mt19937 rng;

    std::unordered_map<std::string, Tensor2D> parameters_2d;
    std::unordered_map<std::string, Tensor1D> parameters_1d;
};
