#include "c_loss_functions.h"
#include "c_autodiff.h"

#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>


ParameterPtr mse_loss(const std::vector<ParameterPtr>& output,
                      const std::vector<double>& target) {
    if (output.size() != target.size()) {
        throw std::runtime_error("Output and target must be the same size.");
    }

    ParameterPtr total_loss = std::make_shared<Parameter>(0.0);
    for (size_t i = 0; i < output.size(); ++i) {
        ParameterPtr target_param = std::make_shared<Parameter>(target[i]);
        ParameterPtr diff = add(output[i], mul(target_param, std::make_shared<Parameter>(-1.0)));
        ParameterPtr squared_diff = mul(diff, diff);
        total_loss = add(total_loss, squared_diff);
    }

    ParameterPtr inverse_n = std::make_shared<Parameter>(1.0 / output.size());
    ParameterPtr loss = mul(total_loss, inverse_n);
    ParameterPtr half = std::make_shared<Parameter>(0.5);
    loss = mul(loss, half);

    return loss;
}