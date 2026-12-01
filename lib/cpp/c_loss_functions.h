#pragma once
#include <vector>
#include <memory>

struct Parameter;
using ParameterPtr = std::shared_ptr<Parameter>;

ParameterPtr mse_loss(const std::vector<ParameterPtr>& output,
                      const std::vector<double>& target);
