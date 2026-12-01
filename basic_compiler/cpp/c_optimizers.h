#pragma once
#include <vector>
#include <memory>
#include "c_autodiff.h"

struct SGD {
    std::vector<std::shared_ptr<Parameter>> params;
    double learning_rate;

    SGD(std::vector<std::shared_ptr<Parameter>> p, double lr);

    void step();
    void zero_grad();
};
