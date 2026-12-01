#pragma once

#include <vector>
#include <memory>
#include <functional>
#include <string>
#include <algorithm>

struct Parameter : std::enable_shared_from_this<Parameter> {
    double param;
    double grad;
    std::vector<std::shared_ptr<Parameter>> _prev;
    std::function<void(double)> _backwards;

    Parameter(double p, std::vector<std::shared_ptr<Parameter>> children = {});

    void backward();
    double item();
};

std::shared_ptr<Parameter> add(std::shared_ptr<Parameter> self, std::shared_ptr<Parameter> other);
std::shared_ptr<Parameter> mul(std::shared_ptr<Parameter> self, std::shared_ptr<Parameter> other);
std::shared_ptr<Parameter> relu(std::shared_ptr<Parameter> self);
