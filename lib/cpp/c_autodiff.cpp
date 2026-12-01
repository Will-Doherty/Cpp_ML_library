#include "c_autodiff.h"
#include <algorithm>

Parameter::Parameter(double p, std::vector<std::shared_ptr<Parameter>> children)
    : param(p), grad(0.0), _prev(children), _backwards([](double) {}) {}

void Parameter::backward() {
    std::vector<std::shared_ptr<Parameter>> topological_ordering;
    std::vector<std::shared_ptr<Parameter>> visited;
    std::function<void(std::shared_ptr<Parameter>)> build_topo =
        [&](std::shared_ptr<Parameter> v) {
        auto it = std::find(visited.begin(), visited.end(), v);
        if (it == visited.end()) {
            visited.push_back(v);
            for (const auto& child : v->_prev) {
                build_topo(child);
            }
            topological_ordering.push_back(v);
        }
    };
    build_topo(shared_from_this());

    this->grad = 1.0;
    std::reverse(topological_ordering.begin(), topological_ordering.end());

    for (const auto& p : topological_ordering) {
        p->_backwards(p->grad);
    }
}

double Parameter::item() {
    return param;
}

std::shared_ptr<Parameter> add(std::shared_ptr<Parameter> self, std::shared_ptr<Parameter> other) {
    auto out = std::make_shared<Parameter>(self->param + other->param, std::vector<std::shared_ptr<Parameter>>{self, other});
    out->_backwards = [self, other](double grad) {
        self->grad += grad;
        other->grad += grad;
    };
    return out;
}

std::shared_ptr<Parameter> mul(std::shared_ptr<Parameter> self, std::shared_ptr<Parameter> other) {
    auto out = std::make_shared<Parameter>(self->param * other->param, std::vector<std::shared_ptr<Parameter>>{self, other});
    out->_backwards = [self, other](double grad) {
        self->grad += grad * other->param;
        other->grad += grad * self->param;
    };
    return out;
}

std::shared_ptr<Parameter> relu(std::shared_ptr<Parameter> self) {
    auto out = std::make_shared<Parameter>(std::max(0.0, self->param), std::vector<std::shared_ptr<Parameter>>{self});
    out->_backwards = [self](double grad) {
        self->grad += (self->param > 0) * grad;
    };
    return out;
}
