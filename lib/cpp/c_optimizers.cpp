#include "c_optimizers.h"

SGD::SGD(std::vector<std::shared_ptr<Parameter>> p, double lr)
    : params(std::move(p)), learning_rate(lr) {}


void SGD::step() {
    for (auto& p : params) {
        p->param -= learning_rate * p->grad;
    }
}

void SGD::zero_grad() {
    for (auto& p : params) {
        p->grad = 0.0;
    }
}
