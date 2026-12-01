#include "c_evaluation.h"
#include "c_loss_functions.h"
#include <vector>
#include <numeric> // Required for std::accumulate

double test_model(const NN &model, const DataPair &data) {
    if (data.empty()) {
        return 0.0;
    }

    double total_loss = 0.0;
    for (const auto& instance : data) {
        const auto& x = instance.first;
        const auto& y = instance.second;

        // Ensure input vector is not empty to avoid access errors
        if (x.empty()) continue;

        auto output = model.forward_pass(x);
        total_loss += mse_loss(output, y)->item();
    }
    return total_loss / data.size();
}
