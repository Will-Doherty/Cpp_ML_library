#include <vector>
#include <cmath>
#include <unordered_map>
#include <string>
#include <utility>
#include <random>
#include <iostream>
#include "c_data.h"

DataPair generate_regression_problem(int n_instances, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist_x(-10.0f, 10.0f);
    std::uniform_real_distribution<double> dist_noise(-0.1f, 0.1f);
    const double a = 1.0f, b = 3.0f, c = 9.0f;

    DataPair data;
    data.reserve(n_instances);
    for (int i = 0; i < n_instances; ++i) {
        double x = dist_x(rng);
        double y = a*x*x + b*x + c + dist_noise(rng);
        data.emplace_back(std::vector<double>{x}, std::vector<double>{y});
    }
    return data;
}