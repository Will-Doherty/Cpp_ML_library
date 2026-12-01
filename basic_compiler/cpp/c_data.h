#pragma once
#include <vector>

using DataPair = std::vector<std::pair<std::vector<double>, std::vector<double>>>;
DataPair generate_regression_problem(int n_instances, unsigned int seed);