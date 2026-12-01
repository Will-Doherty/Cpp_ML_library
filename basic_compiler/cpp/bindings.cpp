#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "c_data.h"
#include "c_loss_functions.h"
#include "c_model.h"
#include "c_autodiff.h"
#include "c_optimizers.h"
#include "c_evaluation.h"

namespace py = pybind11;

PYBIND11_MODULE(_C, m) {
    m.doc() = "C++ bindings for basic_compiler";

    m.def("generate_regression_problem", &generate_regression_problem,
          py::arg("n_instances"), py::arg("seed") = 0);
    m.def("mse_loss", static_cast<ParameterPtr (*)(const std::vector<ParameterPtr>&, const std::vector<double>&)>(&mse_loss), py::arg("output"), py::arg("target"));

    py::class_<Parameter, std::shared_ptr<Parameter>>(m, "Parameter")
        .def(py::init<double>(), py::arg("p"))
        .def_readwrite("param", &Parameter::param)
        .def_readwrite("grad", &Parameter::grad)
        .def("backward", &Parameter::backward)
        .def("item", &Parameter::item)
        .def("__repr__", [](const Parameter &p) {
            return "Parameter(data=" + std::to_string(p.param) + ", grad=" + std::to_string(p.grad) + ")";
        });

    m.def("add", &add, "Adds two parameters");
    m.def("mul", &mul, "Multiplies two parameters");
    m.def("relu", &relu, "Applies ReLU activation to a parameter");

    py::class_<NN>(m, "NN")
        .def(py::init<int, int, int, unsigned int>(),
             py::arg("n_inputs"), py::arg("n_hidden"), py::arg("n_outputs"), py::arg("seed"))
        .def("forward_pass", &NN::forward_pass, py::arg("inputs"))
        .def("get_params", &NN::get_params)
        .def("zero_grad", &NN::zero_grad)
        .def("set_params", &NN::set_params, py::arg("params"))
        .def("__call__", &NN::forward_pass, py::arg("inputs"));

    m.def("test_model", &test_model, py::arg("model"), py::arg("data"));

    py::class_<SGD>(m, "SGD")
        .def(py::init<std::vector<std::shared_ptr<Parameter>>, double>(),
             py::arg("params"), py::arg("lr"))
        .def("step", &SGD::step)
        .def("zero_grad", &SGD::zero_grad);
}