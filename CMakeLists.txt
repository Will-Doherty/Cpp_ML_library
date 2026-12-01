cmake_minimum_required(VERSION 3.26)
project(basic_compiler LANGUAGES CXX)

option(BUILD_PYTHON_BINDINGS "Build the Python extension" ON)

add_library(basic_training STATIC
  basic_compiler/cpp/c_data.cpp
  basic_compiler/cpp/c_loss_functions.cpp
  basic_compiler/cpp/c_autodiff.cpp
  basic_compiler/cpp/c_model.cpp
  basic_compiler/cpp/c_optimizers.cpp
  basic_compiler/cpp/c_evaluation.cpp
)

target_include_directories(basic_training PUBLIC basic_compiler/cpp)
target_compile_features(basic_training PUBLIC cxx_std_17)
set_target_properties(basic_training PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_PYTHON_BINDINGS)
  include(FetchContent)
  FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
    GIT_TAG v2.13.6
  )
  FetchContent_MakeAvailable(pybind11)

  pybind11_add_module(core basic_compiler/cpp/bindings.cpp)
  target_link_libraries(core PRIVATE basic_training)
  set_target_properties(core PROPERTIES
    OUTPUT_NAME "_C"
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/basic_compiler
  )
endif()
