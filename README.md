This is a small neural net library, including an autodiff engine, with computations implemented in C++ and called from Python.

## Build and run

From the repository root, run the following commands. They build the `basic_compiler._C` extension and run the training example.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build --config Release
python3 main.py
```

The example prints the initial validation loss, the training and validation losses for each epoch, and the final test loss.
