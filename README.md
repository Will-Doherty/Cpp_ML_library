This is a small neural net library, including an autodiff engine, with computations implemented in C++ and called from Python.

## Build and run

With Python 3.12 and CMake 3.26 or newer, run these commands from the repository root. They build the `lib._C` extension and run the training example.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DPYBIND11_FINDPYTHON=ON -DPython_EXECUTABLE="$(command -v python3.12)"
cmake --build build --config Release
python3.12 main.py
```

The example prints the initial validation loss, the training and validation losses for each epoch, and the final test loss.
