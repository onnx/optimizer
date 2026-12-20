<!--
SPDX-FileCopyrightText: ONNX Project Contributors

SPDX-License-Identifier: Apache-2.0
-->

# ONNX Optimizer

[![PyPI version](https://img.shields.io/pypi/v/onnxoptimizer.svg)](https://pypi.org/project/onnxoptimizer/)
[![PyPI license](https://img.shields.io/pypi/l/onnxoptimizer.svg)](https://pypi.org/project/onnxoptimizer/)
[![Build and Test](https://github.com/onnx/optimizer/actions/workflows/build-and-test.yml/badge.svg?branch=main)](https://github.com/onnx/optimizer/actions/workflows/build-and-test.yml)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/onnx/optimizer/pulls)

ONNX Optimizer provides reusable, backend-independent optimization passes for
ONNX models. Its C++ core works on the ONNX intermediate representation (IR)
and is exposed through Python, C++, and C APIs.

The optimizer applies an ordered list of caller-selected passes. It is intended
for transformations that can be expressed using ONNX graph information alone;
optimizations that depend on a particular runtime or hardware target belong in
the corresponding backend.

The optimizer APIs are currently experimental and may change.

If you want to understand the implementation or contribute a pass, start with
the [optimizer internals and pass contribution guide](docs/optimizer-internals.md).

## Installation

ONNX Optimizer requires Python 3.10 or newer. Install the released package from
PyPI:

```bash
python -m pip install onnxoptimizer
```

## Python API

Load a model, select passes, and optimize it:

```python
import onnx
import onnxoptimizer

model = onnx.load("input.onnx")
passes = ["eliminate_identity", "eliminate_deadend"]
optimized = onnxoptimizer.optimize(model, passes)

onnx.checker.check_model(optimized)
onnx.save(optimized, "optimized.onnx")
```

If `passes` is omitted, `optimize()` uses the fuse and elimination passes
returned by `get_fuse_and_elimination_passes()`. Passes run in the supplied
order. Set `fixed_point=True` to repeat partial passes while they continue to
change the graph.

Inspect the available pass names with:

```python
import onnxoptimizer

print(onnxoptimizer.get_available_passes())
print(onnxoptimizer.get_fuse_and_elimination_passes())
```

### Large models

Protobuf cannot serialize a model larger than 2 GB in one piece. For such
models, `optimize()` saves the model with its tensors as external data in
temporary files, optimizes it from those files, and returns the result with
its external data loaded. The command-line tool also writes its output with
external data when the model is too large for a single file.

## Command-line interface

The installed package provides the `onnxoptimizer` command. The module form is
equivalent:

```bash
onnxoptimizer input.onnx optimized.onnx
python -m onnxoptimizer input.onnx optimized.onnx
```

By default, the command runs the fuse and elimination passes and performs ONNX
shape inference after optimization. Common options include:

```text
--print_all_passes
--print_fuse_elimination_passes
-p [PASS ...], --passes [PASS ...]
--fixed_point
--skip_infer_shapes
```

Run `onnxoptimizer --help` for the complete command-line help.

## C++ and C APIs

The C++ API is declared in `onnxoptimizer/optimize.h`
(`onnx::optimization::Optimize` and `OptimizeFixed`), and the C API in
`onnxoptimizer/c_api/onnxoptimizer_c_api.h`.
[`examples/onnx_optimizer_exec.cpp`](examples/onnx_optimizer_exec.cpp) is a
small program that loads a model, applies the fuse and elimination passes, and
saves the result; it is built as the `onnx_optimizer_exec` CMake target.

## Build from source

Clone the repository with its pinned ONNX submodule, then install it in editable
mode:

```bash
git clone --recursive https://github.com/onnx/optimizer.git onnxoptimizer
cd onnxoptimizer
python -m pip install -e .
```

The build requires a C++17 compiler. The Python build configuration installs
its CMake and protobuf build dependencies automatically.

## Development

With the editable install from [Build from source](#build-from-source), run
the Python tests:

```bash
python -m pip install pytest pytest-xdist
python -m pytest
```

Some tests also use `torch` and `torchvision` when they are installed.

Linting, type checking, and C++ formatting use the tool versions pinned in
`pixi.toml`, the same ones CI uses. With [pixi](https://pixi.sh) installed:

```bash
pixi run lint
pixi run typecheck
pixi run clang-format-check path/to/changed_file.cc
```

To build and test the standalone C++ targets:

```bash
cmake -DONNX_BUILD_TESTS=ON -B build -S .
cmake --build build
ctest --test-dir build --output-on-failure
```

The main implementation areas are:

- `onnxoptimizer/passes/`: optimization passes and pass utilities;
- `onnxoptimizer/pass_registry.*`: built-in pass registration;
- `onnxoptimizer/pass_manager.*`: ordered and fixed-point scheduling;
- `onnxoptimizer/optimize.*`: public C++ optimization entry points;
- `onnxoptimizer/c_api/`: C interface;
- `onnxoptimizer/test/` and `tests/`: Python and C++ tests.

Feature proposals and bugs are tracked in the
[GitHub issue tracker](https://github.com/onnx/optimizer/issues). Contributions
should preserve ONNX model semantics, public graph interfaces, and
compatibility across Linux, macOS, and Windows.

Every commit in a pull request needs a
[Developer Certificate of Origin](https://developercertificate.org/) sign-off.
Create commits with `git commit -s`.

## Related projects

- [ONNX Simplifier](https://github.com/onnxsim/onnxsim) combines graph
  optimization with shape inference, constant folding, and correctness checks.

## Code of Conduct

Participation in this project is governed by the
[ONNX Open Source Code of Conduct](https://onnx.ai/codeofconduct.html).
