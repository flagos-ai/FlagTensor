# Installing FlagTensor packages

FlagTensor is split into a backend-neutral Python package and NVIDIA native
packages:

- `python3-flagtensor`: Python operators and backend registration.
- `libflagtensor-nvidia`: CUDA C++ operator runtime and Triton kernel sources.
- `libflagtensor-nvidia-dev`: headers and CMake package files.
- `python3-flagtensor-nvidia`: optional Python bindings for the C++ runtime.

The native packages consume `libtriton-jit-nvidia` from the FlagOS package
repository. Their PyTorch, Triton, Python, and CUDA versions must match the
matrix used to build that runtime. The Debian build therefore uses each Ubuntu
suite's native Python (Python 3.10 on Ubuntu 22.04, Python 3.12 on Ubuntu 24.04)
with CUDA 12.8 and PyTorch 2.10+cu128, matching libtriton_jit.
The RPM build likewise matches its CUDA 12.6 / Python 3.9 / PyTorch 2.8 /
Triton 3.4 ABI matrix.

GPU-enabled PyTorch and Triton remain vendor runtime dependencies. They are not
replaced with distro `python3-torch`, which is generally CPU-only. On the DEB
target, matplotlib is kept as an optional report dependency from the matching
Python environment rather than a mandatory binary package dependency.

For pre-publication validation, place the runtime and development packages from
libtriton_jit CI under `packaging/debian/local-deps/` or
`packaging/rpm/local-deps/`. These binary files are ignored by Git; normal CI
installs the same packages from FlagOS Nexus.
