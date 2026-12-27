# Source this in Git Bash on Windows to use the portable toolchain: . scripts/env.sh
T="${LITHIUM_TOOLCHAIN:-$HOME/.lithium-toolchain}"
export PATH="$HOME/.cargo/bin:$T/llvm-mingw/bin:$T/py/Scripts:$PATH"
export CC=clang CXX=clang++ CMAKE_GENERATOR=Ninja
