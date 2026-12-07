#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <LibTorch prefix> <GoogleTest source> <work directory>" >&2
  exit 2
fi

source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
torch_prefix=$(cd "$1" && pwd)
gtest_source=$(cd "$2" && pwd)
mkdir -p "$3"
work_root=$(cd "$3" && pwd)
build_root="$work_root/build"
install_root="$work_root/install"
expected_version=$(python3 -B "$source_root/scripts/validation/compatibility.py" \
  --file "$source_root/compatibility.json" --version upstream_stable_candidate)
if [ "$(cat "$torch_prefix/build-version")" != "$expected_version+cpu" ]; then
  echo "The LibTorch prefix must contain the declared upstream stable CPU build" >&2
  exit 2
fi

export LD_LIBRARY_PATH="$torch_prefix/lib"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
cmake -S "$source_root" -B "$build_root" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTorch_DIR="$torch_prefix/share/cmake/Torch" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_UPDATES_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$gtest_source" \
  -DJYPPX_LIUDING_BUILD_TESTS=ON \
  -DJYPPX_LIUDING_BUILD_CORE=ON \
  -DJYPPX_LIUDING_BUILD_OPTIM=ON \
  -DJYPPX_LIUDING_BUILD_DATA=OFF \
  -DJYPPX_LIUDING_BUILD_EXAMPLES=OFF \
  -DJYPPX_LIUDING_BUILD_EXPERIMENT=OFF \
  -DJYPPX_LIUDING_BUILD_INTEROP=OFF \
  -DJYPPX_LIUDING_BUILD_NN=OFF \
  -DJYPPX_LIUDING_BUILD_TOOLS=OFF \
  -DJYPPX_LIUDING_BUILD_TRAINING=OFF
cmake --build "$build_root" --parallel 2 --target \
  jyppx_test_core jyppx_test_optim_sgd_adapter jyppx_test_optim_adam_adapter jyppx_test_optim_adamw_adapter
ctest --test-dir "$build_root" --parallel 1 --output-on-failure --no-tests=error \
  -R '^(DeviceTest\.|TensorUtilsTest\.|(Sgd|Adam|AdamW)OptimizerAdapter(Cuda)?Test\.|SgdOptimizerCheckpointTest\.|ComponentDependencyGraph$|RepositoryHygiene$)'

cmake --install "$build_root" --prefix "$install_root"
cmake -S "$source_root/tests/install/component_consumer" -B "$work_root/consumer" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$build_root/CMakeCache.txt")" \
  -DCMAKE_PREFIX_PATH="$install_root" \
  -DTorch_DIR="$torch_prefix/share/cmake/Torch" \
  -DJYPPX_CONSUMER_COMPONENT=optim \
  -DJYPPX_EXPECTED_COMPONENTS=foundation,core,optim,all \
  -DJYPPX_ABSENT_COMPONENTS=training,models,sdk
cmake --build "$work_root/consumer" --parallel 2
ctest --test-dir "$work_root/consumer" --output-on-failure --no-tests=error
