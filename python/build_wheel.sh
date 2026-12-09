#!/usr/bin/env bash
# Build the localfold wheel: the three native ports compiled for every current NVIDIA card, in one platform wheel.
#
#   bash python/build_wheel.sh [<out dir>]          (default python/dist)
#
# Needs nvcc (CUDA 13, what Colab compiles with: CUDA 12.8 mis-builds AF3 on sm_120), cuBLAS's headers, g++ and a Python with pip - and NO GPU.
# .github/workflows/wheel.yml runs it in pypa's manylinux_2_28 image, so the binaries need glibc 2.28 at most;
# that is checked here, as is the RPATH that finds pip's nvidia-cublas (CUDA 13) next to the package.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/.." && pwd)"
out="$(mkdir -p "${1:-$here/dist}" && cd "${1:-$here/dist}" && pwd)"
py="${PYTHON:-python3}"
# every card from a T4 (sm_75) to Blackwell (sm_100 B200, sm_120 RTX 50xx / RTX PRO 6000), and the newest's PTX for
# a card newer still (its driver compiles that on first launch)
archs="75 80 86 89 90 100 120"
# the binaries sit in site-packages/localfold/bin and pip puts CUDA 13 cuBLAS in site-packages/nvidia/cu13/lib
rpath='$ORIGIN/../../nvidia/cu13/lib'
# one port at a time: each compiles its architectures in parallel (nvcc --threads 0), and all at once would
# hold ~3x the memory of a CI runner's worth
for port in af3 af2 ef2 bioemu2; do
  bash "$repo/cuda/build.sh" --archs="$archs" --rpath="$rpath" "$port" || { tail -30 /tmp/localfold-cuda-build.log >&2; exit 1; }
done
bin="$here/localfold/bin"
rm -f "$bin"/cf-*
for port in af3 af2 ef2 bioemu2; do
  install -m 755 "$repo/cuda/cf-$port" "$bin/cf-$port"
  strip "$bin/cf-$port"             # (host symbols only: the device code is the fatbinary's data)
done
# cf-fetch: the featuriser binary under the name that runs its weight and CCD fetcher (no GPU, no cuBLAS)
install -m 755 "$repo/cuda/cpp/featurise/featurise" "$bin/cf-fetch"; strip "$bin/cf-fetch"
# what the wheel's tag promises: nothing newer than glibc 2.28, and cuBLAS found through the RPATH
for f in "$bin"/cf-*; do
  glibc="$(objdump -T "$f" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -1)"
  [ "$(printf '%s\n2.28\n' "$glibc" | sort -V | tail -1)" = 2.28 ] || { echo "$f needs glibc $glibc, past manylinux_2_28" >&2; exit 1; }
  [ "$(basename "$f")" = cf-fetch ] || readelf -d "$f" | grep -qF '$ORIGIN/../../nvidia/cu13/lib' || { echo "$f has no RPATH to nvidia-cublas (cu13)" >&2; exit 1; }
  if readelf -d "$f" | grep NEEDED | grep -q cupti; then echo "$f links CUPTI" >&2; exit 1; fi
  echo "$(basename "$f"): glibc $glibc, $(du -m "$f" | cut -f1) MB"
done
# the website `localfold serve` serves: tools/build_site.py's dist/, the page as Pages publishes it
python3 "$repo/tools/build_site.py" --skip-local-bundles > /dev/null
rm -rf "$here/localfold/site"; cp -R "$repo/dist" "$here/localfold/site"
echo "site: $(find "$here/localfold/site" -type f | wc -l | tr -d ' ') files, $(du -sm "$here/localfold/site" | cut -f1) MB"
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
"$py" -m pip wheel --no-deps -w "$work" "$here"
"$py" -m pip install -q "wheel>=0.40"
# (x86_64, or aarch64 - the same binaries for NVIDIA's ARM machines: GH200, GB200, DGX Spark)
plat="manylinux_2_28_$(uname -m)"
"$py" -m wheel tags --remove --python-tag py3 --abi-tag none --platform-tag "$plat" "$work"/localfold-*.whl
mv "$work"/localfold-*-py3-none-"$plat".whl "$out/"
ls -la "$out"/localfold-*.whl
