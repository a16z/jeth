#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage
  build-jeth-guest.sh --layout FILE OUTPUT_ELF

FILE must be a JSON object with these unsigned 64-bit integer fields:
  advice_start, advice_length, output_start, output_size,
  heap_capacity, stack_size, stack_canary_size, ram_start

The build uses the pinned RV64 guest toolchain, Clang with RISC-V support,
llvm-ar, and Python 3. It enables custom-0 Keccak and Xbigint.
Each build attempt clears OUTPUT_ELF and writes it after the build succeeds.
EOF
}

if [[ $# == 1 && $1 == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 3 || $1 != --layout ]]; then
    usage >&2
    exit 2
fi

layout=$2
output=$3
if [[ -e $output && $output -ef $layout ]]; then
    printf 'OUTPUT_ELF %s is the layout file\n' "$output" >&2
    exit 2
fi
rm -f -- "$output"
if [[ ! -f $layout || ! -r $layout ]]; then
    printf 'Cannot read layout file %s\n' "$layout" >&2
    exit 2
fi
[[ $layout = /* ]] || layout=$PWD/$layout

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/jeth-guest.XXXXXX")
[[ $build_dir = /* ]] || build_dir=$PWD/$build_dir
trap 'rm -rf -- "$build_dir"' EXIT

JETH_GUEST_LAYOUT_FILE="$layout" \
CARGO_TARGET_DIR="$build_dir/target" \
CARGO_BUILD_BUILD_DIR="$build_dir/build" \
    bash "$repo_root/crates/rv64-guest/build.sh" --custom0-keccak --xbigint "$build_dir/guest.elf"

test -s "$build_dir/guest.elf"
# Stage beside the destination so the exact rename works across filesystems.
publish_dir=$(mktemp -d "$(dirname -- "$output")/.jeth-guest.XXXXXX")
trap 'rm -rf -- "$build_dir" "$publish_dir"' EXIT
cp -p -- "$build_dir/guest.elf" "$publish_dir/guest.elf"
python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$publish_dir/guest.elf" "$output"
