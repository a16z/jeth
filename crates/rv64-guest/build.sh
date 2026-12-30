#!/usr/bin/env bash
set -euo pipefail
guest_sources=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${CARGO_TARGET_DIR:?set CARGO_TARGET_DIR}"
guest_features=(--no-default-features)
features=push-jump-fusion
while (( $# > 1 )); do
    case $1 in
        --custom0-keccak) features+=${features:+,}custom0-keccak ;;
        --xbigint) features+=${features:+,}xbigint ;;
        --xmem) features+=${features:+,}xmem ;;
        *) break ;;
    esac
    shift
done
guest_features+=(--features "$features")
if (( $# != 1 )); then
    echo "usage: build.sh [--custom0-keccak] [--xbigint] [--xmem] OUTPUT_ELF" >&2
    exit 2
fi
guest_output=$1
export CARGO_INCREMENTAL=0
repo_root=$(cd -- "$guest_sources/../.." && pwd)
cargo_home=${CARGO_HOME:-$HOME/.cargo}
sysroot=$(cd -- "$guest_sources" && rustc --print sysroot)
# Compile libsecp256k1 for the same bare-metal RV64IM ABI as the Rust guest.
export CC_riscv64imac_unknown_none_elf="${CC_riscv64imac_unknown_none_elf:-clang}"
export AR_riscv64imac_unknown_none_elf="${AR_riscv64imac_unknown_none_elf:-llvm-ar}"
export CFLAGS_riscv64imac_unknown_none_elf="${CFLAGS_riscv64imac_unknown_none_elf:+$CFLAGS_riscv64imac_unknown_none_elf }--target=riscv64-unknown-none-elf -march=rv64im -mabi=lp64 -mcmodel=medany -ffile-prefix-map=$repo_root=/jeth -ffile-prefix-map=$cargo_home=/cargo"
# Remap absolute source paths so the ELF is identical from any checkout.
remap="--remap-path-prefix=$repo_root=/jeth --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$sysroot=/rust"
guest_flags="$remap -C panic=abort -C target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr,+unaligned-scalar-mem,+relax -C relocation-model=static -C code-model=medium -C link-arg=-T${guest_sources}/link.ld -C link-arg=--nmagic --cfg sha2_backend=\"soft\""
cd -- "$guest_sources"
RUSTC_BOOTSTRAP=1 RUSTFLAGS="$guest_flags" cargo +1.99.1 build \
    --manifest-path Cargo.toml --locked --release "${guest_features[@]}" \
    --target riscv64imac-unknown-none-elf -Zbuild-std=core,alloc \
    -Zbuild-std-features=compiler-builtins-mem
guest_elf=$CARGO_TARGET_DIR/riscv64imac-unknown-none-elf/release/ethereum-block-guest
# Jump fusion turns on only where the instruction table and the gate in
# revm-interpreter's fusion::matches hold the same copy of each of its nine
# handlers. Refuse an ELF with a second copy of any of them.
handlers=$("${NM:-llvm-nm}" --demangle "$guest_elf" |
    grep -E ' revm_interpreter::instructions::(control::jump|control::jumpi|control::jumpdest|fusion::push2|fusion::push4|fusion::test_jump::<false|fusion::test_jump::<true|fusion::cmp_jump::<false|fusion::cmp_jump::<true)[:,]' |
    sed -E 's/^[0-9a-f]+ . //; s/::<(false|true),.*/ \1/; s/::<.*//' | sort)
if [[ $(uniq <<< "$handlers" | wc -l) -ne 9 || -n $(uniq -d <<< "$handlers") ]]; then
    printf 'jump fusion needs one copy of each handler; found:\n%s\n' "$handlers" >&2
    exit 1
fi
# Threaded dispatch likewise gates on one copy of each skipped fusion target
# checked in revm-interpreter's threaded::matches_threaded.
threaded_handlers=$("${NM:-llvm-nm}" --demangle "$guest_elf" |
    grep -E ' revm_interpreter::instructions::threaded::(op_add|op_mul|op_sub|op_bitand|op_shl|op_shr|op_calldataload|op_mload|op_mstore|op_push1_dispatch|op_dup::<[123]|op_swap::<[12])[:,]' |
    sed -E 's/^[0-9a-f]+ . //; s/::<([123]),.*/ \1/; s/::<.*//' | sort)
if [[ $(uniq <<< "$threaded_handlers" | wc -l) -ne 15 || -n $(uniq -d <<< "$threaded_handlers") ]]; then
    printf 'threaded dispatch needs one copy of each gated handler; found:\n%s\n' "$threaded_handlers" >&2
    exit 1
fi
cp -- "$guest_elf" "$guest_output"
