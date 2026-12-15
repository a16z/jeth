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
        *) break ;;
    esac
    shift
done
guest_features+=(--features "$features")
if (( $# != 1 )); then
    echo "usage: build.sh [--custom0-keccak] [--xbigint] OUTPUT_ELF" >&2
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
guest_flags="$remap -C panic=abort -C target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr,+unaligned-scalar-mem -C relocation-model=static -C code-model=medium -C link-arg=-T${guest_sources}/link.ld -C link-arg=--no-relax -C link-arg=--nmagic --cfg sha2_backend=\"soft\""
cd -- "$guest_sources"
RUSTC_BOOTSTRAP=1 RUSTFLAGS="$guest_flags" cargo +1.99.1 build \
    --manifest-path Cargo.toml --locked --release "${guest_features[@]}" \
    --target riscv64imac-unknown-none-elf -Zbuild-std=core,alloc \
    -Zbuild-std-features=compiler-builtins-mem
guest_elf=$CARGO_TARGET_DIR/riscv64imac-unknown-none-elf/release/ethereum-block-guest
# Jump fusion turns on only where the instruction table and the gate in
# revm-interpreter's fusion::matches hold the same copy of each of its six
# handlers. Refuse an ELF with a second copy of any of them.
handlers=$("${NM:-llvm-nm}" --demangle "$guest_elf" |
    grep -E ' revm_interpreter::instructions::(control::jump|control::jumpi|control::jumpdest|fusion::push2|fusion::test_jump::<false|fusion::test_jump::<true)[:,]' |
    sed -E 's/^[0-9a-f]+ . //; s/::<(false|true),.*/ \1/; s/::<.*//' | sort)
if [[ $(uniq <<< "$handlers" | wc -l) -ne 6 || -n $(uniq -d <<< "$handlers") ]]; then
    printf 'jump fusion needs one copy of each handler; found:\n%s\n' "$handlers" >&2
    exit 1
fi
# In a custom major opcode, the ELF must use exactly Jolt's success word and the
# custom-0 words that its flags enable (README, "Custom instructions"). The code
# has no compressed instructions, so every 4-byte word of .text is one instruction.
allowed=(0000305b)
[[ ,$features, == *,custom0-keccak,* ]] && allowed+=(c200000b c200100b)
[[ ,$features, == *,xbigint,* ]] && allowed+=(c400000b c400100b c400200b c400300b c400400b c400500b c400600b c400700b c600000b c600100b)
text=$CARGO_TARGET_DIR/guest-text.bin
"${OBJCOPY:-llvm-objcopy}" -O binary --only-section=.text "$guest_elf" "$text"
custom=$(od -An -v -tx1 "$text" | tr -s ' ' '\n' | grep . | paste - - - - |
    awk '{ print $4 $3 $2 $1 }' | grep -E '(0b|8b|2b|ab|5b|db|7b|fb)$' | sort -u || true)
rm -f -- "$text"
expected=$(printf '%s\n' "${allowed[@]}" | sort -u)
if [[ $custom != "$expected" ]]; then
    printf 'custom instructions differ from the guest contract\nexpected:\n%s\nfound:\n%s\n' "$expected" "$custom" >&2
    exit 1
fi
cp -- "$guest_elf" "$guest_output"
