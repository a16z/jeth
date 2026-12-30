# rv64-guest

A bare-metal RV64IM guest that validates one Ethereum block with `jeth-core`'s portable path. It needs no zkVM SDK and requires a tracer that implements its memory map and the Jolt halt instructions.

The host supplies the memory profile in `JETH_GUEST_LAYOUT` at build time.
The linker places the program at `ram_start`. The guest reads the postcard-framed
block at `advice_start` and writes the state root, block hash and little-endian
gas usage at `output_start`. The final eight output bytes hold the phase (1 decode,
2 recover signers, 3 validate, 4 witness reveal, 5 post-state root, 0 done).
After writing the validated output and clearing the phase word, the guest executes
`jolt.success` (`0x0000305B`). A panic or an unexpected return from `guest_main` executes `ebreak`.

The heap begins above the stack. The allocator reserves space
from this arena until the guest exits. It can resize the most recent allocation
in place and does not reclaim freed blocks. If an allocation does not fit,
the allocator returns null. An infallible allocation that exhausts the heap reaches the panic handler.

`src/mem.rs` defines `memcpy`, `memmove`, `memset`, `memcmp` and `bcmp` on unaligned 8-byte words, which the build's Zicclsm target (`+unaligned-scalar-mem`) runs as one row each. They replace the byte loops of `compiler_builtins`.

Build with the pinned toolchain in `rust-toolchain.toml` and its `rust-src`
component. The signature backend also needs Clang with RISC-V target support
and `llvm-ar` to archive the guest objects, and `build.sh` runs `llvm-nm` (or
`$NM`) on the ELF. The build finds all three on `PATH` by default.
Set `CC_riscv64imac_unknown_none_elf` or `AR_riscv64imac_unknown_none_elf` to
select different binaries. On macOS, put upstream LLVM
ahead of Apple Clang on `PATH`. With Homebrew LLVM, run
`export PATH="$(brew --prefix llvm)/bin:$PATH"`.

```bash
# Run the layout command against the binary-jolt checkout used by the host.
export JETH_GUEST_LAYOUT="$(cargo run --locked -q --manifest-path "$jolt/Cargo.toml" -p binary-jolt-recursion --bin ethblock_memory)"
CARGO_TARGET_DIR=target/rv64-guest crates/rv64-guest/build.sh guest.elf
```

`build.sh` remaps absolute source paths, so the ELF is byte-identical from any checkout with the same Rust and C toolchains.

Every build enables jump fusion in the vendored `revm-interpreter` (`push-jump-fusion`): `PUSH2 JUMP`, `PUSH2 JUMPI`, `ISZERO PUSH2 JUMPI` and `EQ PUSH2 JUMPI` each run as one dispatch. The interpreter turns fusion on only when the instruction table holds the same function as the gate in `fusion::matches` for each of six handlers, so `build.sh` refuses an ELF with a second copy of any of them.

To use the custom-0 Keccak instructions, pass `--custom0-keccak` before the output path. This enables `alloy-primitives/native-keccak`, which `src/keccak.rs` implements on binary Jolt's sponge words `0xc200000b` (25-lane permutation) and `0xc200100b` (XOR 17 message lanes, then permute), with 8-aligned pointers in `a0` and `a1` and zero instruction register fields. The message itself may have any alignment.

To count the proposed Xmem calls in the threaded interpreter, pass `--xmem`.
On bare-metal RV64, `DUP1` through `DUP16` copy four 64-bit words in one
instruction. `SWAP1` through `SWAP16` exchange two 256-bit values. The handlers
still check gas and stack bounds and dispatch the next opcode.

This flag is for the Binary Jolt `xmem_census` example. The current Binary Jolt
prover cannot prove a guest that executes these instructions. Omit it for normal builds.
The two custom-1 instructions use `rs1` and `rs2` for the addresses, `rd = x0`,
`funct3 = 3` and `funct7 = 0x79` for copy or `0x78` for exchange.

To run secp256k1 recovery and verification on the custom-0 Xbigint instructions, pass `--xbigint` before the output path. It combines with `--custom0-keccak`. The guest then uses the vendored `secp256k1-xbigint` crate under `crates/vendor` instead of libsecp256k1 for sender verification, `ECRECOVER` and EIP-7702 authorities. The four words are `0xc400000b` (`MULMOD` modulo the field prime `p`), `0xc400100b` (`INVMOD` modulo `p`), `0xc400200b` (`MULMOD` modulo the group order `n`) and `0xc400300b` (`INVMOD` modulo `n`). `MULMOD` takes operand pointers in `a0` and `a1` and the result pointer in `a2`. `INVMOD` takes the operand pointer in `a0` and the result pointer in `a1`. The same flag runs BN254 base-field arithmetic on `0xc600000b` (`MULMOD` modulo the BN254 base prime `q`) and `0xc600100b` (`INVMOD` modulo `q`): the patched `ark-ff` uses them for the BN254 pairing, and `src/crypto/bn254/g1.rs` uses them for `ECADD` and `ECMUL`. No input can reach `INVMOD` with an operand of zero, which would stop the trace. The resulting ELF runs only on a tracer with the Xbigint extension. The build still compiles libsecp256k1, so it still needs Clang.

Every build checks the KZG point evaluation (`0x0a`) in `src/crypto/kzg.rs` as e(C − [y]G1 + [z]π, −G2) · e(π, [τ]G2) = 1, so both G2 arguments are fixed and prepared once per run.

`just rv64-guest` at the repository root runs the host tests of the guest and of `secp256k1-xbigint`, then builds the default ELF and the `--custom0-keccak --xbigint` ELF that binary Jolt runs. It needs `JETH_GUEST_LAYOUT` (or `JETH_GUEST_LAYOUT_FILE`) and the LLVM tools above.
