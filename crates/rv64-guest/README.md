# rv64-guest

A bare-metal RV64IM program that validates one Ethereum block with `jeth-core`'s portable path. It needs no zkVM SDK. A RISC-V emulator or zkVM can run it if it implements the interface below: the instruction set, the memory map, the input and output convention, the halt words and, for the optional builds, the custom instructions.

## Interface

### Instruction set

The guest uses RV64IM with Zicclsm, so a misaligned load or store is one instruction. The build turns off A, C, F, D and Zicsr. The optional builds add the custom-0 instructions listed below.

### Memory map

The builder gives the memory map at build time as a JSON object: either a path in `JETH_GUEST_LAYOUT_FILE` or the JSON itself in `JETH_GUEST_LAYOUT`. The map sets the link addresses only; it does not change which code compiles. [`layout.json`](layout.json) is the reference map, which CI and `just rv64-guest` use when neither variable is set.

| Field | Reference value | Meaning |
| --- | --- | --- |
| `ram_start` | `0x8000_0000` | Load address of the program image |
| `stack_canary_size` | 128 bytes | Unused gap between the end of the image and the stack |
| `stack_size` | 32 MiB | Stack, which grows down from the top of this region |
| `heap_capacity` | 1.5 GiB | Heap, which starts at the top of the stack |
| `advice_start` | `0x7C00_0000` | Read-only input region |
| `advice_length` | 32 MiB | Size of the input region |
| `output_start` | `0x7E00_0000` | Output region |
| `output_size` | 80 bytes | Size of the output region, at least 80 |

The heap allocator reserves space from its arena until the guest exits. It can resize the most recent allocation in place and does not reclaim freed blocks. If an allocation does not fit, the allocator returns null. An infallible allocation that exhausts the heap reaches the panic handler.

### Input and output

The guest reads one postcard-framed byte string at `advice_start`: the block, its signers and its witness. It writes the block's state root (bytes 0 to 31), the block hash (bytes 32 to 63) and the gas used as a little-endian `u64` (bytes 64 to 71) at `output_start`. The last eight bytes of the output region hold the current phase: 1 decode, 2 recover signers, 3 validate, 4 reveal the witness, 5 compute the post-state root, and 0 done.

### Halting

After writing the validated output and setting the phase to 0, the guest executes `0x0000305B` (custom-2, funct3 3, other fields zero), Jolt's `jolt.success`. A panic or an unexpected return from `guest_main` executes `ebreak`.

### Custom instructions

Every custom instruction uses the custom-0 major opcode (`0x0B`) with `rd`, `rs1` and `rs2` set to zero. Its operands are pointers in fixed registers, and funct7 and funct3 select the operation.

The Keccak instructions have funct7 `0x61`:

| Word | funct3 | Operation |
| --- | --- | --- |
| `0xC200000B` | 0 | `KECCAKF`: apply Keccak-f[1600] to the 25 lanes at `a0` |
| `0xC200100B` | 1 | `KECCAKF_XOR`: XOR the 17 lanes at `a1` into the lanes at `a0`, then apply Keccak-f[1600] |

The pointers are 8-aligned; the hashed message itself may have any alignment.

The big-integer instructions (Xbigint) compute `MULMOD`, `[a2] = [a0]·[a1] mod m`, and `INVMOD`, `[a1] = [a0]⁻¹ mod m`, for five fixed moduli `m`, numbered by slot. Operands and results are four little-endian 64-bit limbs. Operation `k = 2·slot` is `MULMOD` and `k = 2·slot + 1` is `INVMOD`; its word has funct7 `0x62 + k / 8` and funct3 `k mod 8`.

| Slot | Modulus | `MULMOD` | `INVMOD` |
| --- | --- | --- | --- |
| 0 | secp256k1 field prime `p` | `0xC400000B` | `0xC400100B` |
| 1 | secp256k1 group order `n` | `0xC400200B` | `0xC400300B` |
| 2 | P-256 field prime | `0xC400400B` | `0xC400500B` |
| 3 | P-256 group order | `0xC400600B` | `0xC400700B` |
| 4 | BN254 base prime `q` | `0xC600000B` | `0xC600100B` |

The secp256k1 and P-256 operands are 32-byte aligned, and the BN254 operands 8-byte aligned. `MULMOD` accepts any operands below 2^256 and returns a reduced result. No input reaches `INVMOD` with an operand of zero; an implementation may stop the run on one.

`build.sh` reads every 4-byte word of the code section of each ELF it builds. It refuses the ELF unless the words in a custom major opcode are exactly the success word and the words that its flags enable.

## Building

Build with the pinned toolchain in `rust-toolchain.toml` and its `rust-src`
component. The signature backend also needs Clang with RISC-V target support
and `llvm-ar` to archive the guest objects, and `build.sh` runs `llvm-nm` and
`llvm-objcopy` (or `$NM` and `$OBJCOPY`) on the ELF. The build finds all of
them on `PATH` by default.
Set `CC_riscv64imac_unknown_none_elf` or `AR_riscv64imac_unknown_none_elf` to
select different binaries. On macOS, put upstream LLVM
ahead of Apple Clang on `PATH`. With Homebrew LLVM, run
`export PATH="$(brew --prefix llvm)/bin:$PATH"`.

```bash
JETH_GUEST_LAYOUT_FILE=crates/rv64-guest/layout.json CARGO_TARGET_DIR=target/rv64-guest crates/rv64-guest/build.sh guest.elf
```

A host with a different memory map passes its own JSON file instead of `layout.json`.

`build.sh` remaps absolute source paths, so the ELF is byte-identical from any checkout with the same Rust and C toolchains and the same memory map.

To use the Keccak instructions, pass `--custom0-keccak` before the output path. This enables `alloy-primitives/native-keccak`, which `src/keccak.rs` implements on `KECCAKF` and `KECCAKF_XOR`.

To use the big-integer instructions (Xbigint), pass `--xbigint` before the output path. It combines with `--custom0-keccak`. The guest then uses the vendored `secp256k1-xbigint` crate under `crates/vendor` instead of libsecp256k1 for sender verification, `ECRECOVER` and EIP-7702 authorities. `src/crypto/p256.rs` runs `P256VERIFY` on the P-256 words. The patched `ark-ff` uses the BN254 words for the BN254 pairing, and `src/crypto/bn254/g1.rs` uses them for `ECADD` and `ECMUL`. The resulting ELF runs only where these instructions are implemented. The build still compiles libsecp256k1, so it still needs Clang.

## Implementation notes

`src/mem.rs` defines `memcpy`, `memmove`, `memset`, `memcmp` and `bcmp` on unaligned 8-byte words, one instruction each under Zicclsm (`+unaligned-scalar-mem`). They replace the byte loops of `compiler_builtins`.

Every build enables jump fusion in the vendored `revm-interpreter` (`push-jump-fusion`): `PUSH2 JUMP`, `PUSH2 JUMPI`, `ISZERO PUSH2 JUMPI` and `EQ PUSH2 JUMPI` each run as one dispatch. The interpreter turns fusion on only when the instruction table holds the same function as the gate in `fusion::matches` for each of six handlers, so `build.sh` refuses an ELF with a second copy of any of them.

Every build checks the KZG point evaluation (`0x0a`) in `src/crypto/kzg.rs` as e(C − [y]G1 + [z]π, −G2) · e(π, [τ]G2) = 1, so both G2 arguments are fixed and prepared once per run.

## Checks

`just rv64-guest` at the repository root runs the host tests of the guest and of `secp256k1-xbigint`, then builds the default ELF and the `--custom0-keccak --xbigint` ELF. It builds for `layout.json` unless `JETH_GUEST_LAYOUT` or `JETH_GUEST_LAYOUT_FILE` is set, and needs the LLVM tools above. CI runs the same recipe.
