set positional-arguments

# No recipe passes --workspace: Cargo ignores -p next to it, and this virtual workspace
# has no default-members, so Cargo already selects every member when no -p is given.

# List recipes.
default:
    @just --list

# `fmt` and `fmt-check` name files for rustfmt: `cargo fmt` at the root misses the separate
# guest workspace and includes vendored revm-bytecode.

# Format Rust under crates/ (vendor/ excluded) and the Python scripts.
fmt:
    git ls-files 'crates/*.rs' ':!crates/vendor/**' | xargs rustfmt --edition 2021
    uv tool run ruff@0.17.3 format scripts

# Check formatting as CI does, without rewriting files.
fmt-check:
    git ls-files 'crates/*.rs' ':!crates/vendor/**' | xargs rustfmt --check --edition 2021
    uv tool run ruff@0.17.3 format --check scripts

# Clippy with warnings denied, as CI runs it: default features, all features, each crate alone.
clippy *args:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo clippy --all-targets -q --message-format=short "$@" -- -D warnings
    cargo clippy --all-targets --all-features -q --message-format=short "$@" -- -D warnings
    # A package selection narrows the two runs above; the per-crate runs would widen it again.
    case " $* " in *" -p"* | *" --package"*) exit 0 ;; esac
    meta=$(cargo metadata --no-deps --format-version 1)
    crates=$(jq -er '.packages[].name' <<<"$meta")
    for crate in $crates; do
        cargo clippy -p "$crate" --all-targets -q --message-format=short "$@" -- -D warnings
    done

# Apply Clippy's suggested fixes, also in a dirty worktree.
fix *args:
    cargo clippy --fix --allow-dirty --all-targets -q --message-format=short "$@"

# Clippy, the Python lint script and typos.
lint: clippy
    scripts/lint/python.sh
    typos

# Workspace tests as CI runs them; arguments narrow the run, e.g. `just test -p jeth-core`.
test *args:
    cargo nextest run --cargo-quiet --locked --no-fail-fast "$@"

# Build jeth-host (the jeth CLI) in release mode, e.g. `just build --features secp-inline`.
build *args:
    cargo build -q --message-format=short --release -p jeth-host "$@"

# Run the jeth CLI in release mode, e.g. `just jeth bench`.
jeth *args:
    cargo run -q --message-format=short --release -p jeth-host -- "$@"

# Expanded-cycle counts over the frozen block set, e.g. `just cycles --tree ../other-checkout`.
cycles *args:
    cargo run -q --message-format=short --release -p jeth-host -- cycles run "$@"

# The rv64 guest as CI checks it: host tests of its secp256k1 crate and of the guest with and
# without Xbigint, then the default ELF and the ELF with both custom-0 extensions, each built
# for the reference memory map unless a layout is set. Both crates are workspaces of their own.
rv64-guest:
    #!/usr/bin/env bash
    set -euo pipefail
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/crates/rv64-guest/target}
    if [[ -z ${JETH_GUEST_LAYOUT:-} && -z ${JETH_GUEST_LAYOUT_FILE:-} ]]; then
        export JETH_GUEST_LAYOUT_FILE=$PWD/crates/rv64-guest/layout.json
    fi
    cargo +1.99.1 test --locked -q --manifest-path crates/vendor/secp256k1-xbigint/Cargo.toml
    cargo +1.99.1 test --locked -q --manifest-path crates/rv64-guest/Cargo.toml
    cargo +1.99.1 test --locked -q --manifest-path crates/rv64-guest/Cargo.toml --features xbigint,push-jump-fusion
    mkdir -p "$CARGO_TARGET_DIR/elf"
    crates/rv64-guest/build.sh "$CARGO_TARGET_DIR/elf/guest"
    crates/rv64-guest/build.sh --custom0-keccak --xbigint "$CARGO_TARGET_DIR/elf/guest-xbigint"
