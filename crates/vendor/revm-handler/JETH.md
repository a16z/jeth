Frame loop

Vendored from revm-handler 18.1.0, MIT. `Cargo.toml` and every file not named below are the registry crate's, byte for byte.

Changes, each with the same results, gas, errors and journal state as the registry crate:

- `src/evm.rs`, `src/handler.rs`, `src/frame.rs`: the frame loop of `Handler::run_exec_loop` is the new provided method `EvmTr::frame_loop`. Its default body is the old loop. The implementation for `Evm` with `EthFrame` matches the interpreter's action itself: a child frame's init goes to `frame_init` and a finished frame's result to `frame_return_result` without the `ItemOrResult` that `frame_run` returns. `EthFrame::process_next_action` is split into `child_frame_init` and `process_frame_return`, which it still calls. `frame_run`, `frame_init`, `frame_return_result` and `process_next_action` keep their signatures and behaviour; a handler or an inspector that uses them sees no change. Test: `handler::tests::frame_loop_matches_the_loop_over_frame_run`.
- `src/instructions.rs`, `src/evm.rs`: `InstructionProvider::instruction_table_is_fixed` (provided, `false`; `true` for `EthInstructions`). With a fixed table the frame loop asks the interpreter once a loop, not once a frame run, whether the table is the one it specializes (`Interpreter::plain_table_is_canonical`, `run_plain_with_verdict`; both are additions of the vendored revm-interpreter, so this crate no longer builds against the registry interpreter). Tests: `handler::tests::frame_loop_matches_on_a_table_with_a_changed_entry`, `handler::tests::frame_loop_tests_the_table_again_for_each_transaction`.
- `src/frame.rs`, `make_call_frame`: the value transfer of a call passes the caller and the target by reference (`JournalTr::transfer_loaded_at`, an addition of the vendored revm-context-interface with its implementation in the vendored revm-context). Test: `journal::inner::tests::borrowed_transfer_matches_control_balances_journal_and_log` in revm-context.

To run the crate's tests alone, a copy needs an empty `[workspace]` table and the `[patch.crates-io]` lines of the repository root with the paths rewritten to `../<crate>`.
