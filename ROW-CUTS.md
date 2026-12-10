# Row cuts, 10 December 2026 (262m)

- Block: 26304915.
- Row count: 262,060,916.
- Base: commit 92e37c77e1e3 (tree e1ac48590f0f), which is this repository's history up to the merge of upstream main plus the earlier row cuts. Our own records name this base 42a77bd680f6: that is the same tree (e1ac48590f0f) before three commit subjects in its history were reworded for publication; the rewording changed commit ids only, no file.
- Commits on top of the base: 19 (tree 6cb6138d891f after them), plus the commit that adds this note and rewords one comment. The last two of the 19 revert two earlier ones (the fused secp256k1 chain-step addition and the one-block Keccak hashes by word count), so the code of this branch calls neither.

## What this needs on the Jolt side that is not in this repository

- A change to the guest SDK's memory routine (`jolt-platform/src/memory.S`) only: a path for copies of twenty bytes when source and destination sit at equal offsets of 0 or 4, and a path for aligned copies of a whole number of words from 96 to 320 bytes.
- No tracer change and no prover change. The proof was checked by an unmodified CPU prover.
