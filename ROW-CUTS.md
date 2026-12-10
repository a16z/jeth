# Row cuts, 10 December 2026 (261m)

- Block: 26304915.
- Row count: 260,945,821.
- Base: commit 92e37c77e1e3 (tree e1ac48590f0f), which is this repository's history up to the merge of upstream main plus the earlier row cuts. Our own records name this base 42a77bd680f6: that is the same tree (e1ac48590f0f) before three commit subjects in its history were reworded for publication; the rewording changed commit ids only, no file.
- Commits on top of the base: 17 (tree 00214f953cb6 after them), plus the commit that adds this note and rewords one comment.

## What this needs on the Jolt side that is not in this repository

This branch is a count, not a provable guest today.

- Changes to the guest SDK's memory routine (`jolt-platform/src/memory.S`): a path for copies of twenty bytes when source and destination sit at equal offsets of 0 or 4, and a path for aligned copies of a whole number of words from 96 to 320 bytes.
- A fused secp256k1 chain-step addition (`jolt-inlines/secp256k1`). The guest calls it as `secp256k1_add_affine_distinct_x`.
- One-block Keccak hashes chosen by word count (`jolt-inlines/keccak256`, feature `shortblock`). The guest code that calls them is behind the guest feature `keccak-shortblock`, which is off by default.

The two inline changes need matching prover-side support that is not public.
