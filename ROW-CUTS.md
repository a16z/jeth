# Row cuts, 10 December 2026 (267m)

- Block: 26304915.
- Row count: 266,742,639.
- Base: commit 92e37c77e1e3 (tree e1ac48590f0f), which is this repository's history up to the merge of upstream main plus the earlier row cuts. Our own records name this base 42a77bd680f6: that is the same tree (e1ac48590f0f) before three commit subjects in its history were reworded for publication; the rewording changed commit ids only, no file.
- Commits on top of the base: 1 (tree 159ceb82908d after it), plus the commit that adds this note.

## What this needs on the Jolt side that is not in this repository

This is the guest our own figures are measured on. It is built and proved with a private development build of Jolt. The parts of that build it relies on are not public: changes to the instruction lookup tables, to the tracer's instructions, to the Keccak and secp256k1 inlines and to the guest SDK's memory routine (`jolt-platform/src/memory.S`). It is therefore not expected to build or prove against public Jolt main as it stands; that has not been tested.
