# candle-bug-6-qwen2-causal-mask

Standalone reproducer for **huggingface/candle Bug #6**: `Qwen2Model::prepare_attention_mask`
is bidirectional (no causal triangle) when an `attn_mask` is supplied.

**Severity:** CRITICAL — under batched eval / training, Qwen2 silently
becomes a bidirectional encoder. Eval `token_acc` spikes to ~100% because
the model trivially "predicts" tokens it already sees.

## Run

```bash
cargo run --release
# Expected: exit code 1, prints "BUG #6 PRESENT at candle commit 7c7a8c570e"

cargo test --release
# Expected: 2 tests pass (bug_6_present_at_pinned_version + positive_control)
```

## Pinned candle commit

`7c7a8c570e6a16ea24cc30a7501c8ffbbdb51680` — the "Bump candle version to
0.10.2" commit (PR #3441), dated 2026-04-01. This is the canonical
reference state for 0.10.2 in the candle git tree (no upstream `0.10.2`
tag exists — verified via `gh api repos/huggingface/candle/tags`).

## Exit codes

- `0` — bug appears FIXED at the pinned commit. Retire this reproducer
  and update the pin.
- `1` — bug PRESENT (expected at the pinned commit).
- `2..255` — environmental error (panic outside the assertion, candle
  returned an unexpected error). The reproducer is broken on your env;
  this is NOT a bug demonstration.

## Approach

`Qwen2Model::prepare_attention_mask` is `pub(crate)` so cannot be called
from outside `candle-transformers`. This reproducer **replicates the
upstream function byte-for-byte with full attribution** (see
`src/main.rs` for the upstream file:line citation) and exercises it.
The corrected version (lower-triangular AND padding) is shipped as a
positive control: it MUST pass the same probe the buggy version fails.

If the upstream code at the pinned commit changes (rare — pinned by SHA),
the replicate will drift; the test `bug_6_present_at_pinned_version`
catches this immediately.

## Suggested fix

See [the bug report](https://github.com/nxrobins/wave-agent/blob/main/docs/upstream-candle-bugs.md#bug-6-qwen2prepare_attention_mask-is-bidirectional-no-causal-triangle) (Bug #6 section)
for the patch, which mirrors the corrected implementation in this repo's
`src/main.rs::corrected_prepare_attention_mask`. The fix combines the
padding mask with a lower-triangular causal mask via elementwise AND
before converting to the `0 / -inf` attention bias.

## Sibling models likely affected

Per the bug report, other models in `candle-transformers/src/models/`
with a `prepare_attention_mask` or `prepare_padding_mask` helper should
be audited (llama, mistral, mixtral, falcon, gemma, phi, etc. — the
mechanically-derived list per C16 is the output of
`git grep -lE "fn prepare_(attention|padding)_mask" candle-transformers/src/models/`).

## License

Apache-2.0 OR MIT (matches upstream candle's dual license).
