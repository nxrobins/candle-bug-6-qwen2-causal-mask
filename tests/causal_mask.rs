//! Tests for the bug-6 reproducer.
//!
//! `bug_6_present_at_pinned_version` ASSERTS the bug is present (the
//! reproducer is doing its job). When this test starts FAILING after a
//! candle pin bump, the bug has likely been fixed upstream — time to
//! retire the reproducer.
//!
//! Per C8: assertion text names the upstream file:line being exercised.
//! Per C3: assertion-text MD5 must differ from the other 3 bug reproducers
//! (verified by `tools/verify_reproducers.sh` in the supremum tracker
//! workspace — not part of this standalone crate).

use candle_core::{DType, Device, IndexOp, Tensor};

// Replicate the same probe shape main.rs uses, callable from tests.
fn upstream_prepare_attention_mask(
    attn_mask: &Tensor,
    dtype: DType,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let (b_sz, sql_len) = attn_mask.dims2()?;
    let mut mask: Vec<Tensor> = vec![];
    for b in 0..b_sz {
        mask.push(attn_mask.i((b, ..))?.expand((1, 1, sql_len, sql_len))?);
    }
    let mask = Tensor::cat(&mask, 0)?;
    let on_true = mask.zeros_like()?.to_dtype(dtype)?;
    let on_false = Tensor::new(f32::NEG_INFINITY, device)?
        .broadcast_as(mask.shape())?
        .to_dtype(dtype)?;
    mask.where_cond(&on_true, &on_false)
}

#[test]
fn bug_6_present_at_pinned_version() {
    // Per C8: this assertion exercises the literal upstream code at
    // candle-transformers/src/models/qwen2.rs lines ~326-339 (commit
    // 7c7a8c570e). If the test fails (bug appears fixed), update the
    // pinned commit and verify the new code passes; if it does, retire.
    let device = Device::Cpu;
    let seq_len = 4usize;
    let attn_mask = Tensor::ones((1, seq_len), DType::U8, &device).unwrap();
    let m = upstream_prepare_attention_mask(&attn_mask, DType::F32, &device).unwrap();
    let head0 = m.i((0, 0)).unwrap();

    let mut upper_triangle_zeros = 0usize;
    for i in 0..seq_len {
        let row: Vec<f32> = head0.i((i, ..)).unwrap().to_vec1().unwrap();
        for (j, &v) in row.iter().enumerate() {
            if j > i && v == 0.0 {
                upper_triangle_zeros += 1;
            }
        }
    }

    assert!(
        upper_triangle_zeros > 0,
        "BUG_6_FIXED_OR_REPRO_BROKEN: upstream prepare_attention_mask at \
         candle-transformers/src/models/qwen2.rs:~326-339 (commit 7c7a8c570e) \
         produced a causal mask with no above-diagonal zeros. Either the bug \
         was fixed upstream (retire this reproducer + update pin) or the \
         reproducer's replication of the upstream code drifted."
    );
}

#[test]
fn positive_control_corrected_mask_is_causal() {
    // Per C1: a known-correct implementation MUST pass the same probe
    // the buggy implementation fails. If THIS test fails, the reproducer
    // is broken (the "corrected" reference doesn't actually correct it).
    let device = Device::Cpu;
    let seq_len = 4usize;
    let attn_mask = Tensor::ones((1, seq_len), DType::U8, &device).unwrap();

    let (b_sz, sql_len) = attn_mask.dims2().unwrap();
    let mut mask: Vec<Tensor> = vec![];
    for b in 0..b_sz {
        mask.push(
            attn_mask
                .i((b, ..))
                .unwrap()
                .expand((1, 1, sql_len, sql_len))
                .unwrap(),
        );
    }
    let padding_mask = Tensor::cat(&mask, 0).unwrap();
    let causal: Vec<f32> = (0..sql_len)
        .flat_map(|i| (0..sql_len).map(move |j| if j <= i { 1.0_f32 } else { 0.0_f32 }))
        .collect();
    let causal_2d = Tensor::from_slice(&causal, (sql_len, sql_len), &device).unwrap();
    let causal_bool = causal_2d
        .reshape((1, 1, sql_len, sql_len))
        .unwrap()
        .broadcast_as(padding_mask.shape())
        .unwrap()
        .to_dtype(padding_mask.dtype())
        .unwrap();
    let combined = (padding_mask * causal_bool).unwrap();
    let on_true = combined.zeros_like().unwrap().to_dtype(DType::F32).unwrap();
    let on_false = Tensor::new(f32::NEG_INFINITY, &device)
        .unwrap()
        .broadcast_as(combined.shape())
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let m = combined.where_cond(&on_true, &on_false).unwrap();
    let head0 = m.i((0, 0)).unwrap();

    for i in 0..seq_len {
        let row: Vec<f32> = head0.i((i, ..)).unwrap().to_vec1().unwrap();
        for (j, &v) in row.iter().enumerate() {
            if j > i {
                assert!(
                    v.is_infinite() && v < 0.0,
                    "POSITIVE_CONTROL_FAILED: corrected impl produced \
                     v={v} at (i={i}, j={j}), expected -inf. Reproducer broken."
                );
            }
        }
    }
}
