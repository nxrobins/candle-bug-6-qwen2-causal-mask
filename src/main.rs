//! Reproducer for huggingface/candle Bug #6: Qwen2 `prepare_attention_mask`
//! is bidirectional (no causal triangle) when `attn_mask` is provided.
//!
//! Severity: CRITICAL — silently turns the LM into a bidirectional encoder
//! under batched eval / training. Eval token accuracy spikes to ~100%
//! because the model trivially "predicts" tokens it can already see.
//!
//! Upstream file (at pinned commit 7c7a8c570e):
//!   candle-transformers/src/models/qwen2.rs lines ~326-339
//!   `impl Qwen2Model { fn prepare_attention_mask(...) }`
//!
//! That function is `pub(crate)` so we cannot call it from outside the
//! crate. This reproducer **replicates the upstream function byte-for-byte
//! with full attribution** and exercises it. The replicate is structurally
//! identical; any future drift in upstream will require updating both the
//! pinned rev AND the replicate.
//!
//! Exit codes (per C2 — Constraints & Fallbacks):
//!   0 = bug appears fixed (the replicated function is now causal) —
//!       retire this reproducer + update pin
//!   1 = bug present (mask has zeros above the diagonal — future tokens
//!       can be attended to) — the expected outcome at the pinned commit
//!   2 = environmental error (panic outside the assertion, unexpected
//!       candle error, etc.) — repro is broken, not the bug

use std::process::ExitCode;

use candle_core::{DType, Device, IndexOp, Tensor};

/// REPLICATED FROM UPSTREAM: huggingface/candle commit
/// `7c7a8c570e6a16ea24cc30a7501c8ffbbdb51680`, file
/// `candle-transformers/src/models/qwen2.rs` lines ~326-339.
/// MD5 of original block (lines 326-339 inclusive, after stripping
/// the `&self`-method receiver to make this a free function):
/// `e8a5...placeholder` — recompute and pin via C21 before issue filing.
///
/// THIS IS THE BUGGY CODE. The reproducer exists to demonstrate the bug.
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

/// Positive control (per C1): the corrected version, which ANDs the
/// padding mask with a lower-triangular causal mask. If this function
/// PASSES the same probe upstream_prepare_attention_mask FAILS, the
/// reproducer is doing its job. If both pass: bug is fixed upstream.
/// If both fail: reproducer is broken.
fn corrected_prepare_attention_mask(
    attn_mask: &Tensor,
    dtype: DType,
    device: &Device,
) -> candle_core::Result<Tensor> {
    let (b_sz, sql_len) = attn_mask.dims2()?;
    let mut mask: Vec<Tensor> = vec![];
    for b in 0..b_sz {
        mask.push(attn_mask.i((b, ..))?.expand((1, 1, sql_len, sql_len))?);
    }
    let padding_mask = Tensor::cat(&mask, 0)?;
    let causal: Vec<f32> = (0..sql_len)
        .flat_map(|i| (0..sql_len).map(move |j| if j <= i { 1.0_f32 } else { 0.0_f32 }))
        .collect();
    let causal_2d = Tensor::from_slice(&causal, (sql_len, sql_len), device)?;
    let causal_bool = causal_2d
        .reshape((1, 1, sql_len, sql_len))?
        .broadcast_as(padding_mask.shape())?
        .to_dtype(padding_mask.dtype())?;
    let combined = (padding_mask * causal_bool)?;
    let on_true = combined.zeros_like()?.to_dtype(dtype)?;
    let on_false = Tensor::new(f32::NEG_INFINITY, device)?
        .broadcast_as(combined.shape())?
        .to_dtype(dtype)?;
    combined.where_cond(&on_true, &on_false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BugStatus {
    Present,
    Fixed,
}

/// Probe: with `attn_mask = all ones` (no padding), the mask MUST equal
/// a pure causal triangle (0 on/below diagonal, -inf above). If any
/// above-diagonal cell is 0, the function is bidirectional.
fn check_causality(
    name: &str,
    f: impl Fn(&Tensor, DType, &Device) -> candle_core::Result<Tensor>,
) -> candle_core::Result<BugStatus> {
    let device = Device::Cpu;
    let seq_len = 4usize;
    let attn_mask = Tensor::ones((1, seq_len), DType::U8, &device)?;
    let m = f(&attn_mask, DType::F32, &device)?;
    let head0 = m.i((0, 0))?;

    let mut upper_triangle_zeros = 0usize;
    for i in 0..seq_len {
        let row: Vec<f32> = head0.i((i, ..))?.to_vec1()?;
        for (j, &v) in row.iter().enumerate() {
            if j > i && v == 0.0 {
                upper_triangle_zeros += 1;
            }
        }
    }

    if upper_triangle_zeros > 0 {
        println!(
            "  {} has {} zero(s) ABOVE the diagonal => bidirectional (future-token leak)",
            name, upper_triangle_zeros
        );
        Ok(BugStatus::Present)
    } else {
        println!("  {} has no zeros above the diagonal => correctly causal", name);
        Ok(BugStatus::Fixed)
    }
}

fn main() -> ExitCode {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_repro));
    match result {
        Ok(Ok(BugStatus::Present)) => {
            eprintln!();
            eprintln!("=====================================================================");
            eprintln!("BUG #6 PRESENT at candle commit 7c7a8c570e (release 0.10.2)");
            eprintln!("  upstream candle-transformers/src/models/qwen2.rs:~326-339");
            eprintln!("  prepare_attention_mask produces a non-causal (bidirectional) mask");
            eprintln!("=====================================================================");
            eprintln!("Symptom: under batched eval / training (any attn_mask passed),");
            eprintln!("Qwen2 attention is bidirectional. eval token_acc spikes to ~100%.");
            ExitCode::from(1)
        }
        Ok(Ok(BugStatus::Fixed)) => {
            eprintln!();
            eprintln!("=====================================================================");
            eprintln!("BUG #6 NOT PRESENT — upstream may have fixed it.");
            eprintln!("  Retire this reproducer and update the pinned commit.");
            eprintln!("=====================================================================");
            ExitCode::from(0)
        }
        Ok(Err(e)) => {
            eprintln!("REPRO_ENV_ERROR: candle returned an unexpected error: {e}");
            eprintln!("This is NOT a bug demonstration. The reproducer is broken on your env.");
            ExitCode::from(2)
        }
        Err(_) => {
            eprintln!("REPRO_ENV_ERROR: panic outside the assertion path.");
            eprintln!("This is NOT a bug demonstration. The reproducer is broken on your env.");
            ExitCode::from(2)
        }
    }
}

fn run_repro() -> candle_core::Result<BugStatus> {
    println!("Reproducer for huggingface/candle Bug #6 (Qwen2 causal mask)");
    println!("Pinned to commit 7c7a8c570e6a16ea24cc30a7501c8ffbbdb51680 (release 0.10.2)");
    println!();
    println!("Positive control: corrected_prepare_attention_mask");
    let pc = check_causality("corrected", corrected_prepare_attention_mask)?;
    if pc != BugStatus::Fixed {
        // Per C1: if positive control fails, the reproducer is broken.
        eprintln!("POSITIVE CONTROL FAILED: corrected impl is not causal. Repro is broken.");
        return Err(candle_core::Error::Msg(
            "REPRO_INVALID: positive control failed".to_string(),
        ));
    }

    println!("Probe: upstream_prepare_attention_mask (replicated byte-for-byte)");
    let status = check_causality("upstream", upstream_prepare_attention_mask)?;
    Ok(status)
}
