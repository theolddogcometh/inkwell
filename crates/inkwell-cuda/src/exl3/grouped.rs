use super::{CudaStream, DeviceSlice, Result, dim, inkwell_exl3_grouped, inkwell_exl3_grouped_supported};

/// Slot-relative geometry for the grouped `MoE` projections.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GroupedProj {
    /// Trellis byte offset.
    pub trel: usize,
    /// Input scale byte offset.
    pub suh: usize,
    /// Output scale byte offset.
    pub svh: usize,
    /// Integer part of the EXL3 rate.
    pub ka: i32,
    /// Half-bit flag.
    pub hk: i32,
}

/// Shared expert slot layout for grouped prefill.
#[repr(C)]
#[derive(Debug)]
pub struct GroupedGeom {
    /// Gate, up, down in that order.
    pub proj: [GroupedProj; 3],
    /// Bank stride in bytes.
    pub slot_bytes: usize,
}



/// Whether grouped prefill can launch on the current CUDA device.
#[must_use]
pub fn grouped_supported() -> bool {
    grouped_supported_for_rows(usize::MAX)
}

/// Whether grouped MoE can launch for this row count.
///
/// Maxwell `vmad` grouped kernels help large prefill waves. The same kernels
/// slow the 2-5 row MTP verify batches, so decode and verify stay on the
/// existing MoE path when compute capability is below 6.1.
#[must_use]
pub fn grouped_supported_for_rows(rows: usize) -> bool {
    // SAFETY: the query has no pointer arguments.
    if unsafe { inkwell_exl3_grouped_supported() } == 0 {
        return false;
    }
    if rows > 5 {
        return true;
    }
    static MAXWELL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let maxwell = *MAXWELL.get_or_init(|| {
        crate::sys::device_info(0)
            .map(|info| info.compute_capability < (6, 1))
            .unwrap_or(false)
    });
    !maxwell
}

/// Enqueue the five grouped prefill stages.
///
/// # Safety
/// Descriptor slots and pair IDs must be in bounds and pair IDs must be unique.
/// Scratch must be disjoint and sized for all tiles. The caller keeps allocations
/// live and ordered on this stream.
/// # Errors
/// Invalid dimensions or a CUDA launch failure.
#[allow(clippy::too_many_arguments)]
pub unsafe fn grouped(
    x: &DeviceSlice, bank: &DeviceSlice, desc: &DeviceSlice, xh: &DeviceSlice,
    gu: &DeviceSlice, raw: &DeviceSlice, dn: &DeviceSlice, geom: &GroupedGeom,
    tiles: usize, n_use: usize, rows: usize, stream: &CudaStream,
) -> Result<()> {
    let ctx = "exl3_grouped";
    // SAFETY: the caller guarantees descriptor and scratch validity.
    unsafe {
        inkwell_exl3_grouped(x.as_f32(), bank.as_const_ptr().cast(), desc.as_const_ptr().cast(),
            xh.as_ptr().cast(), gu.as_f32(), raw.as_f32(), dn.as_f32(), geom,
            dim(ctx, "tiles", tiles)?, dim(ctx, "n_use", n_use)?, dim(ctx, "rows", rows)?, stream.raw());
    }
    crate::sys::check_launch(ctx)
}

#[test]
fn supported_rates_are_explicit() {
    use super::Rate;
    for ka in 0..=8 {
        for halfk in [false, true] {
            let rate = Rate { ka, halfk };
            assert_eq!(rate.valid(), [3, 4, 5, 6, 7, 8, 10, 12].contains(&(2 * ka + u8::from(halfk))));
        }
    }
}
