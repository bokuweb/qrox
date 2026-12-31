//! GGUF expert projections. Scratch contains contiguous Q8_K input blocks.
use crate::q6::{self, Input};

/// # Safety
/// The caller provides `rows` complete contiguous rows of packed weights,
/// `blocks` initialized, aligned Q8_K activations and `rows` exclusive f32 outputs.
/// The GGUF type is identified by its bytes per 256 elements.
#[no_mangle]
pub unsafe extern "C" fn qrox_rust_expert(
    w: *const u8,
    x: *const Input,
    y: *mut f32,
    rows: usize,
    blocks: usize,
    bytes: usize,
) -> bool {
    if !cfg!(any(
        all(target_arch = "aarch64", target_feature = "dotprod"),
        all(
            target_arch = "x86_64",
            target_feature = "avx512vnni",
            target_feature = "avx512bw",
            target_feature = "avx2"
        )
    )) || !matches!(blocks, 2 | 8)
        || !(1..=2048).contains(&rows)
        || !matches!(bytes, 136 | 144 | 176 | 210)
    {
        return false;
    }
    let w = core::slice::from_raw_parts(w, rows * blocks * bytes);
    let x = core::slice::from_raw_parts(x, blocks);
    let y = core::slice::from_raw_parts_mut(y, rows);
    match bytes {
        136 => crate::iq4::matvec(w, x, y),
        144 => crate::q45::matvec::<144>(w, x, y),
        176 => crate::q45::matvec::<176>(w, x, y),
        _ => q6::matvec::<false>(w, x, y),
    }
}

/// Direct Q6_K path for the server's contiguous row slices.
///
/// # Safety
/// Same contract as qrox_rust_expert, with exactly 210 bytes per block.
#[no_mangle]
pub unsafe extern "C" fn qrox_q6_panel(
    w: *const u8,
    x: *const Input,
    y: *mut f32,
    rows: usize,
    blocks: usize,
) -> bool {
    if !q6::HAS_CENTERED || !matches!(blocks, 2 | 8) || !(1..=2048).contains(&rows) {
        return false;
    }
    unsafe {
        let w = core::slice::from_raw_parts(w, rows * blocks * 210);
        let y = core::slice::from_raw_parts_mut(y, rows);
        if blocks == 2 {
            q6::matvec_shuffle_down(w, &*x.cast::<[Input; 2]>(), y)
        } else {
            q6::matvec::<false>(w, &*x.cast::<[Input; 8]>(), y)
        }
    }
}
