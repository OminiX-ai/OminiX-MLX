//! Thin wrappers over MLX C functions that `mlx-rs` does not expose in the form this model needs:
//! quantized matmuls in microscaling modes (`mxfp4`, `mxfp8`), which carry no bias tensor.

use std::ffi::CString;

use mlx_rs::{error::Exception, Array, Stream};

fn opt_int(value: i32) -> mlx_sys::mlx_optional_int_ {
    mlx_sys::mlx_optional_int_ { value, has_value: true }
}

fn finish(status: i32, res: mlx_sys::mlx_array, what: &str) -> Result<Array, Exception> {
    if status != 0 {
        unsafe { mlx_sys::mlx_array_free(res) };
        return Err(Exception::custom(format!("{what} failed")));
    }
    Ok(unsafe { Array::from_ptr(res) })
}

/// `w` [rows, k] (k a multiple of 32) as MXFP8 with groups of 32: its words [rows, k / 4] uint32 and scales
/// [rows, k / 32] uint8 (no biases).
pub fn quantize_mxfp8(w: &Array) -> Result<(Array, Array), Exception> {
    let mode = CString::new("mxfp8").expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_vector_array_new();
        let status = mlx_sys::mlx_quantize(&mut res, w.as_ptr(), opt_int(32), opt_int(8), mode.as_ptr(), stream.as_ptr());
        if status != 0 || mlx_sys::mlx_vector_array_size(res) < 2 {
            mlx_sys::mlx_vector_array_free(res);
            return Err(Exception::custom("quantize to mxfp8 failed"));
        }
        let mut q = mlx_sys::mlx_array_new();
        let mut sc = mlx_sys::mlx_array_new();
        mlx_sys::mlx_vector_array_get(&mut q, res, 0);
        mlx_sys::mlx_vector_array_get(&mut sc, res, 1);
        mlx_sys::mlx_vector_array_free(res);
        Ok((Array::from_ptr(q), Array::from_ptr(sc)))
    }
}

/// `w` [rows, k] (k a multiple of 32) as MXFP4 with groups of 32: its words [rows, k / 8] uint32 and E8M0 scales
/// [rows, k / 32] uint8 (no biases), as the checkpoint ships its routed experts.
pub fn quantize_mxfp4(w: &Array) -> Result<(Array, Array), Exception> {
    let mode = CString::new("mxfp4").expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_vector_array_new();
        let status = mlx_sys::mlx_quantize(&mut res, w.as_ptr(), opt_int(32), opt_int(4), mode.as_ptr(), stream.as_ptr());
        if status != 0 || mlx_sys::mlx_vector_array_size(res) < 2 {
            mlx_sys::mlx_vector_array_free(res);
            return Err(Exception::custom("quantize to mxfp4 failed"));
        }
        let mut q = mlx_sys::mlx_array_new();
        let mut sc = mlx_sys::mlx_array_new();
        mlx_sys::mlx_vector_array_get(&mut q, res, 0);
        mlx_sys::mlx_vector_array_get(&mut sc, res, 1);
        mlx_sys::mlx_vector_array_free(res);
        Ok((Array::from_ptr(q), Array::from_ptr(sc)))
    }
}

/// The values `quantize_mxfp4` packed, back in `dtype`.
pub fn dequantize_mxfp4(q: &Array, scales: &Array, dtype: mlx_rs::Dtype) -> Result<Array, Exception> {
    let mode = CString::new("mxfp4").expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let no_biases = mlx_sys::mlx_array_new();
        let dt = mlx_sys::mlx_optional_dtype_ { value: dtype.into(), has_value: true };
        let status = mlx_sys::mlx_dequantize(&mut res, q.as_ptr(), scales.as_ptr(), no_biases, opt_int(32), opt_int(4), mode.as_ptr(), dt, stream.as_ptr());
        mlx_sys::mlx_array_free(no_biases);
        finish(status, res, "dequantize from mxfp4")
    }
}

/// `a`'s bytes read as `dtype` (`mlx_view`: the last axis rescaled by the element sizes).
pub fn view_as(a: &Array, dtype: mlx_rs::Dtype) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_view(&mut res, a.as_ptr(), dtype.into(), stream.as_ptr());
        finish(status, res, "view")
    }
}

/// The values `quantize_mxfp8` packed, back in `dtype`.
pub fn dequantize_mxfp8(q: &Array, scales: &Array, dtype: mlx_rs::Dtype) -> Result<Array, Exception> {
    let mode = CString::new("mxfp8").expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let no_biases = mlx_sys::mlx_array_new();
        let dt = mlx_sys::mlx_optional_dtype_ { value: dtype.into(), has_value: true };
        let status = mlx_sys::mlx_dequantize(&mut res, q.as_ptr(), scales.as_ptr(), no_biases, opt_int(32), opt_int(8), mode.as_ptr(), dt, stream.as_ptr());
        mlx_sys::mlx_array_free(no_biases);
        finish(status, res, "dequantize from mxfp8")
    }
}

/// `gather_qmm` with each output row's input row given too (`lhs_indices`, MLX's own argument): sorted entries read
/// their token's row in place, where a copy of the rows would be made first.
#[allow(clippy::too_many_arguments)]
pub fn gather_qmm_rows(x: &Array, w: &Array, scales: &Array, lhs_indices: &Array, rhs_indices: &Array, group_size: i32, bits: i32, mode: &str, sorted: bool) -> Result<Array, Exception> {
    let mode = CString::new(mode).expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let no_biases = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_gather_qmm(&mut res, x.as_ptr(), w.as_ptr(), scales.as_ptr(), no_biases, lhs_indices.as_ptr(), rhs_indices.as_ptr(), true, opt_int(group_size), opt_int(bits), mode.as_ptr(), sorted, stream.as_ptr());
        mlx_sys::mlx_array_free(no_biases);
        finish(status, res, "gather_qmm with rows")
    }
}

/// `x @ W^T` for a 2-D weight packed in a microscaling format (`mode` = "mxfp4" or "mxfp8").
pub fn qmm(x: &Array, w: &Array, scales: &Array, group_size: i32, bits: i32, mode: &str) -> Result<Array, Exception> {
    let mode = CString::new(mode).expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let no_biases = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_quantized_matmul(
            &mut res,
            x.as_ptr(),
            w.as_ptr(),
            scales.as_ptr(),
            no_biases,
            true,
            opt_int(group_size),
            opt_int(bits),
            mode.as_ptr(),
            stream.as_ptr(),
        );
        mlx_sys::mlx_array_free(no_biases);
        finish(status, res, "quantized_matmul")
    }
}

/// `x @ W[rhs_indices]^T` over a bank of matrices `W` ([experts, out, packed]) in a microscaling format.
///
/// `sorted` tells MLX the indices are in ascending order, which lets it read each selected matrix once
/// for all the rows that use it.
pub fn gather_qmm(
    x: &Array,
    w: &Array,
    scales: &Array,
    rhs_indices: &Array,
    group_size: i32,
    bits: i32,
    mode: &str,
    sorted: bool,
) -> Result<Array, Exception> {
    let mode = CString::new(mode).expect("mode has no NUL");
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let no_biases = mlx_sys::mlx_array_new();
        let no_lhs = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_gather_qmm(
            &mut res,
            x.as_ptr(),
            w.as_ptr(),
            scales.as_ptr(),
            no_biases,
            no_lhs,
            rhs_indices.as_ptr(),
            true,
            opt_int(group_size),
            opt_int(bits),
            mode.as_ptr(),
            sorted,
            stream.as_ptr(),
        );
        mlx_sys::mlx_array_free(no_biases);
        mlx_sys::mlx_array_free(no_lhs);
        finish(status, res, "gather_qmm")
    }
}

/// `a` with rows `idx` replaced by `rows` ([idx.len(), cols], a's dtype): MLX's scatter on axis 0 (in place when `a`'s
/// buffer is not referenced elsewhere at evaluation).
pub fn scatter_rows(a: &Array, idx: &[i32], rows: &Array) -> Result<Array, Exception> {
    let n = idx.len() as i32;
    let cols = rows.shape()[1];
    let ix = Array::from_slice(idx, &[n]);
    let upd = rows.reshape(&[n, 1, cols])?;
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut res = mlx_sys::mlx_array_new();
        let handle = ix.as_ptr();
        let v = mlx_sys::mlx_vector_array_new_data(&handle, 1);
        let axes = [0i32];
        let status = mlx_sys::mlx_scatter(&mut res, a.as_ptr(), v, upd.as_ptr(), axes.as_ptr(), 1, stream.as_ptr());
        mlx_sys::mlx_vector_array_free(v);
        finish(status, res, "scatter")
    }
}

/// Gumbel noise [1, n] float32 from the key of `seed` (MLX's `random.key` and `random.gumbel`): the same values on
/// every machine for the same seed.
pub fn gumbel_row(seed: u64, n: i32) -> Result<Array, Exception> {
    let stream = Stream::task_local_or_default();
    unsafe {
        let mut key = mlx_sys::mlx_array_new();
        if mlx_sys::mlx_random_key(&mut key, seed) != 0 {
            mlx_sys::mlx_array_free(key);
            return Err(Exception::custom("random key failed"));
        }
        let mut res = mlx_sys::mlx_array_new();
        let shape = [1i32, n];
        let status = mlx_sys::mlx_random_gumbel(&mut res, shape.as_ptr(), 2, mlx_sys::mlx_dtype__MLX_FLOAT32, key, stream.as_ptr());
        mlx_sys::mlx_array_free(key);
        finish(status, res, "random gumbel")
    }
}
