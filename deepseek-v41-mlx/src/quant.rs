//! The activation rounding DeepSeek-V4.1 applies in front of its quantized projections
//! (`act_quant` in the reference `kernel.py`): values are rounded to the FP8 E4M3 grid with one
//! power-of-two scale per group of 32 channels. Exponents are read from the IEEE bits, as the
//! reference does, so ties and binade edges land exactly where it puts them.

use mlx_rs::{
    error::Exception,
    ops::{maximum, minimum, r#where, sign},
    Array, Dtype,
};

const MANTISSA: u32 = 1 << 23;

fn f32s(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}
fn i32s(v: i32) -> Array {
    Array::from_slice(&[v], &[1])
}
fn u32s(v: u32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// Exact `2^e` for int32 exponents in the normal float32 range.
fn pow2(exponent: &Array) -> Result<Array, Exception> {
    exponent
        .add(i32s(127))?
        .as_dtype(Dtype::Uint32)?
        .multiply(u32s(MANTISSA))?
        .view_dtype(Dtype::Float32)
}

/// (unbiased exponent, 1 where any mantissa bit is set) of non-negative float32 values, as int32.
fn exponent_bits(x: &Array) -> Result<(Array, Array), Exception> {
    let bits = x.view_dtype(Dtype::Uint32)?;
    let exponent = bits
        .floor_divide(u32s(MANTISSA))?
        .remainder(u32s(256))?
        .as_dtype(Dtype::Int32)?
        .subtract(i32s(127))?;
    let has_fraction = bits.remainder(u32s(MANTISSA))?.ne(u32s(0))?.as_dtype(Dtype::Int32)?;
    Ok((exponent, has_fraction))
}

/// Round float32 values to the E4M3FN grid: nearest, ties to even, saturating at 448.
pub fn round_fp8(x: &Array) -> Result<Array, Exception> {
    let a = minimum(x.abs()?, f32s(448.0))?;
    let (exponent, _) = exponent_bits(&a)?;
    let step = pow2(&maximum(exponent.subtract(i32s(3))?, i32s(-9))?)?;
    let q = minimum(a.divide(&step)?.round(None)?.multiply(&step)?, f32s(448.0))?;
    sign(x)?.multiply(q)
}

/// `act_quant`: FP8 values with one power-of-two scale per 32 channels of the last axis.
/// The result has the dtype of `x`; its values are exactly representable in the packed format.
pub fn quantize_activation(x: &Array) -> Result<Array, Exception> {
    // the launch gives the ops' values bit for bit (checked on a million values), in one pass where the ops make about
    // twenty over the array: at prompt width too (an Engram table's 8,192 x 6,144 rows a chunk) unless
    // `DSV41_ACT_QUANT_OPS=1` (CPU-only runs need the ops)
    static OPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ops = *OPS.get_or_init(|| std::env::var("DSV41_ACT_QUANT_OPS").is_ok());
    if FAST.with(|f| f.get()) || (!ops && x.shape().last().is_some_and(|w| w % 32 == 0)) {
        return quantize_activation_launch(x);
    }
    quantize_activation_ops(x)
}

thread_local! {
    static FAST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static KERNEL: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
}

/// `quantize_activation` on one Metal launch (`kernels/act_quant.metal`) instead of about twenty stock ops, on this
/// thread from now on. The launch gives the same value for every input (checked on a million values across ten
/// decades by `dsv41-moe-fused-check`); it needs the GPU stream, so CPU-only tests leave it off.
pub fn set_fast(on: bool) {
    FAST.with(|f| f.set(on));
}

/// Whether this thread runs the one-launch forms (`set_fast`).
pub fn fast() -> bool {
    FAST.with(|f| f.get())
}

/// `quantize_activation` as one Metal launch: a simdgroup is one group of 32 values.
pub fn quantize_activation_launch(x: &Array) -> Result<Array, Exception> {
    let shape = x.shape().to_vec();
    let width = *shape.last().expect("activation has a last axis");
    assert!(width % 32 == 0, "activation width must be a multiple of 32");
    let size: i32 = shape.iter().product();
    KERNEL.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            *k = Some(crate::fastk::MetalKernel::new("dsv41_act_quant", &["x"], &["out"], include_str!("kernels/act_quant.metal"), include_str!("kernels/fp8_header.metal"))?);
        }
        let y = k.as_ref().expect("kernel").apply(
            &[x],
            &crate::fastk::Launch { outputs: &[(&shape, x.dtype())], grid: [size, 1, 1], threadgroup: [32, 1, 1], ints: &[], dtypes: &[("T", x.dtype())], bools: &[] },
        )?;
        Ok(y[0].clone())
    })
}

/// `quantize_activation` on MLX's stock ops: the reference arithmetic the launch is checked against.
pub fn quantize_activation_ops(x: &Array) -> Result<Array, Exception> {
    let dtype = x.dtype();
    let shape = x.shape().to_vec();
    let width = *shape.last().expect("activation has a last axis");
    assert!(width % 32 == 0, "activation width must be a multiple of 32");
    let mut grouped_shape = shape[..shape.len() - 1].to_vec();
    grouped_shape.push(width / 32);
    grouped_shape.push(32);

    let g = x.as_dtype(Dtype::Float32)?.reshape(&grouped_shape)?;
    let amax = maximum(g.abs()?.max_axis(-1, true)?, f32s(1e-4))?;
    // scale = 2^ceil(log2(amax / 448)), from the product's exponent bits (+1 if any mantissa bit is set)
    let (exponent, has_fraction) = exponent_bits(&amax.multiply(f32s(1.0f32 / 448.0f32))?)?;
    let scale = pow2(&exponent.add(has_fraction)?)?;
    let scaled = minimum(maximum(g.divide(&scale)?, f32s(-448.0))?, f32s(448.0))?;
    round_fp8(&scaled)?.multiply(&scale)?.reshape(&shape)?.as_dtype(dtype)
}

/// The 4-bit activation rounding the compressed keys are stored with (`fp4_act_quant` in the reference
/// `kernel.py`; oMLX `_quantize_activation(bits=4)`): values on the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}
/// times one scale per `group_size` channels. `e4m3_scale` picks an FP8 (E4M3) scale, as the compressed
/// key/value rows use (group 16); otherwise the scale is a power of two, as the index keys use (group 32).
/// The result has the dtype of `x`.
pub fn quantize_activation_fp4(x: &Array, group_size: i32, e4m3_scale: bool) -> Result<Array, Exception> {
    if FAST.with(|f| f.get()) && (group_size == 16 || group_size == 32) {
        return quantize_activation_fp4_launch(x, group_size, e4m3_scale);
    }
    quantize_activation_fp4_ops(x, group_size, e4m3_scale)
}

thread_local! {
    static KERNEL_FP4: std::cell::RefCell<Option<crate::fastk::MetalKernel>> = const { std::cell::RefCell::new(None) };
}

/// `quantize_activation_fp4` as one Metal launch (`kernels/act_quant_fp4.metal`): a threadgroup is one group of 16
/// or 32 values.
pub fn quantize_activation_fp4_launch(x: &Array, group_size: i32, e4m3_scale: bool) -> Result<Array, Exception> {
    let shape = x.shape().to_vec();
    let width = *shape.last().expect("activation has a last axis");
    assert!(width % group_size == 0, "activation width must divide by the group size");
    let size: i32 = shape.iter().product();
    KERNEL_FP4.with(|k| {
        let mut k = k.borrow_mut();
        if k.is_none() {
            *k = Some(crate::fastk::MetalKernel::new("dsv41_act_quant_fp4", &["x"], &["out"], include_str!("kernels/act_quant_fp4.metal"), include_str!("kernels/fp8_header.metal"))?);
        }
        let y = k.as_ref().expect("kernel").apply(
            &[x],
            &crate::fastk::Launch {
                outputs: &[(&shape, x.dtype())],
                grid: [size, 1, 1],
                threadgroup: [group_size, 1, 1],
                ints: &[("GS", group_size)],
                dtypes: &[("T", x.dtype())],
                bools: &[("E4M3", e4m3_scale)],
            },
        )?;
        Ok(y[0].clone())
    })
}

/// `quantize_activation_fp4` on MLX's stock ops: the reference arithmetic the launch is checked against.
pub fn quantize_activation_fp4_ops(x: &Array, group_size: i32, e4m3_scale: bool) -> Result<Array, Exception> {
    const LIMIT: f32 = 6.0;
    let dtype = x.dtype();
    let shape = x.shape().to_vec();
    let width = *shape.last().expect("activation has a last axis");
    assert!(width % group_size == 0, "activation width must divide by the group size");
    let mut grouped_shape = shape[..shape.len() - 1].to_vec();
    grouped_shape.push(width / group_size);
    grouped_shape.push(group_size);

    let g = x.as_dtype(Dtype::Float32)?.reshape(&grouped_shape)?;
    let floor = if e4m3_scale { LIMIT * 2f32.powi(-9) } else { LIMIT * 2f32.powi(-126) };
    let amax = maximum(g.abs()?.max_axis(-1, true)?, f32s(floor))?;
    let scale = if e4m3_scale {
        round_fp8(&amax.divide(f32s(LIMIT))?)?
    } else {
        let (exponent, has_fraction) = exponent_bits(&amax.multiply(f32s(1.0f32 / LIMIT))?)?;
        pow2(&exponent.add(has_fraction)?)?
    };
    let scaled = minimum(maximum(g.divide(&scale)?, f32s(-LIMIT))?, f32s(LIMIT))?;
    // midpoints go to the code with an even low bit: (threshold, value, threshold included)
    let a = scaled.abs()?;
    let mut q = a.multiply(f32s(0.0))?;
    for (threshold, value, inclusive) in [(0.25f32, 0.5f32, false), (0.75, 1.0, true), (1.25, 1.5, false), (1.75, 2.0, true), (2.5, 3.0, false), (3.5, 4.0, true), (5.0, 6.0, false)] {
        let over = if inclusive { a.ge(f32s(threshold))? } else { a.gt(f32s(threshold))? };
        q = r#where(&over, f32s(value), &q)?;
    }
    sign(&scaled)?.multiply(q)?.multiply(&scale)?.reshape(&shape)?.as_dtype(dtype)
}
