//! The activation rounding and the hyper-connection mixing against plain-Rust scalar references.
//! Everything runs on the CPU device, so `cargo test` needs no GPU time and no checkpoint.

use deepseek_v41_mlx::{
    attn::Rope,
    hc::{hc_post, hc_pre, rms_norm, HyperConnection},
    quant::{quantize_activation_fp4, quantize_activation_ops, round_fp8},
};
use mlx_rs::{Array, Device, Dtype};

fn on_cpu() {
    Device::set_default(&Device::cpu());
}

/// A small deterministic generator (the tests must not depend on MLX's own random stream).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// E4M3FN rounding of one value: nearest, ties to even, saturating at 448 (the reference `act_quant` grid).
fn round_fp8_scalar(x: f32) -> f32 {
    let a = x.abs().min(448.0);
    if a == 0.0 {
        return 0.0 * x.signum();
    }
    let exponent = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    let step = 2f32.powi((exponent - 3).max(-9));
    let q = ((a / step).round_ties_even() * step).min(448.0);
    q * x.signum()
}

/// `act_quant` for one group of 32 channels.
fn quantize_group_scalar(group: &[f32]) -> Vec<f32> {
    let amax = group.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-4);
    let ratio = amax * (1.0f32 / 448.0f32);
    let bits = ratio.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + if bits & 0x7f_ffff != 0 { 1 } else { 0 };
    let scale = 2f32.powi(exponent);
    group.iter().map(|v| round_fp8_scalar((v / scale).clamp(-448.0, 448.0)) * scale).collect()
}

#[test]
fn fp8_rounding_matches_the_scalar_reference() {
    on_cpu();
    let mut rng = Lcg(1);
    let mut values: Vec<f32> = (0..4096).map(|i| rng.next() * 2f32.powi((i % 23) as i32 - 12)).collect();
    // binade edges, ties, the saturation point and beyond, the smallest steps
    values.extend_from_slice(&[0.0, 1.0, 1.0625, 1.1875, 2.0, 448.0, 449.0, 1e6, -448.0, -1e6, 0.001953125, 0.0029296875, 1e-5, -1e-5, 3.5, 2.5]);
    let got = round_fp8(&Array::from_slice(&values, &[values.len() as i32])).unwrap();
    let got: &[f32] = got.as_slice();
    for (v, g) in values.iter().zip(got) {
        assert_eq!(g.to_bits(), round_fp8_scalar(*v).to_bits(), "value {v}: MLX {g}, scalar {}", round_fp8_scalar(*v));
    }
}

#[test]
fn activation_quantization_matches_the_scalar_reference() {
    on_cpu();
    let mut rng = Lcg(7);
    let (rows, width) = (5usize, 96usize);
    // every row at a different magnitude, one row all zeros, one with a single spike
    let mut x: Vec<f32> = (0..rows * width).map(|i| rng.next() * 10f32.powi((i / width) as i32 - 2)).collect();
    for v in &mut x[width..2 * width] {
        *v = 0.0;
    }
    x[2 * width + 5] = 300.0;
    // on the CPU the op chain (the Metal launch `quantize_activation` takes on the GPU cannot run here)
    let got = quantize_activation_ops(&Array::from_slice(&x, &[rows as i32, width as i32])).unwrap();
    assert_eq!(got.dtype(), Dtype::Float32);
    let got: &[f32] = got.as_slice();
    for (g, chunk) in x.chunks(32).enumerate() {
        let want = quantize_group_scalar(chunk);
        for (i, w) in want.iter().enumerate() {
            let have = got[g * 32 + i];
            assert_eq!(have.to_bits(), w.to_bits(), "group {g} channel {i}: MLX {have}, scalar {w}, input {}", chunk[i]);
        }
    }
}

#[test]
fn hyper_connection_mixes_are_doubly_stochastic_and_post_matches_a_scalar_sum() {
    on_cpu();
    let (rows, n, dim) = (3usize, 4usize, 64usize);
    let mut rng = Lcg(42);
    let mut draw = |count: usize, scale: f32| -> Vec<f32> { (0..count).map(|_| rng.next() * scale).collect() };
    let x = draw(rows * n * dim, 1.5);
    let fn_t = draw(n * dim * (2 + n) * n, 0.2);
    let scale = [0.7f32, 1.3, 0.9];
    let base = draw((2 + n) * n, 0.5);
    let hc = HyperConnection {
        fn_t: Array::from_slice(&fn_t, &[(n * dim) as i32, ((2 + n) * n) as i32]),
        scale: Array::from_slice(&scale, &[3]),
        base: Array::from_slice(&base, &[((2 + n) * n) as i32]),
        n: n as i32,
        norm_eps: 1e-20,
        hc_eps: 1e-6,
        sinkhorn_iters: 20,
    };
    let stream = Array::from_slice(&x, &[rows as i32, n as i32, dim as i32]);
    let mixes = hc.mixes(&stream).unwrap();
    let comb: &[f32] = mixes.comb.as_slice();
    for r in 0..rows {
        for i in 0..n {
            let row: f32 = (0..n).map(|j| comb[r * n * n + i * n + j]).sum();
            let col: f32 = (0..n).map(|j| comb[r * n * n + j * n + i]).sum();
            assert!((row - 1.0).abs() < 2e-3 && (col - 1.0).abs() < 2e-3, "row {r}: row sum {row}, column sum {col}");
        }
    }
    let pre: &[f32] = mixes.pre.as_slice();
    let post: &[f32] = mixes.post.as_slice();
    assert!(pre.iter().all(|v| *v > 0.0 && *v < 1.0 + 1e-5) && post.iter().all(|v| *v >= 0.0 && *v <= 2.0));

    // hc_pre: the weighted sum of the copies
    let collapsed = hc_pre(&stream, &mixes.pre).unwrap();
    let collapsed: &[f32] = collapsed.as_slice();
    for r in 0..rows {
        for d in 0..dim {
            let want: f32 = (0..n).map(|i| x[(r * n + i) * dim + d] * pre[r * n + i]).sum();
            assert!((collapsed[r * dim + d] - want).abs() <= 1e-5 * want.abs().max(1.0), "hc_pre row {r} dim {d}");
        }
    }
    // hc_post: out[r, j, d] = post[r, j] * y[r, d] + sum_i comb[r, i, j] * x[r, i, d]
    let y = draw(rows * dim, 1.0);
    let out = hc_post(&Array::from_slice(&y, &[rows as i32, dim as i32]), &stream, &mixes.post, &mixes.comb).unwrap();
    let out: &[f32] = out.as_slice();
    for r in 0..rows {
        for j in 0..n {
            for d in 0..dim {
                let mut want = post[r * n + j] * y[r * dim + d];
                for i in 0..n {
                    want += comb[r * n * n + i * n + j] * x[(r * n + i) * dim + d];
                }
                let have = out[(r * n + j) * dim + d];
                assert!((have - want).abs() <= 2e-5 * want.abs().max(1.0), "hc_post row {r} copy {j} dim {d}: {have} vs {want}");
            }
        }
    }
    // rms_norm: unit root-mean-square times the gain
    let gain = vec![2.0f32; dim];
    let normed = rms_norm(&Array::from_slice(&y, &[rows as i32, dim as i32]), &Array::from_slice(&gain, &[dim as i32]), 1e-20).unwrap();
    let normed: &[f32] = normed.as_slice();
    for r in 0..rows {
        let rms = (normed[r * dim..(r + 1) * dim].iter().map(|v| v * v).sum::<f32>() / dim as f32).sqrt();
        assert!((rms - 2.0).abs() < 1e-4, "row {r}: rms {rms}");
    }
}

/// Bit patterns of the reference's rotation frequencies (oMLX `_rope_freqs`, dumped with numpy):
/// plain = (64, theta 10000), yarn = (64, theta 160000, original length 65536, factor 16, beta 32 / 1).
const PLAIN_FREQ_BITS: [u32; 32] = [1065353216, 1061157137, 1058010522, 1054337179, 1050798235, 1047712803, 1043732615, 1040747895, 1036831949, 1033475085, 1030116802, 1026341397, 1023510243, 1019364175, 1016180025, 1012562930, 1008981770, 1005959600, 1001931932, 998911607, 995049016, 991652109, 988353832, 984533390, 981668463, 977573004, 974350870, 970790693, 967166816, 964208661, 960132947, 957076594];
const YARN_FREQ_BITS: [u32; 32] = [1065353216, 1060112954, 1056054303, 1051098369, 1046804782, 1042117749, 1037601972, 1033169251, 1028443341, 1024251131, 1019326489, 1015361742, 1010249151, 1006366088, 1001209182, 997081655, 991197921, 985076960, 979287478, 973418702, 966505391, 959469944, 952012877, 943627103, 933484300, 917783504, 913828774, 908753896, 904558591, 899759068, 895336240, 890797133];

#[test]
fn rotation_frequencies_match_the_reference_bit_for_bit() {
    let plain = Rope::new(64, 10000.0);
    let yarn = Rope::new_yarn(64, 160000.0, 65536.0, 16.0, 32.0, 1.0);
    for (i, (have, want)) in plain.freqs().iter().zip(PLAIN_FREQ_BITS).enumerate() {
        assert_eq!(have.to_bits(), want, "plain frequency {i}: {have} vs {}", f32::from_bits(want));
    }
    for (i, (have, want)) in yarn.freqs().iter().zip(YARN_FREQ_BITS).enumerate() {
        assert_eq!(have.to_bits(), want, "yarn frequency {i}: {have} vs {}", f32::from_bits(want));
    }
}

#[test]
fn rotation_table_matches_reference_samples() {
    on_cpu();
    // (first position, count, step) -> bits of cos and sin of the second row, first three frequencies (yarn variant)
    let yarn = Rope::new_yarn(64, 160000.0, 65536.0, 16.0, 32.0, 1.0);
    let cases: [(i32, i32, i32, [u32; 3], [u32; 3]); 3] = [
        (0, 8, 1, [1057640768, 1061540357, 1063512159], [1062693540, 1059224963, 1055469554]),
        (100000, 4, 1, [3205623307, 3212827987, 1064612985], [3209844110, 1023752750, 1050044387]),
        (0, 8, 2, [3201634611, 1044834115, 1058393048], [1063831479, 1065033673, 1062181166]),
    ];
    for (first, count, step, cos_bits, sin_bits) in cases {
        let (cos, sin) = yarn.table((0..count).map(|i| first + i * step));
        let (cos, sin): (&[f32], &[f32]) = (cos.as_slice(), sin.as_slice());
        for k in 0..3 {
            assert_eq!(cos[32 + k].to_bits(), cos_bits[k], "cos, positions from {first} step {step}, frequency {k}");
            assert_eq!(sin[32 + k].to_bits(), sin_bits[k], "sin, positions from {first} step {step}, frequency {k}");
        }
    }
}

/// `_quantize_activation(bits=4)` for one group, in plain float32.
fn quantize_group_fp4_scalar(group: &[f32], e4m3_scale: bool) -> Vec<f32> {
    let limit = 6.0f32;
    let floor = if e4m3_scale { limit * 2f32.powi(-9) } else { limit * 2f32.powi(-126) };
    let amax = group.iter().fold(0f32, |m, v| m.max(v.abs())).max(floor);
    let scale = if e4m3_scale {
        round_fp8_scalar(amax / limit)
    } else {
        let bits = (amax * (1.0f32 / limit)).to_bits();
        2f32.powi(((bits >> 23) & 0xff) as i32 - 127 + if bits & 0x7f_ffff != 0 { 1 } else { 0 })
    };
    group
        .iter()
        .map(|v| {
            let scaled = (v / scale).clamp(-limit, limit);
            let a = scaled.abs();
            let mut q = 0.0f32;
            for (threshold, value, inclusive) in [(0.25f32, 0.5f32, false), (0.75, 1.0, true), (1.25, 1.5, false), (1.75, 2.0, true), (2.5, 3.0, false), (3.5, 4.0, true), (5.0, 6.0, false)] {
                if (inclusive && a >= threshold) || a > threshold {
                    q = value;
                }
            }
            let signed = if scaled > 0.0 { q } else if scaled < 0.0 { -q } else { 0.0 };
            signed * scale
        })
        .collect()
}

#[test]
fn four_bit_activation_quantization_matches_the_scalar_reference() {
    on_cpu();
    for (group_size, e4m3_scale) in [(16usize, true), (32usize, false)] {
        let mut rng = Lcg(11 + group_size as u64);
        let (rows, width) = (6usize, 128usize);
        let mut x: Vec<f32> = (0..rows * width).map(|i| rng.next() * 10f32.powi((i / width) as i32 - 3)).collect();
        for v in &mut x[width..width + 40] {
            *v = 0.0; // all-zero groups take the floor scale
        }
        // exact midpoints of the grid in one group whose largest value makes the scale 1
        x[2 * width..2 * width + 8].copy_from_slice(&[6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]);
        x[2 * width + 8..2 * width + 16].copy_from_slice(&[-0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0]);
        let got = quantize_activation_fp4(&Array::from_slice(&x, &[rows as i32, width as i32]), group_size as i32, e4m3_scale).unwrap();
        let got: &[f32] = got.as_slice();
        for (g, chunk) in x.chunks(group_size).enumerate() {
            let want = quantize_group_fp4_scalar(chunk, e4m3_scale);
            for (i, w) in want.iter().enumerate() {
                let have = got[g * group_size + i];
                assert_eq!(have.to_bits(), w.to_bits(), "group size {group_size}, group {g}, channel {i}: MLX {have}, scalar {w}, input {}", chunk[i]);
            }
        }
    }
}
