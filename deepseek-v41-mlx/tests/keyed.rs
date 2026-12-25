//! Keyed sampling and keyed drafts (`deepseek_v41_mlx::keyed`): pure arithmetic, no MLX device needed.

use deepseek_v41_mlx::keyed::{candidates, draft, gumbel, sample, serial_accept, uniform, Cut};

/// A small deterministic generator for test inputs (not the sampler's hash).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / 16_777_216.0
    }
    fn normal(&mut self) -> f32 {
        let (a, b) = (self.next().max(1e-7), self.next());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f32::consts::PI * b).cos()
    }
}

#[test]
fn uniform_matches_an_independent_implementation() {
    // (seed, position, id, bits of the f32) computed with 64-bit integer arithmetic outside this crate.
    let cases: [(u64, u32, u32, u32); 5] = [
        (0x0, 0, 0, 0x3e4ffa2e),
        (0x1, 2, 3, 0x3f653462),
        (0x1234_5678_9abc_def0, 77, 129_279, 0x3b269880),
        (u64::MAX, u32::MAX, u32::MAX, 0x3ebc25b3),
        (0x2a, 1000, 64_640, 0x3d984094),
    ];
    for (seed, pos, id, bits) in cases {
        assert_eq!(uniform(seed, pos, id).to_bits(), bits, "seed {seed:#x} pos {pos} id {id}");
    }
}

#[test]
fn uniform_stays_inside_the_open_interval_and_gumbel_is_finite() {
    for pos in 0..2000u32 {
        for id in [0u32, 1, 129_279] {
            let u = uniform(7, pos, id);
            assert!(u > 0.0 && u < 1.0);
            assert!(gumbel(7, pos, id).is_finite());
        }
    }
}

#[test]
fn draws_follow_the_softmax_at_the_request_temperature() {
    let p = [0.5f32, 0.3, 0.15, 0.05];
    let logits: Vec<f32> = p.iter().map(|v| v.ln()).collect();
    for (temperature, want) in [(1.0f32, p.to_vec()), (0.5, {
        let sq: Vec<f32> = p.iter().map(|v| v * v).collect();
        let s: f32 = sq.iter().sum();
        sq.iter().map(|v| v / s).collect()
    })] {
        let n = 200_000u32;
        let mut hits = [0u32; 4];
        for pos in 0..n {
            hits[sample(&logits, temperature, &Cut::default(), 99, pos) as usize] += 1;
        }
        for (h, w) in hits.iter().zip(&want) {
            let f = *h as f32 / n as f32;
            assert!((f - w).abs() < 0.006, "temperature {temperature}: frequency {f} against {w}");
        }
    }
}

#[test]
fn the_cut_keeps_what_its_names_say() {
    let logits = [0.5f32.ln(), 0.3f32.ln(), 0.15f32.ln(), 0.05f32.ln()];
    assert_eq!(candidates(&logits, 1.0, &Cut::default()), vec![0, 1, 2, 3]);
    assert_eq!(candidates(&logits, 1.0, &Cut { top_k: 2, ..Cut::default() }), vec![0, 1]);
    assert_eq!(candidates(&logits, 1.0, &Cut { top_p: 0.75, ..Cut::default() }), vec![0, 1]);
    assert_eq!(candidates(&logits, 1.0, &Cut { min_p: 0.5, ..Cut::default() }), vec![0, 1]);
    // A draw never leaves the cut.
    for pos in 0..5000u32 {
        assert!(sample(&logits, 1.0, &Cut { top_k: 2, ..Cut::default() }, 3, pos) < 2);
    }
}

#[test]
fn a_draft_over_the_same_logits_is_the_draw() {
    let mut rng = Lcg(11);
    for pos in 0..3000u32 {
        let logits: Vec<f32> = (0..96).map(|_| 2.0 * rng.normal()).collect();
        assert_eq!(draft(&logits, 0.8, 5, pos), sample(&logits, 0.8, &Cut::default(), 5, pos));
    }
}

#[test]
fn keyed_drafts_match_the_draw_more_often_than_greedy_drafts() {
    // Target logits and a draft head that sees them through noise: how often each kind of draft equals the keyed
    // draw of the target at temperature 1 (what the serial accept keeps), over the same positions.
    let mut rng = Lcg(2026);
    let (mut keyed, mut greedy, n) = (0u32, 0u32, 20_000u32);
    for pos in 0..n {
        let target: Vec<f32> = (0..64).map(|_| 2.0 * rng.normal()).collect();
        let head: Vec<f32> = target.iter().map(|t| t + 0.7 * rng.normal()).collect();
        let draw = sample(&target, 1.0, &Cut::default(), 17, pos);
        keyed += (draft(&head, 1.0, 17, pos) == draw) as u32;
        greedy += (draft(&head, 0.0, 17, pos) == draw) as u32;
    }
    let (k, g) = (keyed as f32 / n as f32, greedy as f32 / n as f32);
    println!("kept: keyed drafts {k:.3}, greedy drafts {g:.3}");
    assert!(k > g + 0.05, "keyed {k} against greedy {g}");
}

#[test]
fn the_serial_accept_keeps_the_matching_prefix() {
    assert_eq!(serial_accept(&[5, 6, 7], &[5, 6, 9, 1]), 2);
    assert_eq!(serial_accept(&[5, 6, 7], &[4, 6, 7, 1]), 0);
    assert_eq!(serial_accept(&[5, 6], &[5, 6, 8]), 2);
    assert_eq!(serial_accept(&[], &[3]), 0);
}
