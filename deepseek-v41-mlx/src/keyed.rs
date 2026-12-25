//! Keyed sampling, and drafts drawn with the sampler's own noise.
//!
//! mlx-serve's keyed sampler (`src/engines/mlx/sampling/keyed_sample.zig`, kernel `msv_keyed_sample`) draws the token
//! at absolute position `p` as the arg-max over the candidates of `logit / T + g(seed, p, id)`, where `g` is Gumbel
//! noise from a hash of the request's seed, the position and the token id. Because the noise depends on nothing else,
//! a verify row draws the very token serial decoding would draw at that position, and a *draft* can be drawn with the
//! same noise over the draft head's logits: `argmax(draft_logit + T * g)`. A draft is kept only while it equals the
//! keyed draw at its position, so the emitted text is what serial keyed sampling emits; drawing the draft with the
//! shared noise only raises how often it matches. Measured on DeepSeek-V4.1-Flash (two M5 Ultra, temperature 1.0,
//! 2026-11-24): 105 against 93 tokens a second for greedy drafts, no change at temperature 0.6.
//!
//! The hash and the noise here are the kernel's arithmetic bit for bit (`tests/keyed.rs` pins values computed by an
//! independent implementation). The candidate cut (`Cut`) follows the usual top-k / top-p / min-p definitions; the
//! kernel's own selection order among equal values is not reproduced.

/// splitmix64's finalizer.
pub fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The uniform in (0, 1) keyed by `seed`, absolute position `pos` and token `id`: 24 bits, never 0 or 1.
pub fn uniform(seed: u64, pos: u32, id: u32) -> f32 {
    let mut x = mix(seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
    x = mix(x ^ (pos as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
    x = mix(x ^ id as u64);
    ((x >> 40) as u32 as f32 + 0.5f32) * (1.0f32 / 16_777_216.0f32)
}

/// The Gumbel noise of token `id` at position `pos`.
pub fn gumbel(seed: u64, pos: u32, id: u32) -> f32 {
    -(-uniform(seed, pos, id).ln()).ln()
}

/// Which tokens a draw may pick. The default keeps every token.
#[derive(Clone, Copy, Debug)]
pub struct Cut {
    /// Keep the `top_k` most likely tokens (0: all).
    pub top_k: usize,
    /// Keep the smallest set of most likely tokens whose probability reaches `top_p` (1.0: all).
    pub top_p: f32,
    /// Keep tokens at least `min_p` times as likely as the most likely one (0.0: all).
    pub min_p: f32,
}

impl Default for Cut {
    fn default() -> Self {
        Self { top_k: 0, top_p: 1.0, min_p: 0.0 }
    }
}

/// The token ids `cut` keeps for `logits` at `temperature`, most likely first.
pub fn candidates(logits: &[f32], temperature: f32, cut: &Cut) -> Vec<u32> {
    let inv_t = 1.0 / temperature.max(1e-6);
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    // Most likely first; equal logits by ascending id.
    order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    if order.is_empty() {
        return order;
    }
    let top = logits[order[0] as usize] * inv_t;
    let mass: f64 = order.iter().map(|&i| ((logits[i as usize] * inv_t - top) as f64).exp()).sum();
    let mut keep = order.len();
    if cut.top_k > 0 {
        keep = keep.min(cut.top_k);
    }
    if cut.min_p > 0.0 {
        let floor = top + cut.min_p.ln();
        keep = keep.min(order.iter().take_while(|&&i| logits[i as usize] * inv_t >= floor).count().max(1));
    }
    if cut.top_p < 1.0 {
        let mut acc = 0.0f64;
        let mut n = 0;
        for &i in order.iter().take(keep) {
            n += 1;
            acc += ((logits[i as usize] * inv_t - top) as f64).exp() / mass;
            if acc >= cut.top_p as f64 {
                break;
            }
        }
        keep = n.max(1);
    }
    order.truncate(keep);
    order
}

/// The keyed draw at position `pos`: the candidate with the largest `logit / temperature + gumbel`.
pub fn sample(logits: &[f32], temperature: f32, cut: &Cut, seed: u64, pos: u32) -> u32 {
    let inv_t = 1.0 / temperature.max(1e-6);
    let mut best = (f32::NEG_INFINITY, 0u32);
    for id in candidates(logits, temperature, cut) {
        let score = logits[id as usize] * inv_t + gumbel(seed, pos, id);
        if score > best.0 {
            best = (score, id);
        }
    }
    best.1
}

/// A draft for position `pos` over the draft head's `logits`: the token with the largest `logit + temperature *
/// gumbel`, the noise `sample` uses at that position. No candidate cut: a draft outside the sampler's cut is simply
/// never kept. At temperature 0 this is the greedy draft.
pub fn draft(logits: &[f32], temperature: f32, seed: u64, pos: u32) -> u32 {
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (id, &l) in logits.iter().enumerate() {
        let score = if temperature > 0.0 { l + temperature * gumbel(seed, pos, id as u32) } else { l };
        if score > best.0 {
            best = (score, id as u32);
        }
    }
    best.1
}

/// The serial accept: draft `i` stays while it equals draw `i` (the keyed draw of the verify row before it); the
/// number of drafts kept. The token after the kept prefix is `draws[kept]`.
pub fn serial_accept(drafts: &[u32], draws: &[u32]) -> usize {
    drafts.iter().zip(draws).take_while(|(d, x)| d == x).count()
}
