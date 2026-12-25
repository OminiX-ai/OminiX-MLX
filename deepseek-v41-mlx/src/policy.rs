//! Round policy for several requests decoding together (a "group round"): one stage pass drafts a block for every
//! request, the group's verify rows are bought together, one batched forward verifies them.
//!
//! Three pieces, each measured on four tensor-split M5 Ultra before it was written down here:
//!
//! * [`GroupCost`]: what a group's verify costs, learned from the rounds themselves. A fitted shape scaled by one
//!   factor (12 + 4.6 a request + 4.4 a draft row, fitted on one machine) priced a draft row at almost a whole
//!   request; on the tensor split a plain step is 8 + 2.6 a request and a draft row 2.0 ms, so the fitted shape
//!   bought too few rows.
//! * [`choose_group_rows`]: the verify rows that buy the most expected tokens per millisecond.
//! * [`GroupDrafting`]: whether the group drafts at all, decided once for the group from many rounds. A backoff kept
//!   per request (three-round average, a loss doubles the wait) stopped drafting although it paid: a request's round
//!   is judged by its own accepted drafts (none in a third of the rounds), and the fewer requests draft the more of
//!   the stage pass each one bears. With two requests drafted rounds bought 1,142 ms of plain steps for 759 ms and
//!   drafting still fell from 28% of the request rounds to 4%.
//!
//! Nothing here touches MLX; the engine feeds it times and acceptances and reads decisions back.

/// Rows one group round verifies in all.
pub const MAX_GROUP_ROWS: usize = 16;

/// What a group's verify costs in ms: its plain step by the number of requests, and what one draft row adds.
#[derive(Clone, Debug)]
pub struct GroupCost {
    /// The fitted shape's scale, used until this machine's rounds are known.
    pub scale: f32,
    plain: [f32; MAX_GROUP_ROWS + 1],
    plain_n: [u32; MAX_GROUP_ROWS + 1],
    row: f32,
    row_n: u32,
    /// A single request's measured cost of one more verify row, 0 where unknown: the first guess for a group's.
    pub row_hint: f32,
    /// Policy v2 (`group_policy_v2`): drafted rounds' verify ms by (requests, rows in all), a moving average learned
    /// from every round whether v2 is on or not, so it is warm when switched on.
    tab: Box<[[f32; MAX_GROUP_ROWS + 1]; MAX_GROUP_ROWS + 1]>,
    tab_n: Box<[[u32; MAX_GROUP_ROWS + 1]; MAX_GROUP_ROWS + 1]>,
}

impl Default for GroupCost {
    fn default() -> Self {
        Self {
            scale: 1.0,
            plain: [0.0; MAX_GROUP_ROWS + 1],
            plain_n: [0; MAX_GROUP_ROWS + 1],
            row: 0.0,
            row_n: 0,
            row_hint: 0.0,
            tab: Box::new([[0.0; MAX_GROUP_ROWS + 1]; MAX_GROUP_ROWS + 1]),
            tab_n: Box::new([[0; MAX_GROUP_ROWS + 1]; MAX_GROUP_ROWS + 1]),
        }
    }
}

impl GroupCost {
    const BASE: f32 = 12.0;
    const PER_STATE: f32 = 4.6;
    const PER_ROW: f32 = 4.4;
    /// Plain steps of one group size, or draft rows in all, before a measured price is trusted.
    const MIN_SAMPLES: u32 = 8;

    fn prior(states: usize, rows: usize) -> f32 {
        Self::BASE + Self::PER_STATE * states as f32 + Self::PER_ROW * rows.saturating_sub(states) as f32
    }

    fn plain_known(&self, states: usize) -> bool {
        (1..=MAX_GROUP_ROWS).contains(&states) && self.plain_n[states] >= Self::MIN_SAMPLES
    }

    /// A plain step of `states` requests: measured, on the line between the two nearest measured sizes, or the
    /// nearest measured size's price moved along the fitted shape.
    pub fn plain_ms(&self, states: usize) -> f32 {
        if self.plain_known(states) {
            return self.plain[states];
        }
        let lo = (1..states).rev().find(|&k| self.plain_known(k));
        let hi = (states + 1..=MAX_GROUP_ROWS).find(|&k| self.plain_known(k));
        match (lo, hi) {
            (Some(l), Some(h)) => self.plain[l] + (self.plain[h] - self.plain[l]) * (states - l) as f32 / (h - l) as f32,
            (Some(k), None) | (None, Some(k)) => self.plain[k] * Self::prior(states, states) / Self::prior(k, k),
            (None, None) => self.scale * Self::prior(states, states),
        }
    }

    /// What one more verify row costs (`ROW_US`, when set, in its place: a lab switch).
    pub fn row_ms(&self) -> f32 {
        let fixed = ROW_US.load(std::sync::atomic::Ordering::Relaxed);
        if fixed > 0 {
            return fixed as f32 / 1000.0;
        }
        self.row_learned_ms()
    }

    /// The learned price of a draft row (`row_ms` without the `ROW_US` override).
    pub fn row_learned_ms(&self) -> f32 {
        if self.row_n >= Self::MIN_SAMPLES {
            self.row
        } else if self.row_hint > 0.0 {
            self.row_hint
        } else {
            self.scale * Self::PER_ROW
        }
    }

    /// `ms` at the learned row price whatever `ROW_US` says (what the model has learned, for its tests and logs).
    pub fn ms_learned(&self, states: usize, rows: usize) -> f32 {
        self.plain_ms(states) + self.row_learned_ms() * rows.saturating_sub(states) as f32
    }

    /// Policy v2's price of a verify: the measured (requests, rows) cell where it has `MIN_SAMPLES` rounds, else `ms`.
    pub fn ms_v2(&self, states: usize, rows: usize) -> f32 {
        if (1..=MAX_GROUP_ROWS).contains(&states) && (states..=MAX_GROUP_ROWS).contains(&rows) && self.tab_n[states][rows] >= Self::MIN_SAMPLES {
            return self.tab[states][rows];
        }
        self.ms(states, rows)
    }

    /// The verify of `rows` rows over `states` requests.
    pub fn ms(&self, states: usize, rows: usize) -> f32 {
        // a group round's draft rows at the fixed price (`ROW_US`), a lone round's at the learned one
        let row = if states >= 2 { self.row_ms() } else { self.row_learned_ms() };
        self.plain_ms(states) + row * rows.saturating_sub(states) as f32
    }

    /// A verify of `rows` rows over `states` requests took `took` ms. Nothing makes a step faster than it is, while a
    /// stall makes one slower: the first samples of a size keep their fastest, then a faster one moves the price three
    /// times as far as a slower one.
    pub fn sample(&mut self, states: usize, rows: usize, took: f32) {
        if !took.is_finite() || took <= 0.0 || states == 0 || states > MAX_GROUP_ROWS || rows < states {
            return;
        }
        let want = took / Self::prior(states, rows);
        self.scale += 0.1 * (want.clamp(self.scale * 0.8, self.scale * 1.25) - self.scale);
        // policy v2's table: the same rule as the plain prices (the first samples keep their fastest, then a faster
        // round moves the cell three times as far as a slower one, a stall's share capped)
        if rows <= MAX_GROUP_ROWS {
            let (cur, n) = (self.tab[states][rows], self.tab_n[states][rows]);
            self.tab[states][rows] = if n == 0 {
                took
            } else if n < Self::MIN_SAMPLES {
                cur.min(took)
            } else if took < cur {
                cur + 0.3 * (took - cur)
            } else {
                cur + 0.1 * (took.min(cur * 1.25) - cur)
            };
            self.tab_n[states][rows] = n.saturating_add(1);
        }
        if rows == states {
            let cur = self.plain[states];
            self.plain[states] = if self.plain_n[states] == 0 {
                took
            } else if self.plain_n[states] < Self::MIN_SAMPLES {
                cur.min(took)
            } else if took < cur {
                cur + 0.3 * (took - cur)
            } else {
                cur + 0.1 * (took.min(cur * 1.25) - cur)
            };
            self.plain_n[states] = self.plain_n[states].saturating_add(1);
            return;
        }
        // A drafted round: its draft rows share what it took beyond a plain step of its size.
        if !self.plain_known(states) {
            return;
        }
        let extra = (rows - states) as f32;
        let cur = self.row_learned_ms();
        let per = ((took - self.plain[states]) / extra).clamp(cur * 0.5, cur * 1.5);
        self.row = cur + 0.05 * extra.min(4.0) * (per - cur);
        self.row_n = self.row_n.saturating_add((rows - states) as u32);
    }
}

/// Lab switches of the group policy (`Op::Set`: `group_row_us`, `group_never_skip`): a draft row's price in us in
/// place of the learned one (0: learned), and group rounds that always draft (no rest rounds).
/// Default 1,600 us for group rounds (lone rounds keep the learned price): the learned price drifted to 2.65-2.69 ms
/// in the second AgentX run (eng_b, 2026-11-29) where verify blocks of five sessions cost 1.4-1.8 ms a row
/// (`--block-cost-slots`, windows 135 and 138): drafted rounds are measured against plain ones priced at warm-up, so
/// everything a long-context round adds lands on its draft rows; window 139 (five streams after 57K, three pairs)
/// learned 260.0 / 245.2 tok/s own / wall against 269.0 / 251.1 at 1,600.
pub static ROW_US: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1600);
/// On by default since 2026-11-29: with rests, group drafting bought ~0.4% over plain steps at 6 x 57K, without them
/// ~3% (windows 97-102); `DSV41_GROUP_RESTS=1` or the `group_never_skip` switch at 0 brings the rests back.
pub static NEVER_SKIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `DSV41_GROUP_RESTS=1`: the rest rounds back (read once, at the first group round).
pub fn rests_from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var("DSV41_GROUP_RESTS").is_ok() {
            NEVER_SKIP.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
}
/// `group_verify_each`: a group round verifies each session's block alone (a lab switch).
pub static VERIFY_EACH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Group rounds' drafts by block position (0 to 3): verified, accepted, and the summed predicted acceptance (its
/// chained probability, in millionths), for the comparison with mlx-serve's `acc_pos`.
pub static GROUP_POS: [[std::sync::atomic::AtomicU64; 3]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 4];

/// A row count within this share of the best rate loses to the cheaper one: per mille (default 20 = 0.02), or the
/// server's `group_row_tie` switch (a reloadable policy parameter for the RSI loop, 2026-11-30).
pub static ROW_TIE_PM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(20);
/// Lone-round tie tolerance in per mille (`lone_row_tie` switch, `DSV41_LONE_ROW_TIE_PM`, default 5 = 0.5%):
/// smaller than `ROW_TIE_PM` (20) so lone DSpark rounds keep a 4th/5th draft whenever verifying it strictly increases
/// tokens/ms (sentinel `u32::MAX` = unread).
pub static LONE_ROW_TIE_PM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

pub fn lone_row_tie_pm() -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = LONE_ROW_TIE_PM.load(Relaxed);
    if v <= 500 {
        return v;
    }
    let env_v = std::env::var("DSV41_LONE_ROW_TIE_PM").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(5).min(500);
    LONE_ROW_TIE_PM.store(env_v, Relaxed);
    env_v
}

/// Minimum relative tokens/ms gain (in per mille, default 15 = 1.5%) required for a lone 2-branch speculative tree
/// to beat the best linear plan (`tree_margin_pm` switch, `DSV41_TREE_MARGIN_PM`; sentinel `u32::MAX` = unread).
pub static TREE_MARGIN_PM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

pub fn tree_margin_pm() -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    let v = TREE_MARGIN_PM.load(Relaxed);
    if v <= 500 {
        return v;
    }
    let env_v = std::env::var("DSV41_TREE_MARGIN_PM").ok().and_then(|s| s.parse::<u32>().ok()).unwrap_or(15).min(500);
    TREE_MARGIN_PM.store(env_v, Relaxed);
    env_v
}
/// The most rows a group verify buys (sessions + drafts): `MAX_GROUP_ROWS` (the arrays' size) or less, the server's
/// `group_row_cap` switch (a reloadable policy parameter for the RSI loop, 2026-11-30).
pub static ROW_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(MAX_GROUP_ROWS);

/// Policy v2 (`group_policy_v2` switch, DEFAULT ON since 2026-11-30 (e13), the user's native policy variant): the
/// group verify priced from the measured (requests, rows) table (`GroupCost::ms_v2`) and each draft's chained
/// acceptance scaled by its block position's accepted / predicted ratio so far (`GROUP_POS`, the confidence head
/// over-predicts 3-5%). Measured on the live engine (e12, fixed batches, 16 A/B/A/B/A comparisons over frozen and
/// held-out sets of 5 and 3 conversations at ~72K and ~202K tokens): +1.5% committed tokens a second (13 of 16 ahead,
/// t 4.1), p90 token gaps +0.4 ms. The switch at 0 brings back the flat-price policy.
pub static POLICY_V2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn policy_v2() -> bool {
    POLICY_V2.load(std::sync::atomic::Ordering::Relaxed)
}

/// Policy v2's calibration of block position `j` (0-based): accepted / predicted from `GROUP_POS`, a prior of 50
/// drafts at 1.0, within 0.7 ..= 1.1.
fn calibration(j: usize) -> f32 {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(c) = GROUP_POS.get(j) else { return 1.0 };
    let (acc, pred) = (c[1].load(Relaxed) as f32, c[2].load(Relaxed) as f32 / 1e6);
    ((acc + 50.0) / (pred + 50.0)).clamp(0.7, 1.1)
}

/// `ROW_CAP` within 1 ..= `MAX_GROUP_ROWS`.
pub fn row_cap() -> usize {
    ROW_CAP.load(std::sync::atomic::Ordering::Relaxed).clamp(1, MAX_GROUP_ROWS)
}

/// Verify rows for requests sharing one batched verify. `p[k][j]` is the probability that request k's draft j is
/// accepted given its earlier drafts were; `cost(rows)` the verify's ms at `rows` rows in all, one row a request being
/// the plain step. The most tokens any r rows buy are the r likeliest drafts (a request's in order), so the choice is
/// the r with the best expected tokens per ms, the fewer rows on a near tie. Returns each request's drafts to verify
/// and the expected tokens of the round.
pub fn choose_group_rows(p: &[&[f32]], cost: impl Fn(usize) -> f32) -> (Vec<u32>, f32) {
    let n = p.len();
    assert!((1..=MAX_GROUP_ROWS).contains(&n));
    let mut alive = vec![1.0f32; n];
    let mut next = vec![0usize; n];
    let mut picks: Vec<usize> = Vec::new();
    let mut tokens = vec![n as f32];
    let cap = row_cap();
    let use_cal = policy_v2() && n >= 2;
    while n + picks.len() < cap {
        // (k, the chained probability, its expected tokens: v2 scales group rounds by position calibration;
        // lone rounds are already calibrated near 1.00 and must not inherit group-round calibration)
        let mut best: Option<(usize, f32, f32)> = None;
        for k in 0..n {
            if let Some(&pk) = p[k].get(next[k]) {
                let g = alive[k] * if pk >= 0.0 { pk.min(1.0) } else { 0.0 }; // a NaN is no acceptance
                let e = if use_cal { g * calibration(next[k]) } else { g };
                if e > best.map_or(0.0, |b| b.2) {
                    best = Some((k, g, e));
                }
            }
        }
        let Some((k, g, e)) = best else { break };
        alive[k] = g;
        next[k] += 1;
        picks.push(k);
        tokens.push(tokens[tokens.len() - 1] + e);
    }
    let rate = |i: usize| tokens[i] / cost(n + i);
    let best = (0..tokens.len()).map(rate).fold(0.0f32, f32::max);
    let tie = if n == 1 { lone_row_tie_pm() } else { ROW_TIE_PM.load(std::sync::atomic::Ordering::Relaxed) } as f32 / 1000.0;
    let chosen = (0..tokens.len()).find(|&i| rate(i) >= best * (1.0 - tie)).unwrap_or(0);
    let mut drafts = vec![0u32; n];
    for &k in &picks[..chosen] {
        drafts[k] += 1;
    }
    (drafts, tokens[chosen])
}

/// Chooses `(take_a, take_b)` drafts for a lone 2-branch speculative tree (forking at depth 1 after committed root
/// `t1`):
/// - Branch A (primary): `p_a[0..]` chained probabilities for `a0, a1, ...` (`1 + take_a` verify rows).
/// - Branch B (runner-up at depth 1, starting with `b0 != a0`): `p_b0` is the estimated `P(a0 rejected AND b0 accepted)`
///   and `p_b_cont[0..]` are the chained continuation probabilities for `b1, b2, ...` given `b0` is accepted (`1 + take_b`
///   verify rows in the 2-slot `step_block`).
/// Returns `(take_a, 0)` unless a 2-branch tree beats the best linear tokens/ms rate by at least `tree_margin_pm()`.
pub fn choose_tree_rows(
    p_a: &[f32],
    p_b0: f32,
    p_b_cont: &[f32],
    linear_cost: impl Fn(usize) -> f32,
    tree_cost: impl Fn(usize, usize) -> f32,
) -> (usize, usize) {
    let cap = row_cap();
    let max_a = p_a.len().min(cap.saturating_sub(1));
    let mut exp_a = Vec::with_capacity(max_a + 1);
    exp_a.push(1.0f32);
    let mut chain = 1.0f32;
    for &pk in p_a.iter().take(max_a) {
        let q = if pk >= 0.0 { pk.min(1.0) } else { 0.0 };
        chain *= q;
        exp_a.push(exp_a[exp_a.len() - 1] + chain);
    }
    let lin_rate = |i: usize| exp_a[i] / linear_cost(1 + i).max(1e-3);
    let best_lin_rate = (0..=max_a).map(lin_rate).fold(0.0f32, f32::max);
    let tie = lone_row_tie_pm() as f32 / 1000.0;
    let best_lin_a = (0..=max_a).find(|&i| lin_rate(i) >= best_lin_rate * (1.0 - tie)).unwrap_or(0);

    if !p_b0.is_finite() || p_b0 <= 0.12 || cap < 4 || max_a == 0 {
        return (best_lin_a, 0);
    }
    let max_b = (1 + p_b_cont.len()).min(cap.saturating_sub(3));
    let mut exp_b = Vec::with_capacity(max_b + 1);
    exp_b.push(0.0f32);
    let mut b_chain = p_b0.clamp(0.0, 1.0);
    exp_b.push(b_chain);
    for &pk in p_b_cont.iter().take(max_b.saturating_sub(1)) {
        let q = if pk >= 0.0 { pk.min(1.0) } else { 0.0 };
        b_chain *= q;
        exp_b.push(exp_b[exp_b.len() - 1] + b_chain);
    }

    let mut best_tree = (best_lin_a, 0usize, best_lin_rate);
    for ta in 1..=max_a {
        for tb in 1..=max_b {
            let total_rows = (1 + ta) + (1 + tb);
            if total_rows > cap {
                continue;
            }
            let rate = (exp_a[ta] + exp_b[tb]) / tree_cost(1 + ta, 1 + tb).max(1e-3);
            if rate > best_tree.2 {
                best_tree = (ta, tb, rate);
            }
        }
    }
    let margin = tree_margin_pm() as f32 / 1000.0;
    if best_tree.1 > 0 && best_tree.2 >= best_lin_rate * (1.0 + margin) {
        (best_tree.0, best_tree.1)
    } else {
        (best_lin_a, 0)
    }
}

/// Whether a group round drafts: one decision for the group, from what its drafted rounds bought (the plain steps
/// their accepted drafts would have cost) against what they spent (the stage pass and the drafts' verify rows), both
/// averaged over many rounds. While that pays, every request joins every round's one stage pass; where it does not,
/// the group skips `REST` rounds and then drafts `PROBE` rounds to look again.
#[derive(Clone, Debug, Default)]
pub struct GroupDrafting {
    pub gain: f32,
    pub spent: f32,
    n: u32,
    owed: u32,
    probing: u32,
    pub skipped: u64,
    pub probes: u64,
}

impl GroupDrafting {
    const ALPHA: f32 = 0.08;
    /// Drafted rounds before the averages may stop the drafting.
    const WARMUP: u32 = 12;
    const REST: u32 = 24;
    const PROBE: u32 = 6;
    /// Drafting within this share of paying for itself goes on: the averages are no finer.
    const MARGIN: f32 = 0.95;

    pub fn should_draft(&mut self) -> bool {
        if self.owed == 0 {
            return true;
        }
        self.owed -= 1;
        self.skipped += 1;
        if self.owed == 0 {
            self.probing = Self::PROBE;
            self.probes += 1;
        }
        false
    }

    /// A drafted round: `gain` ms of plain group steps its accepted drafts would have cost, `spent` ms for its stage
    /// pass and the verify rows of its drafts.
    pub fn record(&mut self, gain: f32, spent: f32) {
        if !gain.is_finite() || !spent.is_finite() || spent <= 0.0 {
            return;
        }
        if self.n == 0 {
            self.gain = gain;
            self.spent = spent;
        } else {
            self.gain += Self::ALPHA * (gain - self.gain);
            self.spent += Self::ALPHA * (spent - self.spent);
        }
        self.n = self.n.saturating_add(1);
        if self.probing > 0 {
            self.probing -= 1;
            if self.probing > 0 {
                return;
            }
        }
        if self.n >= Self::WARMUP && self.gain < self.spent * Self::MARGIN {
            self.owed = Self::REST;
        }
    }
}

/// The backoff a single request keeps (three-round average, a losing round doubles the wait up to 32 rounds), as the
/// reference server runs it; kept here for the comparison in the tests.
#[derive(Clone, Debug)]
pub struct SlotDrafting {
    gain: f32,
    wall: f32,
    owed: u32,
    period: u32,
    pub skipped: u64,
}

impl Default for SlotDrafting {
    fn default() -> Self {
        Self { gain: 0.0, wall: 0.0, owed: 0, period: 1, skipped: 0 }
    }
}

impl SlotDrafting {
    const MAX_PERIOD: u32 = 32;
    const ALPHA: f32 = 0.3;

    pub fn should_draft(&mut self) -> bool {
        if self.owed > 0 {
            self.owed -= 1;
            self.skipped += 1;
            return false;
        }
        true
    }

    pub fn record(&mut self, gain: f32, took: f32) {
        let wall = took.min(2.0 * if self.wall > 0.0 { self.wall } else { gain });
        if self.wall <= 0.0 {
            self.gain = gain;
            self.wall = wall;
        } else {
            self.gain += Self::ALPHA * (gain - self.gain);
            self.wall += Self::ALPHA * (wall - self.wall);
        }
        if self.gain >= self.wall {
            self.owed = 0;
            self.period = (self.period / 2).max(1);
        } else {
            self.owed = self.period;
            self.period = (self.period * 2).min(Self::MAX_PERIOD);
        }
    }
}
