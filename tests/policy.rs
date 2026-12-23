//! The group round policy against a small model of the cluster it was measured on (four tensor-split M5 Ultra):
//! a plain step of n requests costs 8.2 + 2.6 n ms, a draft row 2.0 ms, a stage pass 2.9 + 0.6 ms a drafting request,
//! and a draft is accepted with probability 0.7 given the drafts before it were.

use deepseek_v41_mlx::policy::{choose_group_rows, GroupCost, GroupDrafting, SlotDrafting, MAX_GROUP_ROWS};

static GLOBAL_POLICY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn plain(n: usize) -> f32 {
    8.2 + 2.6 * n as f32
}
const ROW: f32 = 2.0;
const P: f32 = 0.7;
const BLOCK: usize = 5;

fn stage_pass(slots: usize) -> f32 {
    2.9 + 0.6 * slots as f32
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Plain,
    PerSlot,
    Group,
}

/// Tokens per ms over `rounds` rounds of `n` requests, and the share of request rounds that drafted.
fn run(n: usize, mode: Mode, rounds: usize, seed: u64) -> (f32, f32) {
    let mut rng = Rng(seed);
    let mut slots = vec![SlotDrafting::default(); n];
    let mut group = GroupDrafting::default();
    let (mut tokens, mut ms, mut drafted) = (0.0f32, 0.0f32, 0usize);
    let probs = [P; BLOCK];
    for _ in 0..rounds {
        let drafts_k: Vec<bool> = match mode {
            Mode::Plain => vec![false; n],
            Mode::PerSlot => slots.iter_mut().map(|s| s.should_draft()).collect(),
            Mode::Group => vec![group.should_draft(); n],
        };
        let n_stage = drafts_k.iter().filter(|&&d| d).count();
        drafted += n_stage;
        let p: Vec<&[f32]> = drafts_k.iter().map(|&d| if d { &probs[..] } else { &probs[..0] }).collect();
        let (rows_k, _) = choose_group_rows(&p, |r| plain(n) + ROW * (r - n) as f32);
        let rows: usize = n + rows_k.iter().sum::<u32>() as usize;
        let pass = if n_stage > 0 { stage_pass(n_stage) } else { 0.0 };
        ms += pass + plain(n) + ROW * (rows - n) as f32;
        let token_ms = plain(n) / n as f32;
        let (mut gain_all, mut spent_all) = (0.0f32, pass);
        for k in 0..n {
            let mut a = 0u32;
            while a < rows_k[k] && rng.unit() < P {
                a += 1;
            }
            tokens += 1.0 + a as f32;
            if drafts_k[k] {
                let gain = a as f32 * token_ms;
                gain_all += gain;
                spent_all += rows_k[k] as f32 * ROW;
                if mode == Mode::PerSlot {
                    slots[k].record(gain, pass / n_stage as f32 + rows_k[k] as f32 * ROW);
                }
            }
        }
        if mode == Mode::Group && n_stage > 0 {
            group.record(gain_all, spent_all);
        }
    }
    (tokens / ms, drafted as f32 / (rounds * n) as f32)
}

#[test]
fn two_requests_group_drafting_pays_where_the_per_slot_backoff_gives_up() {
    let (plain_rate, _) = run(2, Mode::Plain, 4000, 7);
    let (slot_rate, slot_share) = run(2, Mode::PerSlot, 4000, 7);
    let (group_rate, group_share) = run(2, Mode::Group, 4000, 7);
    // The group decision keeps drafting and is ahead of plain steps; the per-slot backoff drafts in a minority of
    // the rounds and gets a smaller part of that gain.
    assert!(group_share > 0.9, "group drafted in {group_share} of the request rounds");
    assert!(group_rate > plain_rate * 1.05, "group {group_rate} against plain {plain_rate}");
    assert!(slot_share < 0.6, "per-slot drafted in {slot_share} of the request rounds");
    assert!(group_rate > slot_rate, "group {group_rate} against per-slot {slot_rate}");
}

#[test]
fn eight_requests_a_drafting_group_rests_instead_of_losing() {
    let (plain_rate, _) = run(8, Mode::Plain, 4000, 11);
    let (group_rate, _) = run(8, Mode::Group, 4000, 11);
    // A token of eight requests costs 3.6 ms, a draft row 2.0 ms and the pass 0.96 ms a request: drafting is near
    // break-even at best, and the decision must not cost more than a few percent finding that out.
    assert!(group_rate > plain_rate * 0.97, "group {group_rate} against plain {plain_rate}");
}

#[test]
fn rows_go_to_the_likeliest_drafts_and_stop_where_they_stop_paying() {
    let _guard = GLOBAL_POLICY_LOCK.lock().unwrap();
    let cost = |r: usize| plain(2) + ROW * (r - 2) as f32;
    // Two requests, drafts at 0.7 each: the first draft of each pays (0.7 tokens for 2.0 ms against 6.7 ms a token).
    let p = [&[0.7f32, 0.7, 0.7][..], &[0.7f32, 0.7, 0.7][..]];
    let (rows, tokens) = choose_group_rows(&p, cost);
    assert!(rows[0] >= 1 && rows[1] >= 1 && rows[0] <= 2 && rows[1] <= 2, "{rows:?}");
    assert!(tokens > 3.3);
    // A confident request gets rows before a doubtful one; hopeless drafts get none.
    let p = [&[0.95f32, 0.9, 0.9][..], &[0.2f32, 0.2][..]];
    let (rows, _) = choose_group_rows(&p, cost);
    assert!(rows[0] >= 2 && rows[1] == 0, "{rows:?}");
    let p = [&[0.05f32][..], &[f32::NAN][..]];
    assert_eq!(choose_group_rows(&p, cost).0, vec![0, 0]);
    // Never more rows than a round carries.
    let many: Vec<&[f32]> = (0..12).map(|_| &[0.99f32, 0.99, 0.99][..]).collect();
    let (rows, _) = choose_group_rows(&many, |r| 40.0 + 0.1 * r as f32);
    assert_eq!(12 + rows.iter().sum::<u32>() as usize, MAX_GROUP_ROWS);
}

#[test]
fn the_cost_model_learns_this_machines_shape() {
    let mut c = GroupCost::default();
    // Before any round: the fitted shape, which prices a draft row at almost a whole request.
    assert!((c.ms_learned(2, 3) - c.ms_learned(2, 2) - 4.4).abs() < 1e-3);
    let mut rng = Rng(3);
    for i in 0..400 {
        let n = [2usize, 4, 8][i % 3];
        let extra = if i % 2 == 0 { 0 } else { 1 + i % 4 };
        let noise = 1.0 + 0.04 * (rng.unit() - 0.5);
        c.sample(n, n + extra, (plain(n) + ROW * extra as f32) * noise);
    }
    for n in [2usize, 4, 8] {
        assert!((c.plain_ms(n) - plain(n)).abs() < 0.05 * plain(n), "plain {n}: {}", c.plain_ms(n));
    }
    // Sizes between measured ones lie on their line, sizes beyond follow the nearest one.
    assert!((c.plain_ms(3) - plain(3)).abs() < 0.06 * plain(3), "plain 3: {}", c.plain_ms(3));
    assert!((c.plain_ms(6) - plain(6)).abs() < 0.06 * plain(6), "plain 6: {}", c.plain_ms(6));
    assert!(c.plain_ms(12) > c.plain_ms(8));
    assert!((c.row_learned_ms() - ROW).abs() < 0.3, "row {}", c.row_learned_ms());
    // A stall does not pose as the machine's speed.
    let before = c.plain_ms(4);
    c.sample(4, 4, 500.0);
    assert!(c.plain_ms(4) < before * 1.03);
}

#[test]
fn a_single_requests_row_cost_stands_in_until_the_group_has_rounds() {
    let mut c = GroupCost::default();
    c.row_hint = 2.0;
    assert!((c.row_learned_ms() - 2.0).abs() < 1e-6);
    for _ in 0..10 {
        c.sample(2, 2, 13.4);
    }
    assert!((c.ms_learned(2, 5) - (13.4 + 3.0 * 2.0)).abs() < 1e-3);
}

#[test]
fn lone_round_tie_keeps_paying_fifth_draft_without_group_calibration_drag() {
    use deepseek_v41_mlx::policy::{GROUP_POS, LONE_ROW_TIE_PM, ROW_TIE_PM};
    use std::sync::atomic::Ordering::Relaxed;
    let _guard = GLOBAL_POLICY_LOCK.lock().unwrap();
    // Simulate a realistic lone DSpark round: draft 2.4 ms, plain 10.7 ms, marginal row 1.76 ms.
    let cost = |rows: usize| 2.4 + 10.7 + 1.76 * (rows - 1) as f32;
    let p = [&[0.95f32, 0.92, 0.88, 0.80, 0.72][..]];
    // Even if GROUP_POS holds pessimistic group-round calibration (~0.75), lone rounds must ignore it.
    for slot in &GROUP_POS {
        slot[1].store(750, Relaxed);
        slot[2].store(1_000_000_000, Relaxed);
    }
    ROW_TIE_PM.store(20, Relaxed);
    LONE_ROW_TIE_PM.store(5, Relaxed);
    let (rows, _) = choose_group_rows(&p, cost);
    assert_eq!(rows, vec![5], "5th draft strictly improves lone tok/s (212.4 vs 208.9) and must be kept");
    // Reset GROUP_POS cleanly for any sibling tests in the same process.
    for slot in &GROUP_POS {
        slot[1].store(0, Relaxed);
        slot[2].store(0, Relaxed);
    }
}

#[test]
fn tree_row_policy_branches_on_uncertain_splits_and_stays_linear_when_confident() {
    use deepseek_v41_mlx::policy::{choose_tree_rows, LONE_ROW_TIE_PM, TREE_MARGIN_PM};
    use std::sync::atomic::Ordering::Relaxed;
    let _guard = GLOBAL_POLICY_LOCK.lock().unwrap();
    LONE_ROW_TIE_PM.store(5, Relaxed);
    TREE_MARGIN_PM.store(15, Relaxed);
    let draft_ms = 2.4f32;
    let plain_ms = 9.4f32;
    let row_ms = 1.75f32;
    let lin_cost = |rows: usize| draft_ms + plain_ms + row_ms * (rows - 1) as f32;
    let tr_cost = |ra: usize, rb: usize| draft_ms + plain_ms + row_ms * (ra + rb - 2) as f32 + 0.35 * row_ms;

    // 1. Confident primary chain: must NOT branch (take_b == 0), keeps all 5 primary drafts.
    let (ta_conf, tb_conf) = choose_tree_rows(&[0.92, 0.90, 0.88, 0.85, 0.82], 0.05, &[0.8, 0.8, 0.8, 0.8], lin_cost, tr_cost);
    assert_eq!(tb_conf, 0, "confident round should stay linear");
    assert_eq!(ta_conf, 5);

    // 2. Genuine 50/50 split with high continuation confidence: MUST branch to rescue the runner-up!
    let (ta_sp, tb_sp) = choose_tree_rows(&[0.46, 0.90, 0.88, 0.86, 0.84], 0.40, &[0.90, 0.88, 0.86, 0.84], lin_cost, tr_cost);
    assert!(ta_sp >= 3 && tb_sp >= 3, "uncertain split should verify both branches, got ({ta_sp}, {tb_sp})");
    assert!((1 + ta_sp) + (1 + tb_sp) <= MAX_GROUP_ROWS);
}
