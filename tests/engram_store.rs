//! The row-store table reader against `TableFile::read_rows` on a small table written here: the same bytes whether a
//! row comes from the drive, past the page cache or through it, or from the store, with a store small enough to turn
//! over many times.

use std::io::Write;

use deepseek_v41_mlx::{
    engram::TableFile,
    engram_store::{ReaderOptions, RowReader, Share},
};

const ROWS: usize = 6000;
const WIDTH: usize = 256;
const GROUPS: usize = 8;

fn write_table(path: &std::path::Path) {
    let header = format!(
        "{{\"t.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{ROWS},{WIDTH}],\"data_offsets\":[0,{}]}},\"t.scales\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{ROWS},{GROUPS}],\"data_offsets\":[{},{}]}}}}",
        ROWS * WIDTH,
        ROWS * WIDTH,
        ROWS * (WIDTH + GROUPS)
    );
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(header.as_bytes()).unwrap();
    let mut x = 0x2545F4914F6CDD1Du64;
    let mut body = vec![0u8; ROWS * (WIDTH + GROUPS)];
    for b in body.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 32) as u8;
    }
    f.write_all(&body).unwrap();
    f.sync_all().unwrap();
}

fn agree(opts: ReaderOptions, seed: u64) {
    let dir = std::env::temp_dir().join(format!("dsv41-engram-store-test-{}-{seed}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.safetensors");
    write_table(&path);
    let table = TableFile::open(&path).unwrap();
    let reader = RowReader::open(&path, "t.weight", "t.scales", opts).unwrap();
    let mut x = seed | 1;
    for round in 0..12 {
        // Rows with repeats inside a call and from call to call, and both ends of the table.
        let mut ids: Vec<i64> = (0..700)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x % if round % 3 == 0 { 400 } else { ROWS as u64 }) as i64
            })
            .collect();
        ids.extend_from_slice(&[0, (ROWS - 1) as i64, 0, 17, 17]);
        let got = reader.read(&ids).unwrap();
        let (codes, width) = table.read_rows("t.weight", &ids).unwrap();
        let (scales, groups) = table.read_rows("t.scales", &ids).unwrap();
        assert_eq!((got.width, got.groups), (width, groups));
        assert!(got.codes == codes, "codes differ in round {round} with {opts:?}");
        assert!(got.scales == scales, "scales differ in round {round} with {opts:?}");
    }
    assert!(reader.read(&[ROWS as i64]).is_err());
    assert!(reader.read(&[-1]).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn past_the_cache_with_a_store_that_turns_over() {
    // 1 MiB holds about 3,500 rows of the 6,000: rows leave the store and come back from the drive.
    agree(ReaderOptions { threads: 8, store_mb: 1, direct: true }, 11);
}

#[test]
fn through_the_cache_and_without_a_store() {
    agree(ReaderOptions { threads: 3, store_mb: 0, direct: false }, 12);
    agree(ReaderOptions { threads: 1, store_mb: 0, direct: true }, 13);
}

#[test]
fn everything_from_the_store_on_a_second_call() {
    let dir = std::env::temp_dir().join(format!("dsv41-engram-store-test-{}-again", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.safetensors");
    write_table(&path);
    let reader = RowReader::open(&path, "t.weight", "t.scales", ReaderOptions { threads: 4, store_mb: 16, direct: true }).unwrap();
    let ids: Vec<i64> = (0..2000).map(|i| (i * 3) as i64).collect();
    let first = reader.read(&ids).unwrap();
    let drive = reader.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(drive, 2000);
    let second = reader.read(&ids).unwrap();
    assert_eq!(reader.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed), drive, "the second call went to the drive");
    assert!(first.codes == second.codes && first.scales == second.scales);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn four_ranks_read_a_call_once_between_them() {
    let dir = std::env::temp_dir().join(format!("dsv41-engram-store-test-{}-share", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.safetensors");
    write_table(&path);
    let opts = ReaderOptions { threads: 4, store_mb: 16, direct: true };
    // One reader a rank, as four machines would hold them, and one more that reads everything itself.
    let ranks: Vec<RowReader> = (0..4).map(|_| RowReader::open(&path, "t.weight", "t.scales", opts).unwrap()).collect();
    let whole = RowReader::open(&path, "t.weight", "t.scales", opts).unwrap();
    let mut x = 0x9E3779B97F4A7C15u64;
    let ids: Vec<i64> = (0..3000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % ROWS as u64) as i64
        })
        .collect();
    let want = whole.read(&ids).unwrap();
    let parts: Vec<_> = ranks.iter().enumerate().map(|(r, rd)| rd.read_part(&ids, Share { rank: r as u8, size: 4 }).unwrap()).collect();
    // The exchange: the parts added element by element.
    let mut sum = vec![0u8; want.codes.len()];
    for p in &parts {
        assert!(p.scales == want.scales, "every rank holds every row's scales");
        for (s, &b) in sum.iter_mut().zip(&p.codes) {
            *s = s.wrapping_add(b);
        }
    }
    assert!(sum == want.codes, "the ranks' parts do not add up to the rows");
    // Each rank read its own rows and nothing else, and the shares are about even.
    let distinct = {
        let mut u = ids.clone();
        u.sort_unstable();
        u.dedup();
        u.len() as u64
    };
    let mut read_in_all = 0;
    for (r, rd) in ranks.iter().enumerate() {
        let share = Share { rank: r as u8, size: 4 };
        let from_drive = rd.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed);
        assert!(from_drive * 6 > distinct && from_drive * 3 < distinct, "rank {r} read {from_drive} of {distinct} rows");
        read_in_all += from_drive;
        for (i, &id) in ids.iter().enumerate() {
            if !share.owns(id as u64) {
                assert!(parts[r].codes[i * WIDTH..(i + 1) * WIDTH].iter().all(|&b| b == 0), "rank {r} filled a row that is not its own");
            }
        }
    }
    assert_eq!(read_in_all, distinct, "every distinct row is read by exactly one rank");
    // What the others read is kept: a plain read of the same rows then needs no drive on any rank.
    for (r, rd) in ranks.iter().enumerate() {
        rd.adopt(&ids, &sum, Share { rank: r as u8, size: 4 }).unwrap();
        let before = rd.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed);
        let again = rd.read(&ids).unwrap();
        assert!(again.codes == want.codes && again.scales == want.scales);
        assert_eq!(rd.stats.from_drive.load(std::sync::atomic::Ordering::Relaxed), before, "rank {r} went to the drive for rows it had been handed");
    }
    assert!(ranks[0].read_part(&ids, Share { rank: 4, size: 4 }).is_err());
    assert!(ranks[0].adopt(&ids, &sum[1..], Share { rank: 0, size: 4 }).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn ram_sharded_reads_match_whole_without_drive_io() {
    let dir = std::env::temp_dir().join(format!("dsv41_engram_ram_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table.safetensors");
    write_table(&path);
    let opts = ReaderOptions { threads: 4, store_mb: 0, direct: false };
    let whole = RowReader::open(&path, "t.weight", "t.scales", opts).unwrap();
    let ranks: Vec<RowReader> = (0..4)
        .map(|r| {
            let rd = RowReader::open(&path, "t.weight", "t.scales", opts).unwrap();
            rd.load_ram_shard(Share { rank: r as u8, size: 4 }).unwrap();
            rd
        })
        .collect();
    let mut x = 0x1357_9BDF_2468_ACE0u64;
    let ids: Vec<i64> = (0..5000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % ROWS as u64) as i64
        })
        .collect();
    let want = whole.read(&ids).unwrap();
    deepseek_v41_mlx::engram_store::set_ram(true);
    let parts: Vec<_> = ranks.iter().enumerate().map(|(r, rd)| rd.read_part(&ids, Share { rank: r as u8, size: 4 }).unwrap()).collect();
    deepseek_v41_mlx::engram_store::set_ram(false);
    let mut sum = vec![0u8; want.codes.len()];
    for (r, p) in parts.iter().enumerate() {
        assert_eq!(p.scales, want.scales);
        assert_eq!(ranks[r].stats.from_drive.load(std::sync::atomic::Ordering::Relaxed), 0, "rank {r} touched the drive in RAM mode");
        for (s, &b) in sum.iter_mut().zip(&p.codes) {
            *s = s.wrapping_add(b);
        }
    }
    assert_eq!(sum, want.codes, "RAM-sharded parts must sum byte-exact to the table");
    std::fs::remove_dir_all(&dir).ok();
}
