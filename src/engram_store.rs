//! A prompt's Engram rows read the way the serving endpoint measured best on four M5 Ultra (mlx-serve builds u65 to
//! u71, 2026-11-25/26), in place of `TableFile::read_rows`' one `pread` a row through the page cache.
//!
//! What was measured there, and what this reader does about each point:
//!
//! * A table is about 100 GB and a prompt chunk of 8,192 tokens asks for about 165,000 distinct rows of it. Read
//!   through the page cache, each row pulls a 16 KiB page in; once the cache is full every chunk makes the kernel evict
//!   gigabytes while the chunk's GPU work runs, and prompt reading slowed by 12 to 40%. **Codes are read past the
//!   cache** (`F_NOCACHE`, whole 4 KiB blocks into an aligned buffer).
//! * The page cache had been doing a second job: it was the store that hands a prompt's rows to decoding and back
//!   (replies reuse the prompt's n-grams and return as prompt text). A reader that bypasses it must keep rows itself,
//!   and a row of its own costs 0.3 KiB where a page costs 16 KiB. **A row store** (bounded, least recently used out
//!   first) is asked before the drive; on an agent benchmark it served 95% of 150 million rows.
//! * A row's scales sit in a second region of the file, eight bytes a row. Read through the page cache they are
//!   dropped under memory pressure and every row then costs two drive reads. **The scales region is held in memory**
//!   (about 3 GiB a table), compared with the file on a sample of rows when it is loaded.
//! * The drive answers about 270,000 to 490,000 random 4 KiB reads a second depending on the Mac, and needs about 32
//!   threads in flight for that; 4 threads get 140,000 to 200,000. Reader threads demoted to the utility or background
//!   class are throttled by macOS on rows the drive really has to deliver (87,000 to 150,000 a second), so **the
//!   reader threads keep the default class**, and there are 32 of them by default.
//! * Distinct rows are read once: the ids of a call are sorted and made distinct first, and every position is filled
//!   from that one copy.
//!
//! The bytes returned are the table's, whichever way they come: `tests/engram_store.rs` and `dsv41-engram-reader
//! --check` compare this reader with `TableFile::read_rows`.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use mlx_rs::error::Exception;

use crate::engram::TableFile;

fn err(what: impl Into<String>) -> Exception {
    Exception::custom(what.into())
}

extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}
/// Darwin: reads and writes on the descriptor go past the unified buffer cache.
const F_NOCACHE: i32 = 48;
/// Darwin: read-ahead on the descriptor (0 turns it off; the rows are random).
const F_RDAHEAD: i32 = 45;
/// The file system block a direct read is made of (APFS).
const BLOCK: u64 = 4096;

#[derive(Clone, Copy, Debug)]
pub struct ReaderOptions {
    /// Threads one call's drive reads run on (the drive wants about 32 in flight).
    pub threads: usize,
    /// The row store's size; 0 keeps no rows.
    pub store_mb: usize,
    /// Codes past the page cache (`F_NOCACHE`). Off: plain reads through it.
    pub direct: bool,
}

impl Default for ReaderOptions {
    fn default() -> Self {
        // 16 GiB of rows a table (2026-11-28; it was 1 GiB): the serving endpoint keeps 32 GiB
        // (`MLX_SERVE_DSV41_ENGRAM_LRU_MB=32768`), which served 95% of an agent benchmark's rows
        Self { threads: 32, store_mb: 16_384, direct: true }
    }
}

/// One rank's place in a group whose ranks read a call's rows ONCE between them (the serving endpoint's
/// `MLX_SERVE_DSV41_ENGRAM_SHARE`, measured there on four Macs: a 41k-token prompt of new text read at 8,885 tok/s
/// against 6,312 with every rank reading every row from its own drive). A hash of the row id gives each row to one
/// rank; a rank reads its rows (`RowReader::read_part`), the ranks sum their parts element by element (each row is
/// non-zero in one part only), and each rank keeps what the others read (`RowReader::adopt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub rank: u8,
    pub size: u8,
}

impl Share {
    /// Does this rank read row `id` for the group? The serving endpoint's rule (`Table.owns` in its `engram.zig`),
    /// so a rank of either engine reads the same rows.
    pub fn owns(&self, id: u64) -> bool {
        ((id as u32).wrapping_mul(0x9E37_79B1) >> 20) % self.size as u32 == self.rank as u32
    }
}

/// Rows kept across calls: `cap` slots of `width` bytes found by row id, the least recently used one given up first.
struct Store {
    width: usize,
    cap: usize,
    map: HashMap<u64, u32>,
    keys: Vec<u64>,
    data: Vec<u8>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
}

const NIL: u32 = u32::MAX;

impl Store {
    fn new(bytes: usize, width: usize) -> Self {
        // A slot's codes and its share of the index (key, two links, the map's entry).
        let cap = (bytes / (width + 40)).min(NIL as usize - 1);
        Self { width, cap, map: HashMap::with_capacity(cap), keys: Vec::with_capacity(cap), data: Vec::new(), prev: Vec::new(), next: Vec::new(), head: NIL, tail: NIL }
    }

    fn unlink(&mut self, s: u32) {
        let (p, n) = (self.prev[s as usize], self.next[s as usize]);
        if p != NIL { self.next[p as usize] = n } else { self.head = n }
        if n != NIL { self.prev[n as usize] = p } else { self.tail = p }
    }

    fn push_front(&mut self, s: u32) {
        self.prev[s as usize] = NIL;
        self.next[s as usize] = self.head;
        if self.head != NIL {
            self.prev[self.head as usize] = s;
        }
        self.head = s;
        if self.tail == NIL {
            self.tail = s;
        }
    }

    /// Row `key` into `out` if it is held (it becomes the most recent).
    fn get(&mut self, key: u64, out: &mut [u8]) -> bool {
        let Some(&s) = self.map.get(&key) else { return false };
        out.copy_from_slice(&self.data[s as usize * self.width..][..self.width]);
        if self.head != s {
            self.unlink(s);
            self.push_front(s);
        }
        true
    }

    fn put(&mut self, key: u64, row: &[u8]) {
        if self.cap == 0 || self.map.contains_key(&key) {
            return;
        }
        let s = if self.keys.len() < self.cap {
            self.keys.push(key);
            self.data.extend_from_slice(row);
            self.prev.push(NIL);
            self.next.push(NIL);
            (self.keys.len() - 1) as u32
        } else {
            let s = self.tail;
            self.unlink(s);
            self.map.remove(&self.keys[s as usize]);
            self.keys[s as usize] = key;
            self.data[s as usize * self.width..][..self.width].copy_from_slice(row);
            s
        };
        self.map.insert(key, s);
        self.push_front(s);
    }

    fn clear(&mut self) {
        self.map.clear();
        self.map.shrink_to_fit();
        self.keys.clear();
        self.keys.shrink_to_fit();
        self.data.clear();
        self.data.shrink_to_fit();
        self.prev.clear();
        self.prev.shrink_to_fit();
        self.next.clear();
        self.next.shrink_to_fit();
        self.head = NIL;
        self.tail = NIL;
    }
}

/// What a reader has done since it was opened.
#[derive(Debug, Default)]
pub struct Stats {
    /// Distinct rows asked for, call by call.
    pub distinct: AtomicU64,
    /// Of those, the rows the drive was asked for.
    pub from_drive: AtomicU64,
    /// Time spent in the drive reads, in microseconds.
    pub drive_us: AtomicU64,
}

/// The rows of one call, in the order they were asked for.
pub struct Rows {
    pub codes: Vec<u8>,
    pub width: usize,
    pub scales: Vec<u8>,
    pub groups: usize,
}

#[repr(C, align(16384))]
struct Aligned([u8; 16384]);

struct RamShard {
    share: Share,
    lo: u64,
    hi: u64,
    data: Vec<u8>,
}

/// One table of one layer, read by row.
pub struct RowReader {
    path: PathBuf,
    codes: File,
    codes_at: u64,
    width: usize,
    rows: u64,
    scales: Vec<u8>,
    groups: usize,
    store: Mutex<Store>,
    ram: RwLock<Option<RamShard>>,
    opts: ReaderOptions,
    pub stats: Stats,
}

impl RowReader {
    /// Opens the table `path` (a safetensors file holding the codes `weight_key` `[rows, width]` and the scales
    /// `scale_key` `[rows, groups]`, one byte each) and reads its scales into memory.
    pub fn open(path: impl AsRef<Path>, weight_key: &str, scale_key: &str, opts: ReaderOptions) -> Result<Self, Exception> {
        let table = TableFile::open(path.as_ref())?;
        let (wshape, codes_at) = table.bytes_entry(weight_key)?;
        let (sshape, scales_at) = table.bytes_entry(scale_key)?;
        if wshape[0] != sshape[0] {
            return Err(err(format!("{weight_key} has {} rows and {scale_key} {}", wshape[0], sshape[0])));
        }
        let (rows, width, groups) = (wshape[0] as u64, wshape[1], sshape[1]);
        if width == 0 || width > 8192 || groups == 0 {
            return Err(err(format!("a row of {width} codes and {groups} scales is not an Engram row")));
        }
        let plain = File::open(path.as_ref()).map_err(|e| err(format!("cannot open {}: {e}", path.as_ref().display())))?;
        // The scales, whole. The file is read in pieces: one read of several GiB is refused.
        let total = rows as usize * groups;
        let mut scales = vec![0u8; total];
        let mut at = 0usize;
        while at < total {
            let n = (total - at).min(64 << 20);
            plain.read_exact_at(&mut scales[at..at + n], scales_at + at as u64).map_err(|e| err(format!("reading {scale_key}: {e}")))?;
            at += n;
        }
        // The copy against the file on rows spread over the table.
        let mut x = 0x9E3779B97F4A7C15u64;
        let mut one = vec![0u8; groups];
        for _ in 0..20_000.min(rows) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let row = x % rows;
            plain.read_exact_at(&mut one, scales_at + row * groups as u64).map_err(|e| err(format!("reading {scale_key}: {e}")))?;
            if one[..] != scales[row as usize * groups..][..groups] {
                return Err(err(format!("the scales in memory differ from {scale_key} at row {row}")));
            }
        }
        let codes = File::open(path.as_ref()).map_err(|e| err(format!("cannot open {}: {e}", path.as_ref().display())))?;
        // SAFETY: fcntl on a descriptor this function owns, with integer arguments.
        unsafe {
            fcntl(codes.as_raw_fd(), F_RDAHEAD, 0);
            if opts.direct && fcntl(codes.as_raw_fd(), F_NOCACHE, 1) == -1 {
                return Err(err("F_NOCACHE was refused for the table"));
            }
        }
        Ok(Self {
            path: path.as_ref().to_path_buf(),
            codes,
            codes_at,
            width,
            rows,
            scales,
            groups,
            store: Mutex::new(Store::new(opts.store_mb << 20, width)),
            ram: RwLock::new(None),
            opts,
            stats: Stats::default(),
        })
    }

    /// Loads this rank's contiguous quarter `[lo, hi)` of the table codes into RAM once (sequentially, past the page
    /// cache), spot-checking random rows against the file. With 4 ranks each Mac holds ~1/4 of each table (~22.8 GiB
    /// a table) and `read_part` serves both prefill and decode from RAM with zero SSD reads, locks, or hash lookups.
    pub fn load_ram_shard(&self, share: Share) -> Result<(usize, f64), Exception> {
        if share.size == 0 || share.rank >= share.size {
            return Err(err(format!("rank {} of {} is not a place in a group", share.rank, share.size)));
        }
        if let Ok(guard) = self.ram.read() {
            if let Some(r) = guard.as_ref().filter(|r| r.share == share) {
                return Ok((r.data.len(), 0.0));
            }
        }
        let t0 = Instant::now();
        let lo = self.rows * share.rank as u64 / share.size as u64;
        let hi = self.rows * (share.rank as u64 + 1) / share.size as u64;
        let count = (hi - lo) as usize;
        let total = count * self.width;
        let mut data = vec![0u8; total];
        let base_off = self.codes_at + lo * self.width as u64;
        let threads = if total >= (64 << 20) { 4 } else { 1 };
        let chunk_bytes = total.div_ceil(threads);
        let f = File::open(&self.path).map_err(|e| err(format!("cannot open {}: {e}", self.path.display())))?;
        unsafe {
            if self.opts.direct {
                fcntl(f.as_raw_fd(), F_NOCACHE, 1);
            }
            fcntl(f.as_raw_fd(), F_RDAHEAD, 1);
        }
        std::thread::scope(|sc| -> Result<(), Exception> {
            let mut handles = Vec::with_capacity(threads);
            for (t, slice) in data.chunks_mut(chunk_bytes.max(1)).enumerate() {
                let off0 = base_off + (t * chunk_bytes) as u64;
                let f = &f;
                handles.push(sc.spawn(move || -> Result<(), Exception> {
                    let mut at = 0usize;
                    while at < slice.len() {
                        let n = (slice.len() - at).min(64 << 20);
                        f.read_exact_at(&mut slice[at..at + n], off0 + at as u64)
                            .map_err(|e| err(format!("preloading Engram shard at {}: {e}", off0 + at as u64)))?;
                        at += n;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| err("an Engram RAM preload thread panicked"))??;
            }
            Ok(())
        })?;
        // Spot-check random rows in [lo, hi) against the file.
        if count > 0 {
            let mut x = 0x517C_C1B7_2722_0A95u64 ^ ((share.rank as u64) << 32);
            let mut one = vec![0u8; self.width];
            let mut buf = Box::new(Aligned([0u8; 16384]));
            for _ in 0..4096.min(count) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let rel = (x as usize) % count;
                let row = lo + rel as u64;
                self.read_codes(row, &mut one, &mut buf)?;
                if one[..] != data[rel * self.width..(rel + 1) * self.width] {
                    return Err(err(format!("Engram RAM shard differs from file at row {row}")));
                }
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        let mut guard = self.ram.write().map_err(|_| err("the RAM shard lock is poisoned"))?;
        *guard = Some(RamShard { share, lo, hi, data });
        if let Ok(mut store) = self.store.lock() {
            store.clear();
        }
        Ok((total, elapsed))
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// One row's codes from the drive into `out`: the blocks that hold them (one, or two where the row straddles a
    /// block boundary) in one read into `buf` when the reads go past the cache.
    /// The codes of the `miss` rows of `uniq` read from the drive into `ucodes` (row k at k * width), `per` rows an
    /// item of a `dispatch_apply` on GCD's user-initiated pool.
    fn read_missing_gcd(&self, uniq: &[u64], miss: &[u32], per: usize, ucodes: &mut [u8]) -> Result<(), Exception> {
        struct Job<'a> {
            reader: &'a RowReader,
            uniq: &'a [u64],
            miss: &'a [u32],
            per: usize,
            out: *mut u8,
            failed: Mutex<Option<Exception>>,
        }
        extern "C" fn work(ctx: *mut std::ffi::c_void, i: usize) {
            // SAFETY: `ctx` is the `Job` below, alive for the whole `dispatch_apply_f`; item i writes only the rows
            // `miss[i * per..]` name, each at its own place in `out`
            let job = unsafe { &*(ctx as *const Job) };
            let w = job.reader.width;
            let mut buf = Box::new(Aligned([0u8; 16384]));
            let lo = i * job.per;
            let hi = (lo + job.per).min(job.miss.len());
            for &k in &job.miss[lo..hi] {
                let dst = unsafe { std::slice::from_raw_parts_mut(job.out.add(k as usize * w), w) };
                if let Err(e) = job.reader.read_codes(job.uniq[k as usize], dst, &mut buf) {
                    if let Ok(mut f) = job.failed.lock() {
                        f.get_or_insert(e);
                    }
                    return;
                }
            }
        }
        extern "C" {
            fn dispatch_get_global_queue(identifier: isize, flags: usize) -> *mut std::ffi::c_void;
            fn dispatch_apply_f(iterations: usize, queue: *mut std::ffi::c_void, context: *mut std::ffi::c_void, work: extern "C" fn(*mut std::ffi::c_void, usize));
        }
        const QOS_CLASS_USER_INITIATED: isize = 0x19;
        let job = Job { reader: self, uniq, miss, per, out: ucodes.as_mut_ptr(), failed: Mutex::new(None) };
        let items = miss.len().div_ceil(per.max(1));
        unsafe {
            let q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply_f(items, q, &job as *const Job as *mut std::ffi::c_void, work);
        }
        match job.failed.into_inner() {
            Ok(Some(e)) => Err(e),
            Ok(None) => Ok(()),
            Err(_) => Err(err("a row read's error lock was poisoned")),
        }
    }

    fn read_codes(&self, row: u64, out: &mut [u8], buf: &mut Aligned) -> Result<(), Exception> {
        let off = self.codes_at + row * self.width as u64;
        if !self.opts.direct {
            return self.codes.read_exact_at(out, off).map_err(|e| err(format!("reading row {row}: {e}")));
        }
        let lo = off / BLOCK * BLOCK;
        let hi = (off + self.width as u64).div_ceil(BLOCK) * BLOCK;
        let n = (hi - lo) as usize;
        if n > buf.0.len() {
            return self.codes.read_exact_at(out, off).map_err(|e| err(format!("reading row {row}: {e}")));
        }
        let skip = (off - lo) as usize;
        // The file's last block may be short: what matters is that the row's own bytes arrived.
        let mut got = 0usize;
        while got < skip + self.width {
            match self.codes.read_at(&mut buf.0[got..n], lo + got as u64) {
                Ok(0) => return Err(err(format!("row {row} lies past the end of the table"))),
                Ok(k) => got += k,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(err(format!("reading row {row}: {e}"))),
            }
        }
        out.copy_from_slice(&buf.0[skip..skip + self.width]);
        Ok(())
    }

    /// The codes and scales of `rows`, in that order. A row asked for several times is read once.
    pub fn read(&self, rows: &[i64]) -> Result<Rows, Exception> {
        self.read_as(rows, None)
    }

    /// One rank's part of a shared read of `rows`: the codes of the rows `share` gives this rank (from its store or
    /// its drive) and zeros for every other row; every row's scales (they are in memory on every rank). The ranks'
    /// parts added element by element are the rows' codes.
    pub fn read_part(&self, rows: &[i64], share: Share) -> Result<Rows, Exception> {
        if share.size == 0 || share.rank >= share.size {
            return Err(err(format!("rank {} of {} is not a place in a group", share.rank, share.size)));
        }
        if ram_on() {
            let guard = self.ram.read().map_err(|_| err("the RAM shard lock is poisoned"))?;
            if let Some(ram) = guard.as_ref().filter(|r| r.share == share) {
                return self.read_from_ram(rows, ram);
            }
        }
        self.read_as(rows, Some(share))
    }

    fn read_from_ram(&self, rows: &[i64], ram: &RamShard) -> Result<Rows, Exception> {
        let (w, g) = (self.width, self.groups);
        for &r in rows {
            if r < 0 || r as u64 >= self.rows {
                return Err(err(format!("row {r} is outside the table")));
            }
        }
        let mut codes = vec![0u8; rows.len() * w];
        let mut scales = vec![0u8; rows.len() * g];
        let (lo, hi, data, all_scales) = (ram.lo, ram.hi, ram.data.as_slice(), self.scales.as_slice());
        if rows.len() >= 4096 {
            let threads = 8usize;
            let per = rows.len().div_ceil(threads);
            std::thread::scope(|sc| {
                for (r_chunk, (c_chunk, s_chunk)) in rows.chunks(per).zip(codes.chunks_mut(per * w).zip(scales.chunks_mut(per * g))) {
                    sc.spawn(move || {
                        for (i, &r) in r_chunk.iter().enumerate() {
                            let id = r as u64;
                            if id >= lo && id < hi {
                                let off = (id - lo) as usize * w;
                                c_chunk[i * w..(i + 1) * w].copy_from_slice(&data[off..off + w]);
                            }
                            s_chunk[i * g..(i + 1) * g].copy_from_slice(&all_scales[id as usize * g..][..g]);
                        }
                    });
                }
            });
        } else {
            for (i, &r) in rows.iter().enumerate() {
                let id = r as u64;
                if id >= lo && id < hi {
                    let off = (id - lo) as usize * w;
                    codes[i * w..(i + 1) * w].copy_from_slice(&data[off..off + w]);
                }
                scales[i * g..(i + 1) * g].copy_from_slice(&all_scales[id as usize * g..][..g]);
            }
        }
        self.stats.distinct.fetch_add(rows.len() as u64, Ordering::Relaxed);
        Ok(Rows { codes, width: w, scales, groups: g })
    }

    /// Keeps the rows the other ranks read in this rank's store: `codes` holds the rows of `rows` in order, as the
    /// ranks' exchange returned them. A later `read` or `read_part` finds them without the drive.
    pub fn adopt(&self, rows: &[i64], codes: &[u8], share: Share) -> Result<(), Exception> {
        let w = self.width;
        if codes.len() != rows.len() * w {
            return Err(err(format!("{} bytes of codes for {} rows of {w}", codes.len(), rows.len())));
        }
        let foreign: Vec<usize> = (0..rows.len()).filter(|&i| rows[i] >= 0 && (rows[i] as u64) < self.rows && !share.owns(rows[i] as u64)).collect();
        for part in foreign.chunks(512) {
            let mut store = self.store.lock().map_err(|_| err("the row store's lock is poisoned"))?;
            for &i in part {
                store.put(rows[i] as u64, &codes[i * w..(i + 1) * w]);
            }
        }
        Ok(())
    }

    fn read_as(&self, rows: &[i64], share: Option<Share>) -> Result<Rows, Exception> {
        let (w, g) = (self.width, self.groups);
        for &r in rows {
            if r < 0 || r as u64 >= self.rows {
                return Err(err(format!("row {r} is outside the table")));
            }
        }
        let mut uniq: Vec<u64> = rows.iter().map(|&r| r as u64).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut ucodes = vec![0u8; uniq.len() * w];
        // The store first, a few hundred rows a lock.
        let mut miss: Vec<u32> = Vec::new();
        for (c, ids) in uniq.chunks(512).enumerate() {
            let mut store = self.store.lock().map_err(|_| err("the row store's lock is poisoned"))?;
            for (i, &id) in ids.iter().enumerate() {
                let k = c * 512 + i;
                // A shared read: another rank's row stays zero here, whether this rank's store holds it or not.
                if share.is_some_and(|s| !s.owns(id)) {
                    continue;
                }
                if !store.get(id, &mut ucodes[k * w..(k + 1) * w]) {
                    miss.push(k as u32);
                }
            }
        }
        self.stats.distinct.fetch_add(uniq.len() as u64, Ordering::Relaxed);
        self.stats.from_drive.fetch_add(miss.len() as u64, Ordering::Relaxed);
        if !miss.is_empty() {
            let t0 = Instant::now();
            // A decode call's few rows each get a thread of their own (one drive latency for the call, where 16 rows
            // a thread made a decode step wait for 12 reads in a row); a prompt chunk's many keep 16 or more a thread.
            // Up to 1,024 missing rows (a decode step's, a verify block's: a group of four with three rows each missed
            // ~150) each are one item on GCD's pool, as mlx-serve reads decode-time rows: no threads made a read, and
            // a block's rows go to the drive together (16 rows a thread made a verify wait ~1.5 ms a step, window
            // 88). A prompt chunk's many keep 16 rows an item. `DSV41_ENGRAM_GCD=0`: the threads made a read.
            if gcd_reads() {
                let per = if miss.len() <= 1024 { 1 } else { 16 };
                self.read_missing_gcd(&uniq, &miss, per, &mut ucodes)?;
            } else {
            let min_per = if miss.len() <= 64 { 1 } else { 16 };
            let threads = self.opts.threads.clamp(1, 128).min(miss.len().div_ceil(min_per));
            let per = miss.len().div_ceil(threads);
            let parts: Vec<Result<Vec<u8>, Exception>> = std::thread::scope(|s| {
                let handles: Vec<_> = miss
                    .chunks(per)
                    .map(|part| {
                        let uniq = &uniq;
                        s.spawn(move || -> Result<Vec<u8>, Exception> {
                            let mut buf = Box::new(Aligned([0u8; 16384]));
                            let mut out = vec![0u8; part.len() * w];
                            for (i, &k) in part.iter().enumerate() {
                                self.read_codes(uniq[k as usize], &mut out[i * w..(i + 1) * w], &mut buf)?;
                            }
                            Ok(out)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(err("a reader thread panicked")))).collect()
            });
            for (part, read) in miss.chunks(per).zip(parts) {
                let read = read?;
                for (i, &k) in part.iter().enumerate() {
                    ucodes[k as usize * w..][..w].copy_from_slice(&read[i * w..(i + 1) * w]);
                }
            }
            }
            self.stats.drive_us.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            for ks in miss.chunks(512) {
                let mut store = self.store.lock().map_err(|_| err("the row store's lock is poisoned"))?;
                for &k in ks {
                    store.put(uniq[k as usize], &ucodes[k as usize * w..][..w]);
                }
            }
        }
        let mut codes = vec![0u8; rows.len() * w];
        let mut scales = vec![0u8; rows.len() * g];
        for (i, &r) in rows.iter().enumerate() {
            let k = uniq.binary_search(&(r as u64)).map_err(|_| err("a row went missing from its own list"))?;
            codes[i * w..(i + 1) * w].copy_from_slice(&ucodes[k * w..(k + 1) * w]);
            scales[i * g..(i + 1) * g].copy_from_slice(&self.scales[r as usize * g..][..g]);
        }
        Ok(Rows { codes, width: w, scales, groups: g })
    }
}

/// Whether drive misses go to GCD's pool (`DSV41_ENGRAM_GCD`, default on; `set_gcd` changes it at run time).
static GCD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn gcd_reads() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match GCD.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            let on = std::env::var("DSV41_ENGRAM_GCD").map(|v| v != "0").unwrap_or(true);
            GCD.store(on as u8, Relaxed);
            on
        }
    }
}

/// Drive misses on GCD's pool (true) or on threads made for the read (false), from now on.
pub fn set_gcd(on: bool) {
    GCD.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}

/// Whether `read_part` serves from preloaded contiguous RAM shards (`DSV41_ENGRAM_RAM=1` or the `engram_ram` switch).
static RAM_ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub fn ram_on() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match RAM_ON.load(Relaxed) {
        0 => false,
        1 => true,
        _ => {
            // Default on for >=4-rank clusters (RankModel::load only preloads when size >= 4; DSV41_ENGRAM_RAM=0 disables).
            let on = std::env::var("DSV41_ENGRAM_RAM").map(|v| v != "0").unwrap_or(true);
            RAM_ON.store(on as u8, Relaxed);
            on
        }
    }
}

pub fn set_ram(on: bool) {
    RAM_ON.store(on as u8, std::sync::atomic::Ordering::Relaxed);
}
