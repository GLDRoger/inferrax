//! Persistent SSD prefix-cache store (`IRXKV001`): format, integrity, crash
//! safety, permissions, LRU disk cap and concurrency. Host payloads only (no GPU).

use inferrax::kv_store::{self, Fingerprint, KvStore, KvStoreConfig};
use inferrax::vision::ImageSpanKey;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "inferrax-kvstore-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fp(tag: &str) -> Fingerprint {
    Fingerprint::from_material(tag.as_bytes())
}

fn open(dir: &Path, cap: u64, f: Fingerprint) -> KvStore {
    KvStore::open(KvStoreConfig::new(dir.to_path_buf(), cap), f).unwrap()
}

fn payload(seed: u8, lens: &[usize]) -> Vec<Vec<u8>> {
    lens.iter()
        .enumerate()
        .map(|(i, &n)| (0..n).map(|j| (j as u8).wrapping_mul(31).wrapping_add(seed).wrapping_add(i as u8)).collect())
        .collect()
}

fn save(store: &KvStore, tokens: &[u32], keys: &[ImageSpanKey], p: Vec<Vec<u8>>, ephemeral: bool) {
    assert!(store.submit(tokens.to_vec(), keys.to_vec(), 9, b"meta".to_vec(), Box::new(p), ephemeral));
    store.flush();
}

fn load(store: &KvStore, prompt: &[u32], keys: &[ImageSpanKey]) -> Option<(usize, Vec<Vec<u8>>, Vec<u8>)> {
    let hit = store.lookup(prompt, keys)?;
    let (h, bufs) = store
        .load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>()))
        .ok()?;
    Some((h.tokens.len(), bufs, h.meta))
}

fn kv_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in fs::read_dir(dir).into_iter().flatten().flatten() {
        if sub.path().is_dir() {
            for f in fs::read_dir(sub.path()).into_iter().flatten().flatten() {
                if f.path().extension().and_then(|e| e.to_str()) == Some(kv_store::EXTENSION) {
                    out.push(f.path());
                }
            }
        }
    }
    out.sort();
    out
}

#[test]
fn kv_store_round_trip_survives_restart_with_header_only_index() {
    let d = TempDir::new("roundtrip");
    let toks: Vec<u32> = (0..1000).collect();
    let p = payload(7, &[4096, 1, 77_777]);
    {
        let s = open(&d.0, 1 << 30, fp("a"));
        save(&s, &toks[..600], &[], p.clone(), false);
        assert_eq!(s.stats().entries, 1);
        assert!(s.stats().bytes_written > 81_000);
    }
    // Fresh process-equivalent: new store instance on the same directory.
    let s = open(&d.0, 1 << 30, fp("a"));
    assert_eq!(s.stats().entries, 1);
    assert_eq!(s.stats().bytes_read, 0, "startup must not read payloads");
    let (n, bufs, meta) = load(&s, &toks, &[]).expect("hit after restart");
    assert_eq!(n, 600);
    assert_eq!(bufs, p);
    assert_eq!(meta, b"meta");
    // Never a full-length hit: at least one token must remain to prefill.
    assert!(s.lookup(&toks[..600], &[]).is_none());
    // Divergent prompt misses.
    let mut other = toks.clone();
    other[10] = 99_999;
    assert!(s.lookup(&other, &[]).is_none());
    let h = kv_store::read_header(&kv_files(&d.0)[0]).unwrap();
    assert_eq!(h.tokens.len(), 600);
    assert_eq!(h.buffer_lens, vec![4096, 1, 77_777]);
}

#[test]
fn kv_store_longest_prefix_branching_and_image_isolation() {
    let d = TempDir::new("prefix");
    let s = open(&d.0, 1 << 30, fp("a"));
    let sys: Vec<u32> = (0..100).collect();
    let mut turn1 = sys.clone();
    turn1.extend(200..260);
    let mut turn2 = turn1.clone();
    turn2.extend(300..340);
    save(&s, &sys, &[], payload(1, &[64]), false);
    save(&s, &turn1, &[], payload(2, &[64]), false);
    save(&s, &turn2, &[], payload(3, &[64]), false);
    let mut turn3 = turn2.clone();
    turn3.extend(400..410);
    assert_eq!(load(&s, &turn3, &[]).unwrap().0, turn2.len());
    let mut branch = sys.clone();
    branch.extend(900..950);
    let (n, bufs, _) = load(&s, &branch, &[]).unwrap();
    assert_eq!(n, sys.len());
    assert_eq!(bufs, payload(1, &[64]));

    // VLM: the image hash must match exactly; a different image never hits.
    let img = ImageSpanKey { start: 10, n_tokens: 20, hash: 0xabc };
    let mut vlm: Vec<u32> = (5000..5100).collect();
    save(&s, &vlm[..80], &[img], payload(4, &[32]), false);
    vlm.push(1);
    assert_eq!(load(&s, &vlm, &[img]).unwrap().0, 80);
    let swapped = ImageSpanKey { hash: 0xdef, ..img };
    assert!(s.lookup(&vlm, &[swapped]).is_none());
    assert!(s.lookup(&vlm, &[]).is_none(), "text-only prompt must not reuse image state");
}

#[test]
fn kv_store_fingerprint_mismatch_never_hits() {
    let d = TempDir::new("fp");
    let toks: Vec<u32> = (0..64).collect();
    {
        let s = open(&d.0, 1 << 30, fp("fp16"));
        save(&s, &toks[..32], &[], payload(1, &[16]), false);
    }
    let other = open(&d.0, 1 << 30, fp("int8"));
    assert_eq!(other.stats().entries, 0);
    assert!(other.lookup(&toks, &[]).is_none());
    // The other model's snapshot is untouched (shared root, separate subdirectory).
    assert_eq!(kv_files(&d.0).len(), 1);
    let same = open(&d.0, 1 << 30, fp("fp16"));
    assert!(same.lookup(&toks, &[]).is_some());
}

#[test]
fn kv_store_corrupt_and_truncated_files_fall_back_cleanly() {
    let d = TempDir::new("corrupt");
    let toks: Vec<u32> = (0..256).collect();
    let s = open(&d.0, 1 << 30, fp("a"));
    save(&s, &toks[..100], &[], payload(1, &[10_000]), false);
    save(&s, &toks[..150], &[], payload(2, &[10_000]), false);
    save(&s, &toks[..200], &[], payload(3, &[10_000]), false);
    let files = kv_files(&d.0);
    assert_eq!(files.len(), 3);
    // Flip one payload byte of the 200-token file.
    let f200 = files.iter().find(|p| kv_store::read_header(p).unwrap().tokens.len() == 200).unwrap().clone();
    let mut bytes = fs::read(&f200).unwrap();
    let n = bytes.len();
    bytes[n - 5] ^= 0x40;
    fs::write(&f200, &bytes).unwrap();
    let hit = s.lookup(&toks, &[]).unwrap();
    assert_eq!(hit.len(), 200);
    assert!(s.load(&hit, |h| Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>())).is_err());
    assert!(!f200.exists(), "corrupt file must be unlinked");
    assert_eq!(s.stats().corrupt, 1);
    // Next lookup transparently falls back to the next-longest valid prefix.
    let (n150, bufs, _) = load(&s, &toks, &[]).unwrap();
    assert_eq!(n150, 150);
    assert_eq!(bufs, payload(2, &[10_000]));
    // Truncate the 150-token file.
    let f150 = kv_files(&d.0).into_iter().find(|p| kv_store::read_header(p).unwrap().tokens.len() == 150).unwrap();
    let len = fs::metadata(&f150).unwrap().len();
    fs::OpenOptions::new().write(true).open(&f150).unwrap().set_len(len - 100).unwrap();
    assert!(load(&s, &toks, &[]).is_none(), "truncated payload must be rejected");
    assert!(!f150.exists());
    assert_eq!(load(&s, &toks, &[]).unwrap().0, 100);
    // Concurrent deletion (ENOENT) is tolerated: entry is forgotten, no panic.
    let f100 = kv_files(&d.0).pop().unwrap();
    fs::remove_file(&f100).unwrap();
    assert!(load(&s, &toks, &[]).is_none());
    assert!(s.lookup(&toks, &[]).is_none());
    // Header corruption is detected at startup scan and the file removed.
    save(&s, &toks[..120], &[], payload(4, &[100]), false);
    let f120 = kv_files(&d.0).pop().unwrap();
    let mut b = fs::read(&f120).unwrap();
    b[70] ^= 1;
    fs::write(&f120, &b).unwrap();
    drop(s);
    let s2 = open(&d.0, 1 << 30, fp("a"));
    assert_eq!(s2.stats().entries, 0);
    assert!(!f120.exists());
}

#[test]
fn kv_store_files_are_private_and_stale_tmp_files_are_cleaned() {
    let d = TempDir::new("perms");
    let f = fp("a");
    let toks: Vec<u32> = (0..32).collect();
    {
        let s = open(&d.0, 1 << 30, f);
        save(&s, &toks[..16], &[], payload(1, &[128]), false);
    }
    let file = kv_files(&d.0).pop().unwrap();
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
    let sub = file.parent().unwrap().to_path_buf();
    assert_eq!(fs::metadata(&sub).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(&d.0).unwrap().permissions().mode() & 0o777, 0o700);
    // Simulate a crash mid-write: an old temp file from a dead writer and one
    // left by an earlier process with our PID are removed; a fresh foreign one stays.
    let stale = sub.join(".tmp.999999.1");
    fs::write(&stale, b"partial").unwrap();
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    fs::File::options().write(true).open(&stale).unwrap().set_modified(old).unwrap();
    let ours = sub.join(format!(".tmp.{}.77", std::process::id()));
    fs::write(&ours, b"partial").unwrap();
    let fresh = sub.join(".tmp.999998.1");
    fs::write(&fresh, b"in-flight").unwrap();
    let s = open(&d.0, 1 << 30, f);
    assert!(!stale.exists());
    assert!(!ours.exists());
    assert!(fresh.exists(), "a concurrently-writing process's fresh temp file must survive");
    assert_eq!(s.stats().entries, 1, "temp files are never indexed");
}

#[test]
fn kv_store_hard_disk_cap_evicts_lru_and_hits_refresh_order() {
    let d = TempDir::new("cap");
    let entry = 100_000usize;
    // Room for three entries (headers included) but not four.
    let cap = (entry as u64 + 4096) * 3 + 1000;
    let s = open(&d.0, cap, fp("a"));
    let base: Vec<u32> = (0..10).collect();
    let prompt = |k: u32| -> Vec<u32> { base.iter().copied().chain([1000 + k, 7]).collect() };
    for k in 0..3 {
        let p = prompt(k);
        save(&s, &p[..11], &[], payload(k as u8, &[entry]), false);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(s.stats().entries, 3);
    // Touch entry 0 so entry 1 becomes least recently used.
    assert_eq!(load(&s, &prompt(0), &[]).unwrap().0, 11);
    std::thread::sleep(std::time::Duration::from_millis(5));
    let p3 = prompt(3);
    save(&s, &p3[..11], &[], payload(3, &[entry]), false);
    let st = s.stats();
    assert_eq!(st.entries, 3);
    assert!(st.bytes <= cap, "disk usage {} exceeds cap {cap}", st.bytes);
    assert!(st.evictions >= 1);
    assert!(s.lookup(&prompt(1), &[]).is_none(), "LRU entry must be evicted");
    assert!(s.lookup(&prompt(0), &[]).is_some(), "recently hit entry must survive");
    assert!(s.lookup(&prompt(2), &[]).is_some());
    assert!(s.lookup(&prompt(3), &[]).is_some());
    let on_disk: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk <= cap);
    // A snapshot larger than the whole cap is rejected, never written.
    assert!(!s.submit(prompt(9)[..11].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(9, &[cap as usize + 1])), false));
}

#[test]
fn kv_store_cap_is_global_across_models_and_lru_survives_restart() {
    let d = TempDir::new("global");
    let entry = 50_000usize;
    let cap = (entry as u64 + 4096) * 2 + 100;
    let t: Vec<u32> = (0..40).collect();
    {
        let a = open(&d.0, cap, fp("model-a"));
        save(&a, &t[..20], &[], payload(1, &[entry]), false);
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
    let b = open(&d.0, cap, fp("model-b"));
    save(&b, &t[..21], &[], payload(2, &[entry]), false);
    std::thread::sleep(std::time::Duration::from_millis(20));
    save(&b, &t[..22], &[], payload(3, &[entry]), false);
    let files = kv_files(&d.0);
    let total: u64 = files.iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(total <= cap, "global usage {total} exceeds cap {cap}");
    assert_eq!(files.len(), 2);
    // Model A's older snapshot was the global LRU victim.
    let a = open(&d.0, cap, fp("model-a"));
    assert_eq!(a.stats().entries, 0);
    assert_eq!(b.stats().entries, 2);
}

#[test]
fn kv_store_ephemeral_checkpoints_are_superseded_and_clear_removes_all() {
    let d = TempDir::new("eph");
    let s = open(&d.0, 1 << 30, fp("a"));
    let t: Vec<u32> = (0..100).collect();
    save(&s, &t[..10], &[], payload(1, &[8]), false); // semantic, kept
    save(&s, &t[..40], &[], payload(2, &[8]), true); // periodic progress
    save(&s, &t[..80], &[], payload(3, &[8]), true); // supersedes 40
    assert_eq!(s.stats().entries, 2);
    assert_eq!(load(&s, &t[..50], &[]).unwrap().0, 10);
    assert_eq!(load(&s, &t, &[]).unwrap().0, 80);
    let (n, _) = s.clear();
    assert_eq!(n, 2);
    assert_eq!(s.stats().entries, 0);
    assert!(kv_files(&d.0).is_empty());
    // Directory-level management helpers (used by `inferrax cache status|clear`).
    save(&s, &t[..10], &[], payload(1, &[8]), false);
    let sum = kv_store::summarize_dir(&d.0);
    assert_eq!(sum.len(), 1);
    assert_eq!(sum[0].entries, 1);
    assert_eq!(sum[0].max_tokens, 10);
    assert_eq!(kv_store::clear_dir(&d.0).unwrap().0, 1);
    assert!(kv_files(&d.0).is_empty());
}

#[test]
fn kv_store_writer_backpressure_never_blocks() {
    let d = TempDir::new("backpressure");
    let mut cfg = KvStoreConfig::new(d.0.clone(), 1 << 30);
    cfg.queue_bytes = 64 << 10;
    let s = KvStore::open(cfg, fp("a")).unwrap();
    let t: Vec<u32> = (0..10_000).collect();
    let started = std::time::Instant::now();
    let mut accepted = 0;
    for k in 0..64usize {
        if s.submit(t[..100 + k].to_vec(), Vec::new(), 9, Vec::new(), Box::new(payload(k as u8, &[48 << 10])), false) {
            accepted += 1;
        }
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(2), "submit must never block on I/O");
    s.flush();
    let st = s.stats();
    assert!(accepted >= 1);
    assert_eq!(st.writes as usize, accepted);
    assert_eq!(st.write_skips as usize, 64 - accepted);
}

#[test]
fn kv_store_concurrent_read_write_evict_stress() {
    let d = TempDir::new("stress");
    let entry = 20_000usize;
    let cap = (entry as u64 + 4096) * 6;
    let s = Arc::new(open(&d.0, cap, fp("a")));
    let base: Vec<u32> = (0..64).collect();
    let mut handles = Vec::new();
    for w in 0..4u32 {
        let s = Arc::clone(&s);
        let base = base.clone();
        handles.push(std::thread::spawn(move || {
            for k in 0..40u32 {
                let mut toks = base.clone();
                toks.push(10_000 + w * 1000 + k);
                let p = payload((w * 7 + k) as u8, &[entry]);
                let _ = s.submit(toks.clone(), Vec::new(), 9, Vec::new(), Box::new(p.clone()), k % 3 == 0);
                // Readers race eviction: every successful load must be bit-exact.
                let mut prompt = toks.clone();
                prompt.push(1);
                if let Some(hit) = s.lookup(&prompt, &[]) {
                    if let Ok((_, bufs)) = s.load(&hit, |h| {
                        Some(h.buffer_lens.iter().map(|&l| vec![0u8; l as usize]).collect::<Vec<Vec<u8>>>())
                    }) {
                        assert_eq!(bufs, p);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    s.flush();
    let st = s.stats();
    assert!(st.bytes <= cap);
    let on_disk: u64 = kv_files(&d.0).iter().map(|p| fs::metadata(p).unwrap().len()).sum();
    assert!(on_disk <= cap);
    assert_eq!(st.corrupt, 0);
    // Every surviving entry is valid after a restart.
    drop(s);
    let s2 = open(&d.0, cap, fp("a"));
    assert_eq!(s2.stats().corrupt, 0);
    assert!(s2.stats().entries >= 1);
}

#[test]
fn kv_store_lookup_waits_for_matching_inflight_write_and_never_misses() {
    let d = TempDir::new("inflight");
    let s = open(&d.0, 1 << 30, fp("a"));
    let toks: Vec<u32> = (0..500).collect();
    let p = payload(99, &[512 << 10]);
    assert!(s.submit(toks[..400].to_vec(), Vec::new(), 9, b"m".to_vec(), Box::new(p.clone()), false));
    // Immediately look up without calling flush(): must hit the in-flight prefix!
    let (n, bufs, _) = load(&s, &toks, &[]).expect("lookup must wait for matching in-flight write");
    assert_eq!(n, 400);
    assert_eq!(bufs, p);
}
