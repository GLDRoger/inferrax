//! Persistent SSD-tiered prefix KV cache (`IRXKV001`).
//!
//! Prompt-boundary decoder states are written to SSD by a bounded background
//! writer, indexed at startup from small headers only (the KV payload is never
//! read until a request actually hits it), and restored lazily into a fresh
//! decoder on a longest-prefix match. Every file carries a 256-bit model and
//! runtime fingerprint, a header CRC32C and a payload CRC32C. Writes are
//! crash-safe (`0o600` temp file + `fsync` + atomic `rename`) and a hard disk
//! cap is enforced with LRU eviction after every write.
//!
//! On-disk layout (all integers little-endian):
//!
//! ```text
//! [0..128)            fixed header (see `FixedHeader`), CRC32C over [0..124) at 124
//! [128..header_len)   tokens u32[n] | image keys (u64 start, u64 len, u64 hash)[k]
//!                     | buffer lengths u64[b] | model meta bytes | label bytes | pad to 64
//! [header_len..)      payload: buffer 0 bytes | buffer 1 bytes | ...
//! ```

use crate::vision::ImageSpanKey;
use sha2::{Digest, Sha256};
use std::collections::{HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// File magic: `IRXKV001`.
pub const MAGIC: &[u8; 8] = b"IRXKV001";
/// Binary format version (bumped on any layout change).
pub const FORMAT_VERSION: u32 = 1;
/// File extension of finished snapshot files.
pub const EXTENSION: &str = "kvcache";
/// Default hard disk cap (32 GiB).
pub const DEFAULT_DISK_CAP: u64 = 32 << 30;
/// Bump whenever any model's exported state layout or numerics change.
pub const KV_STATE_REVISION: u32 = 1;

const FIXED: usize = 128;
const ALIGN: usize = 64;
const MAX_TOKENS: usize = 1 << 26;
const MAX_IMAGE_KEYS: usize = 1 << 16;
const MAX_BUFFERS: usize = 1 << 16;
const MAX_META: usize = 64 << 20;
const MAX_LABEL: usize = 1024;
const MAX_VAR: usize = 512 << 20;
const MAX_PAYLOAD: u64 = 1 << 42;
const FLAG_EPHEMERAL: u32 = 1;
/// Stale temp files older than this are removed on startup (any PID).
const STALE_TMP: Duration = Duration::from_secs(120);
/// At most this many bytes of captured snapshots may wait for the writer.
const DEFAULT_QUEUE_BYTES: u64 = 2 << 30;
const DEFAULT_QUEUE_JOBS: usize = 8;

// ---------------------------------------------------------------------------
// CRC32C (Castagnoli), hardware accelerated on Apple Silicon.
// ---------------------------------------------------------------------------

/// Incremental CRC32C. `crc32c_update(0, data)` returns the standard CRC32C.
pub fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: the `crc` target feature was detected at runtime.
            return unsafe { crc32c_hw(crc, data) };
        }
    }
    crc32c_sw(crc, data)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32c_hw(crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    let mut c = !crc;
    // Three independent streams hide the 3-cycle CRC latency on large inputs.
    const BLOCK: usize = 8 * 1024;
    let mut rest = data;
    while rest.len() >= 3 * BLOCK {
        let (a, tail) = rest.split_at(BLOCK);
        let (b, tail) = tail.split_at(BLOCK);
        let (d, tail) = tail.split_at(BLOCK);
        let (mut c1, mut c2) = (0u32, 0u32);
        for ((wa, wb), wd) in a.chunks_exact(8).zip(b.chunks_exact(8)).zip(d.chunks_exact(8)) {
            c = __crc32cd(c, u64::from_le_bytes(wa.try_into().unwrap()));
            c1 = __crc32cd(c1, u64::from_le_bytes(wb.try_into().unwrap()));
            c2 = __crc32cd(c2, u64::from_le_bytes(wd.try_into().unwrap()));
        }
        c = crc32c_shift(c, BLOCK) ^ c1;
        c = crc32c_shift(c, BLOCK) ^ c2;
        rest = tail;
    }
    let words = rest.chunks_exact(8);
    let tail = words.remainder();
    for w in words {
        c = __crc32cd(c, u64::from_le_bytes(w.try_into().unwrap()));
    }
    for &b in tail {
        c = __crc32cb(c, b);
    }
    !c
}

/// Advance a raw (non-inverted) CRC register over `len` zero bytes.
#[cfg(target_arch = "aarch64")]
fn crc32c_shift(crc: u32, len: usize) -> u32 {
    // Multiply by x^(8*len) mod P using the precomputed GF(2) operator.
    static OPS: std::sync::OnceLock<[u32; 32]> = std::sync::OnceLock::new();
    debug_assert_eq!(len, 8 * 1024);
    let op = OPS.get_or_init(|| zero_operator(8 * 1024));
    gf2_matrix_times(op, crc)
}

#[cfg(target_arch = "aarch64")]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0;
    while vec != 0 {
        if vec & 1 != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for n in 0..32 {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

/// Operator matrix that appends `len` zero bytes to a raw CRC32C register.
#[cfg(target_arch = "aarch64")]
fn zero_operator(len: usize) -> [u32; 32] {
    // Operator for one zero bit (reflected polynomial).
    let mut odd = [0u32; 32];
    odd[0] = 0x82F6_3B78;
    let mut row = 1u32;
    for item in odd.iter_mut().skip(1) {
        *item = row;
        row <<= 1;
    }
    let mut even = [0u32; 32];
    gf2_matrix_square(&mut even, &odd); // 2 bits
    gf2_matrix_square(&mut odd, &even); // 4 bits
    // Identity accumulator.
    let mut result = [0u32; 32];
    for (n, item) in result.iter_mut().enumerate() {
        *item = 1 << n;
    }
    let mut len = len;
    loop {
        gf2_matrix_square(&mut even, &odd); // even = odd^2 (next power of two bytes)
        if len & 1 != 0 {
            result = compose(&even, &result);
        }
        len >>= 1;
        if len == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if len & 1 != 0 {
            result = compose(&odd, &result);
        }
        len >>= 1;
        if len == 0 {
            break;
        }
    }
    result
}

#[cfg(target_arch = "aarch64")]
fn compose(a: &[u32; 32], b: &[u32; 32]) -> [u32; 32] {
    let mut out = [0u32; 32];
    for n in 0..32 {
        out[n] = gf2_matrix_times(a, b[n]);
    }
    out
}

fn crc32c_sw(crc: u32, data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0x82F6_3B78 } else { c >> 1 };
            }
            *slot = c;
        }
        t
    });
    let mut c = !crc;
    for &b in data {
        c = table[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

// ---------------------------------------------------------------------------
// Small bounds-checked binary codec for model metadata.
// ---------------------------------------------------------------------------

/// Little-endian metadata writer for model-specific snapshot fields.
#[derive(Default)]
pub(crate) struct MetaWriter(pub(crate) Vec<u8>);

impl MetaWriter {
    pub(crate) fn u8(&mut self, v: u8) -> &mut Self { self.0.push(v); self }
    pub(crate) fn bool(&mut self, v: bool) -> &mut Self { self.u8(v as u8) }
    pub(crate) fn u32(&mut self, v: u32) -> &mut Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub(crate) fn i32(&mut self, v: i32) -> &mut Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub(crate) fn u64(&mut self, v: u64) -> &mut Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub(crate) fn usize(&mut self, v: usize) -> &mut Self { self.u64(v as u64) }
    pub(crate) fn u32s(&mut self, v: &[u32]) -> &mut Self {
        self.usize(v.len());
        for &x in v { self.u32(x); }
        self
    }
    pub(crate) fn f32s(&mut self, v: &[f32]) -> &mut Self {
        self.usize(v.len());
        for &x in v { self.u32(x.to_bits()); }
        self
    }
}

/// Bounds-checked reader matching [`MetaWriter`]. Every accessor fails cleanly
/// (never panics or over-allocates) on truncated or malicious input.
pub(crate) struct MetaReader<'a> {
    data: &'a [u8],
}

impl<'a> MetaReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self { Self { data } }
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.data.len() { return None; }
        let (a, b) = self.data.split_at(n);
        self.data = b;
        Some(a)
    }
    pub(crate) fn u8(&mut self) -> Option<u8> { self.take(1).map(|b| b[0]) }
    pub(crate) fn bool(&mut self) -> Option<bool> {
        match self.u8()? { 0 => Some(false), 1 => Some(true), _ => None }
    }
    pub(crate) fn u32(&mut self) -> Option<u32> { self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) }
    pub(crate) fn i32(&mut self) -> Option<i32> { self.take(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())) }
    pub(crate) fn u64(&mut self) -> Option<u64> { self.take(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())) }
    pub(crate) fn usize(&mut self) -> Option<usize> { usize::try_from(self.u64()?).ok() }
    fn len(&mut self, elem: usize) -> Option<usize> {
        let n = self.usize()?;
        (n.checked_mul(elem)? <= self.data.len()).then_some(n)
    }
    pub(crate) fn u32s(&mut self) -> Option<Vec<u32>> {
        let n = self.len(4)?;
        (0..n).map(|_| self.u32()).collect()
    }
    pub(crate) fn f32s(&mut self) -> Option<Vec<f32>> {
        let n = self.len(4)?;
        (0..n).map(|_| self.u32().map(f32::from_bits)).collect()
    }
    pub(crate) fn remaining(&self) -> usize { self.data.len() }
    pub(crate) fn is_empty(&self) -> bool { self.data.is_empty() }
}

// ---------------------------------------------------------------------------
// Payload sources / sinks (GPU shared buffers in production, host Vecs in tests).
// ---------------------------------------------------------------------------

/// Read-only view of a captured snapshot's raw buffers (written by the writer thread).
pub trait PayloadSource: Send {
    fn count(&self) -> usize;
    fn bytes(&self, index: usize) -> &[u8];
}

/// Writable destination buffers for a snapshot payload read from disk.
pub trait PayloadSink {
    fn count(&self) -> usize;
    fn bytes_mut(&mut self, index: usize) -> &mut [u8];
}

impl PayloadSource for Vec<Vec<u8>> {
    fn count(&self) -> usize { self.len() }
    fn bytes(&self, index: usize) -> &[u8] { &self[index] }
}

impl PayloadSink for Vec<Vec<u8>> {
    fn count(&self) -> usize { self.len() }
    fn bytes_mut(&mut self, index: usize) -> &mut [u8] { &mut self[index] }
}

// ---------------------------------------------------------------------------
// Fingerprint
// ---------------------------------------------------------------------------

/// 256-bit identity of the model checkpoint, runtime precision and format version.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Fingerprint(pub [u8; 32]);

impl Fingerprint {
    /// Hash arbitrary identity material together with the binary format version.
    pub fn from_material(material: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(MAGIC);
        h.update(FORMAT_VERSION.to_le_bytes());
        h.update(material);
        Self(h.finalize().into())
    }

    /// Short hex directory name (first 128 bits).
    pub fn dir_name(&self) -> String {
        self.0[..16].iter().map(|b| format!("{b:02x}")).collect()
    }
}

// ---------------------------------------------------------------------------
// Header
// ---------------------------------------------------------------------------

/// Decoded variable header of a snapshot file.
#[derive(Clone, Debug)]
pub struct SnapshotHeader {
    pub kind: u32,
    pub ephemeral: bool,
    pub fingerprint: Fingerprint,
    pub created_ms: u64,
    pub tokens: Vec<u32>,
    pub image_keys: Vec<ImageSpanKey>,
    pub buffer_lens: Vec<u64>,
    pub meta: Vec<u8>,
    pub label: String,
    pub header_len: u64,
    pub payload_len: u64,
    payload_crc: u32,
}

fn pad(n: usize) -> usize { n.div_ceil(ALIGN) * ALIGN }

fn le_u32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn le_u64(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

#[allow(clippy::too_many_arguments)]
fn encode_header(
    fp: &Fingerprint,
    kind: u32,
    ephemeral: bool,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    buffer_lens: &[u64],
    meta: &[u8],
    label: &str,
    payload_crc: u32,
) -> Vec<u8> {
    let label = &label.as_bytes()[..label.floor_char_boundary(MAX_LABEL)];
    let mut var = Vec::with_capacity(tokens.len() * 4 + image_keys.len() * 24 + buffer_lens.len() * 8 + meta.len() + label.len());
    for &t in tokens { var.extend_from_slice(&t.to_le_bytes()); }
    for k in image_keys {
        var.extend_from_slice(&(k.start as u64).to_le_bytes());
        var.extend_from_slice(&(k.n_tokens as u64).to_le_bytes());
        var.extend_from_slice(&k.hash.to_le_bytes());
    }
    for &l in buffer_lens { var.extend_from_slice(&l.to_le_bytes()); }
    var.extend_from_slice(meta);
    var.extend_from_slice(label);
    let header_len = pad(FIXED + var.len());
    var.resize(header_len - FIXED, 0);
    let payload_len: u64 = buffer_lens.iter().copied().fold(0u64, u64::saturating_add);
    let mut h = vec![0u8; FIXED];
    h[0..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    h[12..16].copy_from_slice(&(if ephemeral { FLAG_EPHEMERAL } else { 0 }).to_le_bytes());
    h[16..48].copy_from_slice(&fp.0);
    h[48..56].copy_from_slice(&(header_len as u64).to_le_bytes());
    h[56..64].copy_from_slice(&payload_len.to_le_bytes());
    h[64..72].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
    h[72..80].copy_from_slice(&now_ms().to_le_bytes());
    h[80..84].copy_from_slice(&(tokens.len() as u32).to_le_bytes());
    h[84..88].copy_from_slice(&(image_keys.len() as u32).to_le_bytes());
    h[88..92].copy_from_slice(&kind.to_le_bytes());
    h[92..96].copy_from_slice(&(meta.len() as u32).to_le_bytes());
    h[96..100].copy_from_slice(&(buffer_lens.len() as u32).to_le_bytes());
    h[100..104].copy_from_slice(&payload_crc.to_le_bytes());
    h[104..108].copy_from_slice(&crc32c_update(0, &var).to_le_bytes());
    h[108..112].copy_from_slice(&(label.len() as u32).to_le_bytes());
    let crc = crc32c_update(0, &h[..124]);
    h[124..128].copy_from_slice(&crc.to_le_bytes());
    h.extend_from_slice(&var);
    h
}

/// Parse and fully validate the fixed header. Returns `(header_len, payload_len)`.
fn parse_fixed(h: &[u8; FIXED], file_len: u64) -> Result<(usize, u64), String> {
    if &h[0..8] != MAGIC {
        return Err("bad magic".into());
    }
    if le_u32(h, 8) != FORMAT_VERSION {
        return Err(format!("unsupported format version {}", le_u32(h, 8)));
    }
    if crc32c_update(0, &h[..124]) != le_u32(h, 124) {
        return Err("header checksum mismatch".into());
    }
    let header_len = le_u64(h, 48);
    let payload_len = le_u64(h, 56);
    if header_len < FIXED as u64 || header_len > (FIXED + MAX_VAR) as u64 || header_len % ALIGN as u64 != 0 {
        return Err("invalid header length".into());
    }
    if payload_len > MAX_PAYLOAD || header_len.checked_add(payload_len) != Some(file_len) {
        return Err("truncated or oversized file".into());
    }
    Ok((header_len as usize, payload_len))
}

fn parse_var(h: &[u8; FIXED], var: &[u8], header_len: u64, payload_len: u64) -> Result<SnapshotHeader, String> {
    if crc32c_update(0, var) != le_u32(h, 104) {
        return Err("header body checksum mismatch".into());
    }
    let n_tokens = le_u32(h, 80) as usize;
    let n_keys = le_u32(h, 84) as usize;
    let meta_len = le_u32(h, 92) as usize;
    let n_bufs = le_u32(h, 96) as usize;
    let label_len = le_u32(h, 108) as usize;
    if n_tokens > MAX_TOKENS || n_keys > MAX_IMAGE_KEYS || meta_len > MAX_META || n_bufs > MAX_BUFFERS
        || label_len > MAX_LABEL || le_u64(h, 64) != n_tokens as u64
    {
        return Err("header field out of range".into());
    }
    let need = n_tokens * 4 + n_keys * 24 + n_bufs * 8 + meta_len + label_len;
    if need > var.len() || var.len() != pad(FIXED + need) - FIXED {
        return Err("header body size mismatch".into());
    }
    let mut o = 0;
    let tokens: Vec<u32> = (0..n_tokens).map(|i| le_u32(var, i * 4)).collect();
    o += n_tokens * 4;
    let mut image_keys = Vec::with_capacity(n_keys);
    for _ in 0..n_keys {
        let start = usize::try_from(le_u64(var, o)).map_err(|_| "image key overflow")?;
        let n = usize::try_from(le_u64(var, o + 8)).map_err(|_| "image key overflow")?;
        let hash = le_u64(var, o + 16);
        if start.checked_add(n).is_none_or(|end| end > n_tokens) {
            return Err("image key outside token range".into());
        }
        image_keys.push(ImageSpanKey { start, n_tokens: n, hash });
        o += 24;
    }
    let buffer_lens: Vec<u64> = (0..n_bufs).map(|i| le_u64(var, o + i * 8)).collect();
    o += n_bufs * 8;
    let mut total = 0u64;
    for &l in &buffer_lens {
        if l == 0 {
            return Err("zero-length buffer in header".into());
        }
        total = total.checked_add(l).ok_or("payload length overflow")?;
    }
    if total != payload_len {
        return Err("buffer lengths disagree with payload length".into());
    }
    let meta = var[o..o + meta_len].to_vec();
    o += meta_len;
    let label = String::from_utf8_lossy(&var[o..o + label_len]).into_owned();
    Ok(SnapshotHeader {
        kind: le_u32(h, 88),
        ephemeral: le_u32(h, 12) & FLAG_EPHEMERAL != 0,
        fingerprint: Fingerprint(h[16..48].try_into().unwrap()),
        created_ms: le_u64(h, 72),
        tokens,
        image_keys,
        buffer_lens,
        meta,
        label,
        header_len,
        payload_len,
        payload_crc: le_u32(h, 100),
    })
}

fn open_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "macos")]
    {
        // O_NOFOLLOW from <sys/fcntl.h> on macOS.
        opts.custom_flags(0x0100);
    }
    opts.open(path)
}

/// Read and validate only the header of a snapshot file (never the payload).
pub fn read_header(path: &Path) -> Result<SnapshotHeader, String> {
    let mut f = open_nofollow(path).map_err(|e| e.to_string())?;
    read_header_from(&mut f)
}

fn read_header_from(f: &mut File) -> Result<SnapshotHeader, String> {
    let meta = f.metadata().map_err(|e| e.to_string())?;
    if !meta.file_type().is_file() {
        return Err("not a regular file".into());
    }
    let file_len = meta.len();
    let mut fixed = [0u8; FIXED];
    f.read_exact(&mut fixed).map_err(|e| format!("short header: {e}"))?;
    let (header_len, payload_len) = parse_fixed(&fixed, file_len)?;
    let mut var = vec![0u8; header_len - FIXED];
    f.read_exact(&mut var).map_err(|e| format!("short header body: {e}"))?;
    parse_var(&fixed, &var, header_len as u64, payload_len)
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn mtime_ms(meta: &fs::Metadata) -> u64 {
    meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64)
}

/// Longest prefix shared by two (tokens, image-span) sequences; never splits an image span.
pub(crate) fn multimodal_lcp(tokens_a: &[u32], keys_a: &[ImageSpanKey], tokens_b: &[u32], keys_b: &[ImageSpanKey]) -> usize {
    let mut lcp = tokens_a.iter().zip(tokens_b).take_while(|(a, b)| a == b).count();
    if keys_a.is_empty() && keys_b.is_empty() {
        return lcp;
    }
    let mut ia = keys_a.iter().filter(|k| k.start < lcp);
    let mut ib = keys_b.iter().filter(|k| k.start < lcp);
    loop {
        match (ia.next(), ib.next()) {
            (Some(a), Some(b)) => {
                if a != b {
                    lcp = lcp.min(a.start.min(b.start));
                    break;
                }
                if a.start + a.n_tokens > lcp {
                    lcp = a.start;
                    break;
                }
            }
            (Some(a), None) => {
                lcp = lcp.min(a.start);
                break;
            }
            (None, Some(b)) => {
                lcp = lcp.min(b.start);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

fn entry_name(tokens: &[u32], image_keys: &[ImageSpanKey]) -> String {
    let mut h = Sha256::new();
    h.update((tokens.len() as u64).to_le_bytes());
    for &t in tokens { h.update(t.to_le_bytes()); }
    for k in image_keys {
        h.update((k.start as u64).to_le_bytes());
        h.update((k.n_tokens as u64).to_le_bytes());
        h.update(k.hash.to_le_bytes());
    }
    let d = h.finalize();
    let hex: String = d[..16].iter().map(|b| format!("{b:02x}")).collect();
    format!("{:08}-{hex}.{EXTENSION}", tokens.len().min(99_999_999))
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

/// Resolve the default persistent prefix-cache directory:
/// `$INFERRAX_CACHE_DIR/kv-cache`, else `$XDG_CACHE_HOME/inferrax/kv-cache`,
/// else `~/.cache/inferrax/kv-cache`.
pub fn default_cache_dir() -> PathBuf {
    let nonempty = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = nonempty("INFERRAX_CACHE_DIR") {
        return d.join("kv-cache");
    }
    if let Some(d) = nonempty("XDG_CACHE_HOME") {
        return d.join("inferrax").join("kv-cache");
    }
    let home = nonempty("HOME").unwrap_or_else(std::env::temp_dir);
    home.join(".cache").join("inferrax").join("kv-cache")
}

/// Persistent prefix-cache configuration.
#[derive(Clone, Debug)]
pub struct KvStoreConfig {
    /// Root directory shared by all models (each fingerprint gets its own subdirectory).
    pub dir: PathBuf,
    /// Hard cap on total bytes of `.kvcache` files under `dir` (all models).
    pub cap_bytes: u64,
    /// Maximum bytes of captured snapshots waiting for the background writer.
    pub queue_bytes: u64,
    /// Human-readable model label stored in headers (for `inferrax cache status`).
    pub label: String,
}

impl KvStoreConfig {
    pub fn new(dir: PathBuf, cap_bytes: u64) -> Self {
        Self { dir, cap_bytes, queue_bytes: DEFAULT_QUEUE_BYTES, label: String::new() }
    }
}

/// Cumulative statistics of the persistent SSD prefix cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvStoreStats {
    pub entries: usize,
    pub bytes: u64,
    pub cap_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub tokens_restored: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub writes: u64,
    pub write_skips: u64,
    pub evictions: u64,
    pub corrupt: u64,
    pub pending_writes: usize,
}

struct Entry {
    id: u64,
    name: String,
    tokens: Arc<[u32]>,
    image_keys: Vec<ImageSpanKey>,
    bytes: u64,
    last_used: u64,
    ephemeral: bool,
}

struct Foreign {
    path: PathBuf,
    bytes: u64,
    mtime: u64,
}

struct Index {
    entries: Vec<Entry>,
    foreign: Vec<Foreign>,
    next_id: u64,
    clock: u64,
}

impl Index {
    fn own_bytes(&self) -> u64 { self.entries.iter().map(|e| e.bytes).sum() }
    fn tick(&mut self) -> u64 {
        self.clock = self.clock.max(now_ms()) + 1;
        self.clock
    }
}

struct Job {
    tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    kind: u32,
    meta: Vec<u8>,
    ephemeral: bool,
    bytes: u64,
    payload: Box<dyn PayloadSource>,
}

struct Queue {
    jobs: VecDeque<Job>,
    bytes: u64,
    active_bytes: u64,
    active: Option<(Vec<u32>, Vec<ImageSpanKey>)>,
    busy: bool,
    shutdown: bool,
}

impl Queue {
    fn total_bytes(&self) -> u64 {
        self.bytes.saturating_add(self.active_bytes)
    }
}

struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    tokens_restored: AtomicU64,
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    writes: AtomicU64,
    write_skips: AtomicU64,
    evictions: AtomicU64,
    corrupt: AtomicU64,
}

struct Shared {
    root: PathBuf,
    dir: PathBuf,
    cap: u64,
    queue_cap: u64,
    label: String,
    fingerprint: Fingerprint,
    index: Mutex<Index>,
    queue: Mutex<Queue>,
    queue_cv: Condvar,
    idle_cv: Condvar,
    counters: Counters,
}

/// Result of a successful prefix lookup.
#[derive(Clone, Debug)]
pub struct DiskHit {
    pub id: u64,
    pub tokens: Arc<[u32]>,
    pub image_keys: Vec<ImageSpanKey>,
    pub bytes: u64,
}

impl DiskHit {
    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn is_empty(&self) -> bool { self.tokens.is_empty() }
}

/// Persistent SSD prefix KV store. Cheap to share via `Arc`; dropping the last
/// handle drains pending writes before the writer thread exits.
pub struct KvStore {
    shared: Arc<Shared>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_TMPS: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

fn active_tmps() -> &'static Mutex<HashSet<String>> {
    ACTIVE_TMPS.get_or_init(|| Mutex::new(HashSet::new()))
}

struct ActiveTmpGuard(String);
impl ActiveTmpGuard {
    fn register(name: String) -> Self {
        lock(active_tmps()).insert(name.clone());
        Self(name)
    }
}
impl Drop for ActiveTmpGuard {
    fn drop(&mut self) {
        lock(active_tmps()).remove(&self.0);
    }
}

fn is_tmp(name: &str) -> bool { name.starts_with(".tmp.") }

/// Remove a temp file left by a crashed writer (any PID, older than `STALE_TMP`)
/// or by an earlier process that reused our PID — never deleting an active in-process
/// writer's temp file or a fresh/future-mtime temp file from another live process.
fn stale_tmp(name: &str, meta: &fs::Metadata) -> bool {
    if lock(active_tmps()).contains(name) {
        return false;
    }
    let pid = std::process::id().to_string();
    let ours = name.strip_prefix(".tmp.").and_then(|r| r.split('.').next()) == Some(pid.as_str());
    let old = meta
        .modified()
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|a| a >= STALE_TMP);
    ours || old
}

fn ensure_private_dir(root: &Path, dir: &Path) -> Result<(), String> {
    if let Ok(m) = fs::symlink_metadata(root) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing symlinked prefix-cache root: {}", root.display()));
        }
        if !m.file_type().is_dir() {
            return Err(format!("prefix-cache root is not a directory: {}", root.display()));
        }
    }
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for d in [root, dir] {
        let m = fs::symlink_metadata(d).map_err(|e| format!("{}: {e}", d.display()))?;
        if m.file_type().is_symlink() || !m.file_type().is_dir() {
            return Err(format!("refusing symlinked or non-directory prefix-cache path: {}", d.display()));
        }
        let _ = fs::set_permissions(d, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

impl KvStore {
    /// Open (creating if needed) the store for `fingerprint` and index existing
    /// snapshots from headers only. Corrupt files and stale temp files are removed.
    pub fn open(cfg: KvStoreConfig, fingerprint: Fingerprint) -> Result<Self, String> {
        let root = cfg.dir.clone();
        let dir = root.join(fingerprint.dir_name());
        ensure_private_dir(&root, &dir)?;
        let counters = Counters {
            hits: AtomicU64::new(0), misses: AtomicU64::new(0), tokens_restored: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0), bytes_written: AtomicU64::new(0), writes: AtomicU64::new(0),
            write_skips: AtomicU64::new(0), evictions: AtomicU64::new(0), corrupt: AtomicU64::new(0),
        };
        let mut index = Index { entries: Vec::new(), foreign: Vec::new(), next_id: 1, clock: 0 };
        // Own snapshots: header-only scan (never follow symlinks or hardlinks).
        for item in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
            let path = item.path();
            let name = item.file_name().to_string_lossy().into_owned();
            let Ok(meta) = fs::symlink_metadata(&path) else { continue };
            if !meta.file_type().is_file() || meta.nlink() > 1 {
                continue;
            }
            if is_tmp(&name) {
                if stale_tmp(&name, &meta) {
                    let _ = fs::remove_file(&path);
                }
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
                continue;
            }
            let mut f = match open_nofollow(&path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => continue,
            };
            let Ok(fmeta) = f.metadata() else { continue };
            if !fmeta.file_type().is_file() || fmeta.nlink() > 1 {
                continue;
            }
            if fmeta.len() > cfg.cap_bytes {
                eprintln!(
                    "warning: removing oversized prefix-cache file {} ({} > cap {})",
                    path.display(),
                    fmeta.len(),
                    cfg.cap_bytes
                );
                if fs::remove_file(&path).is_ok() {
                    counters.evictions.fetch_add(1, Ordering::Relaxed);
                }
                continue;
            }
            match read_header_from(&mut f) {
                Ok(h) if h.fingerprint == fingerprint
                    && entry_name(&h.tokens, &h.image_keys) == name
                    && !h.tokens.is_empty()
                    && h.header_len.saturating_add(h.payload_len) <= cfg.cap_bytes =>
                {
                    let id = index.next_id;
                    index.next_id += 1;
                    index.entries.push(Entry {
                        id,
                        name,
                        tokens: h.tokens.into(),
                        image_keys: h.image_keys,
                        bytes: fmeta.len(),
                        last_used: mtime_ms(&fmeta),
                        ephemeral: h.ephemeral,
                    });
                }
                Ok(_) | Err(_) => {
                    eprintln!("warning: removing invalid prefix-cache file {}", path.display());
                    counters.corrupt.fetch_add(1, Ordering::Relaxed);
                    let _ = fs::remove_file(&path);
                }
            }
        }
        index.clock = index.entries.iter().map(|e| e.last_used).max().unwrap_or(0);
        index.foreign = scan_foreign(&root, &dir);
        let shared = Arc::new(Shared {
            root,
            dir,
            cap: cfg.cap_bytes,
            queue_cap: cfg.queue_bytes.max(1),
            label: cfg.label,
            fingerprint,
            index: Mutex::new(index),
            queue: Mutex::new(Queue {
                jobs: VecDeque::new(),
                bytes: 0,
                active_bytes: 0,
                active: None,
                busy: false,
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            idle_cv: Condvar::new(),
            counters,
        });
        shared.enforce_cap(None);
        let worker = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("inferrax-kv-writer".into())
            .spawn(move || worker.run_writer())
            .map_err(|e| format!("failed to start prefix-cache writer: {e}"))?;
        Ok(Self { shared, writer: Mutex::new(Some(handle)) })
    }

    pub fn fingerprint(&self) -> Fingerprint { self.shared.fingerprint }
    pub fn dir(&self) -> &Path { &self.shared.dir }
    pub fn root(&self) -> &Path { &self.shared.root }
    pub fn cap_bytes(&self) -> u64 { self.shared.cap }

    pub fn stats(&self) -> KvStoreStats {
        let (entries, bytes) = {
            let idx = lock(&self.shared.index);
            (idx.entries.len(), idx.own_bytes())
        };
        let c = &self.shared.counters;
        let pending = {
            let q = lock(&self.shared.queue);
            q.jobs.len() + usize::from(q.busy)
        };
        KvStoreStats {
            entries,
            bytes,
            cap_bytes: self.shared.cap,
            hits: c.hits.load(Ordering::Relaxed),
            misses: c.misses.load(Ordering::Relaxed),
            tokens_restored: c.tokens_restored.load(Ordering::Relaxed),
            bytes_read: c.bytes_read.load(Ordering::Relaxed),
            bytes_written: c.bytes_written.load(Ordering::Relaxed),
            writes: c.writes.load(Ordering::Relaxed),
            write_skips: c.write_skips.load(Ordering::Relaxed),
            evictions: c.evictions.load(Ordering::Relaxed),
            corrupt: c.corrupt.load(Ordering::Relaxed),
            pending_writes: pending,
        }
    }

    /// Longest indexed prefix of `tokens` (strictly shorter, so at least one
    /// token remains to prefill) whose image spans match exactly.
    pub fn lookup(&self, tokens: &[u32], image_keys: &[ImageSpanKey]) -> Option<DiskHit> {
        self.lookup_bounded(tokens, image_keys, tokens.len().saturating_sub(1))
    }

    /// Like [`lookup`](Self::lookup) but only entries of at most `max_len` tokens.
    /// If a queued or currently-writing snapshot matches a strictly longer prefix
    /// than what is already indexed, waits briefly for that write to land so
    /// back-to-back requests never miss an in-flight SSD snapshot.
    pub fn lookup_bounded(&self, tokens: &[u32], image_keys: &[ImageSpanKey], max_len: usize) -> Option<DiskHit> {
        let cap_len = max_len.min(tokens.len().saturating_sub(1));
        if cap_len == 0 {
            return None;
        }
        let best_indexed = {
            let idx = lock(&self.shared.index);
            idx.entries
                .iter()
                .filter(|e| e.tokens.len() <= cap_len)
                .filter(|e| tokens[..e.tokens.len()] == e.tokens[..])
                .filter(|e| multimodal_lcp(tokens, image_keys, &e.tokens, &e.image_keys) == e.tokens.len())
                .map(|e| e.tokens.len())
                .max()
                .unwrap_or(0)
        };
        let matches_pending = |t: &[u32], k: &[ImageSpanKey]| -> bool {
            t.len() > best_indexed
                && t.len() <= cap_len
                && tokens[..t.len()] == *t
                && multimodal_lcp(tokens, image_keys, t, k) == t.len()
        };
        {
            let mut q = lock(&self.shared.queue);
            while q.active.as_ref().is_some_and(|(t, k)| matches_pending(t, k))
                || q.jobs.iter().any(|j| matches_pending(&j.tokens, &j.image_keys))
            {
                q = self.shared.idle_cv.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        }
        let idx = lock(&self.shared.index);
        let best = idx
            .entries
            .iter()
            .filter(|e| e.tokens.len() <= cap_len)
            .filter(|e| tokens[..e.tokens.len()] == e.tokens[..])
            .filter(|e| multimodal_lcp(tokens, image_keys, &e.tokens, &e.image_keys) == e.tokens.len())
            .max_by_key(|e| (e.tokens.len(), e.last_used))?;
        Some(DiskHit { id: best.id, tokens: Arc::clone(&best.tokens), image_keys: best.image_keys.clone(), bytes: best.bytes })
    }

    /// Longest indexed prefix of `tokens` up to `max_len` without blocking on in-flight writes.
    pub(crate) fn best_indexed_prefix_len(
        &self,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        max_len: usize,
    ) -> usize {
        let cap_len = max_len.min(tokens.len().saturating_sub(1));
        if cap_len == 0 {
            return 0;
        }
        let idx = lock(&self.shared.index);
        idx.entries
            .iter()
            .filter(|e| e.tokens.len() <= cap_len)
            .filter(|e| tokens[..e.tokens.len()] == e.tokens[..])
            .filter(|e| multimodal_lcp(tokens, image_keys, &e.tokens, &e.image_keys) == e.tokens.len())
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Longest common prefix of `tokens` with any indexed entry (diagnostics only).
    pub fn best_lcp(&self, tokens: &[u32], image_keys: &[ImageSpanKey]) -> usize {
        let idx = lock(&self.shared.index);
        idx.entries.iter().map(|e| multimodal_lcp(tokens, image_keys, &e.tokens, &e.image_keys)).max().unwrap_or(0)
    }

    /// Whether an entry with exactly these tokens and image spans is indexed or queued.
    pub fn contains(&self, tokens: &[u32], image_keys: &[ImageSpanKey]) -> bool {
        {
            let idx = lock(&self.shared.index);
            if idx.entries.iter().any(|e| e.tokens[..] == *tokens && e.image_keys == image_keys) {
                return true;
            }
        }
        let q = lock(&self.shared.queue);
        q.active.as_ref().is_some_and(|(t, k)| t == tokens && k == image_keys)
            || q.jobs.iter().any(|j| j.tokens == tokens && j.image_keys == image_keys)
    }

    /// Count a lookup that found nothing usable.
    pub fn record_miss(&self) {
        self.shared.counters.misses.fetch_add(1, Ordering::Relaxed);
    }

    /// Count a successful restore of `tokens` positions.
    pub fn record_restore(&self, tokens: usize) {
        self.shared.counters.hits.fetch_add(1, Ordering::Relaxed);
        self.shared.counters.tokens_restored.fetch_add(tokens as u64, Ordering::Relaxed);
    }

    /// Count a snapshot that was not captured because the writer backlog was full.
    pub fn submit_skipped(&self) {
        self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
    }

    /// Whether the writer queue could accept `bytes` more without blocking.
    pub fn has_room(&self, bytes: u64) -> bool {
        let q = lock(&self.shared.queue);
        !q.shutdown
            && q.jobs.len() < DEFAULT_QUEUE_JOBS
            && q.total_bytes().saturating_add(bytes) <= self.shared.queue_cap
    }

    /// Queue a snapshot for asynchronous persistence. Never blocks: returns
    /// `false` (and counts a skip) if the writer backlog is full.
    pub fn submit(
        &self,
        tokens: Vec<u32>,
        image_keys: Vec<ImageSpanKey>,
        kind: u32,
        meta: Vec<u8>,
        payload: Box<dyn PayloadSource>,
        ephemeral: bool,
    ) -> bool {
        let n = payload.count();
        if tokens.is_empty()
            || tokens.len() > MAX_TOKENS
            || n > MAX_BUFFERS
            || meta.len() > MAX_META
            || image_keys.len() > MAX_IMAGE_KEYS
            || image_keys.iter().any(|k| k.start.checked_add(k.n_tokens).is_none_or(|e| e > tokens.len()))
            || (0..n).any(|i| payload.bytes(i).is_empty())
        {
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let Some(payload_bytes) = (0..n).try_fold(0u64, |acc, i| acc.checked_add(payload.bytes(i).len() as u64)) else {
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if payload_bytes > MAX_PAYLOAD {
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let bytes = payload_bytes.saturating_add(meta.len() as u64);
        let label_len = self.shared.label.floor_char_boundary(MAX_LABEL);
        let var_len = tokens.len() * 4 + image_keys.len() * 24 + n * 8 + meta.len() + label_len;
        if var_len > MAX_VAR {
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let est_total = (pad(FIXED + var_len) as u64).saturating_add(payload_bytes);
        if est_total > self.shared.cap || bytes > self.shared.queue_cap {
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut q = lock(&self.shared.queue);
        // Check capacity (accounting for ephemeral/duplicate jobs that would be coalesced)
        // BEFORE mutating `q.jobs`, so a rejected submission never discards a valid queued job.
        let is_superseded = |j: &Job| -> bool {
            (j.ephemeral
                && j.tokens.len() < tokens.len()
                && multimodal_lcp(&tokens, &image_keys, &j.tokens, &j.image_keys) == j.tokens.len())
                || (j.tokens == tokens && j.image_keys == image_keys)
        };
        let mut freed_jobs = 0usize;
        let mut freed_bytes = 0u64;
        for j in &q.jobs {
            if is_superseded(j) {
                freed_jobs += 1;
                freed_bytes += j.bytes;
            }
        }
        let next_jobs = q.jobs.len() - freed_jobs;
        let next_total = q.total_bytes().saturating_sub(freed_bytes).saturating_add(bytes);
        if q.shutdown || next_jobs >= DEFAULT_QUEUE_JOBS || next_total > self.shared.queue_cap {
            drop(q);
            self.shared.counters.write_skips.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if freed_jobs > 0 {
            q.jobs.retain(|j| !is_superseded(j));
            q.bytes -= freed_bytes;
        }
        q.bytes += bytes;
        q.jobs.push_back(Job { tokens, image_keys, kind, meta, ephemeral, bytes, payload });
        drop(q);
        self.shared.queue_cv.notify_one();
        if freed_jobs > 0 {
            self.shared.idle_cv.notify_all();
        }
        true
    }

    /// Block until every queued snapshot has been written (or dropped).
    pub fn flush(&self) {
        let mut q = lock(&self.shared.queue);
        while !q.jobs.is_empty() || q.busy {
            q = self.shared.idle_cv.wait(q).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Read and verify the snapshot for `hit`, streaming the payload directly
    /// into buffers produced by `alloc(header)`. On corruption, truncation or a
    /// concurrently deleted file the entry is unlinked/forgotten and `Err` is
    /// returned so the caller can transparently fall back to normal prefill.
    pub fn load<S: PayloadSink>(
        &self,
        hit: &DiskHit,
        alloc: impl FnOnce(&SnapshotHeader) -> Option<S>,
    ) -> Result<(SnapshotHeader, S), String> {
        self.load_inner(hit, None, None, alloc)
    }

    /// Like [`load`](Self::load), additionally verifying `header.kind == expected_kind`
    /// and `header.tokens.len() <= max_tokens` before invoking `alloc`.
    pub(crate) fn load_kind<S: PayloadSink>(
        &self,
        hit: &DiskHit,
        expected_kind: u32,
        max_tokens: usize,
        alloc: impl FnOnce(&SnapshotHeader) -> Option<S>,
    ) -> Result<(SnapshotHeader, S), String> {
        self.load_inner(hit, Some(expected_kind), Some(max_tokens), alloc)
    }

    fn load_inner<S: PayloadSink>(
        &self,
        hit: &DiskHit,
        expected_kind: Option<u32>,
        max_tokens: Option<usize>,
        alloc: impl FnOnce(&SnapshotHeader) -> Option<S>,
    ) -> Result<(SnapshotHeader, S), String> {
        let name = {
            let mut idx = lock(&self.shared.index);
            let now = idx.tick();
            let Some(e) = idx.entries.iter_mut().find(|e| e.id == hit.id) else {
                return Err("prefix-cache entry evicted".into());
            };
            e.last_used = now;
            e.name.clone()
        };
        let path = self.shared.dir.join(&name);
        match self.load_path(&path, &name, hit, expected_kind, max_tokens, alloc) {
            Ok(v) => Ok(v),
            Err((err, forget_entry, corrupt)) => {
                if forget_entry {
                    self.forget(hit.id);
                }
                if corrupt {
                    eprintln!("warning: removing corrupt prefix-cache file {}: {err}", path.display());
                    self.shared.counters.corrupt.fetch_add(1, Ordering::Relaxed);
                    let _ = fs::remove_file(&path);
                }
                Err(err)
            }
        }
    }

    fn load_path<S: PayloadSink>(
        &self,
        path: &Path,
        expected_name: &str,
        hit: &DiskHit,
        expected_kind: Option<u32>,
        max_tokens: Option<usize>,
        alloc: impl FnOnce(&SnapshotHeader) -> Option<S>,
    ) -> Result<(SnapshotHeader, S), (String, bool, bool)> {
        let lmeta = fs::symlink_metadata(path).map_err(|e| (format!("{}: {e}", path.display()), true, false))?;
        if !lmeta.file_type().is_file() || lmeta.nlink() > 1 {
            return Err(("refusing non-regular, symlinked, or hardlinked snapshot".into(), true, false));
        }
        if lmeta.len() > self.shared.cap {
            return Err((format!("snapshot size {} exceeds disk cap {}", lmeta.len(), self.shared.cap), true, true));
        }
        let mut f = open_nofollow(path).map_err(|e| (format!("{}: {e}", path.display()), true, false))?;
        let fmeta = f.metadata().map_err(|e| (format!("{}: {e}", path.display()), true, false))?;
        if !fmeta.file_type().is_file() || fmeta.nlink() > 1 {
            return Err(("refusing non-regular, symlinked, or hardlinked snapshot".into(), true, false));
        }
        if fmeta.len() > self.shared.cap {
            return Err((format!("snapshot size {} exceeds disk cap {}", fmeta.len(), self.shared.cap), true, true));
        }
        let header = read_header_from(&mut f).map_err(|e| (e, true, true))?;
        if header.fingerprint != self.shared.fingerprint {
            return Err(("fingerprint mismatch".into(), true, true));
        }
        if entry_name(&header.tokens, &header.image_keys) != expected_name {
            return Err(("snapshot filename/header mismatch".into(), true, true));
        }
        if header.header_len.saturating_add(header.payload_len) > self.shared.cap {
            return Err(("snapshot exceeds disk cap".into(), true, true));
        }
        if let Some(kind) = expected_kind {
            if header.kind != kind {
                return Err((format!("snapshot kind {} does not match expected {kind}", header.kind), true, true));
            }
        }
        if let Some(limit) = max_tokens {
            if header.tokens.len() > limit {
                return Err(("snapshot exceeds decoder context limit".into(), false, false));
            }
        }
        if header.tokens[..] != hit.tokens[..] || header.image_keys != hit.image_keys {
            return Err(("snapshot replaced concurrently".into(), true, false));
        }
        let mut sink = alloc(&header).ok_or_else(|| ("failed to allocate restore buffers".to_owned(), false, false))?;
        if sink.count() != header.buffer_lens.len() {
            return Err(("restore buffer count mismatch".into(), false, false));
        }
        let mut crc = 0u32;
        for (i, &len) in header.buffer_lens.iter().enumerate() {
            let dst = sink.bytes_mut(i);
            if dst.len() as u64 != len {
                return Err(("restore buffer length mismatch".into(), false, false));
            }
            f.read_exact(dst).map_err(|e| (format!("truncated payload: {e}"), true, true))?;
            crc = crc32c_update(crc, dst);
        }
        if crc != header.payload_crc {
            return Err(("payload checksum mismatch".into(), true, true));
        }
        // Persist LRU order across restarts directly on the verified open fd (TOCTOU-free).
        let _ = f.set_modified(SystemTime::now());
        self.shared.counters.bytes_read.fetch_add(header.header_len + header.payload_len, Ordering::Relaxed);
        Ok((header, sink))
    }

    fn forget(&self, id: u64) {
        let mut idx = lock(&self.shared.index);
        idx.entries.retain(|e| e.id != id);
    }

    /// Forget and delete an entry whose state could not be imported (counted as corrupt).
    pub fn discard(&self, hit: &DiskHit) {
        let name = {
            let mut idx = lock(&self.shared.index);
            let Some(pos) = idx.entries.iter().position(|e| e.id == hit.id) else { return };
            idx.entries.remove(pos).name
        };
        self.shared.counters.corrupt.fetch_add(1, Ordering::Relaxed);
        let _ = fs::remove_file(self.shared.dir.join(name));
    }

    /// Delete every snapshot of this model (queued writes are dropped first).
    pub fn clear(&self) -> (usize, u64) {
        {
            let mut q = lock(&self.shared.queue);
            q.jobs.clear();
            q.bytes = 0;
        }
        self.shared.idle_cv.notify_all();
        self.flush();
        let mut idx = lock(&self.shared.index);
        let mut n = 0;
        let mut bytes = 0;
        for e in idx.entries.drain(..) {
            if fs::remove_file(self.shared.dir.join(&e.name)).is_ok() {
                n += 1;
                bytes += e.bytes;
            }
        }
        // Also remove any peer-written snapshots left in this model's directory.
        if let Ok(rd) = fs::read_dir(&self.shared.dir) {
            for f in rd.flatten() {
                let p = f.path();
                if p.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&p) else { continue };
                if !meta.file_type().is_file() || meta.nlink() > 1 {
                    continue;
                }
                if fs::remove_file(&p).is_ok() {
                    n += 1;
                    bytes += meta.len();
                }
            }
        }
        (n, bytes)
    }
}

impl Drop for KvStore {
    fn drop(&mut self) {
        {
            let mut q = lock(&self.shared.queue);
            q.shutdown = true;
        }
        self.shared.queue_cv.notify_all();
        if let Some(h) = lock(&self.writer).take() {
            let _ = h.join();
        }
    }
}

fn scan_foreign(root: &Path, own: &Path) -> Vec<Foreign> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(root) else { return out };
    for sub in rd.flatten() {
        let p = sub.path();
        if p == own {
            continue;
        }
        let Ok(sm) = fs::symlink_metadata(&p) else { continue };
        if !sm.file_type().is_dir() {
            continue;
        }
        let Ok(files) = fs::read_dir(&p) else { continue };
        for f in files.flatten() {
            let fp = f.path();
            let name = f.file_name().to_string_lossy().into_owned();
            let Ok(meta) = fs::symlink_metadata(&fp) else { continue };
            if !meta.file_type().is_file() || meta.nlink() > 1 {
                continue;
            }
            if is_tmp(&name) {
                if !lock(active_tmps()).contains(&name)
                    && meta.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a >= STALE_TMP)
                {
                    let _ = fs::remove_file(&fp);
                }
                continue;
            }
            if fp.extension().and_then(|e| e.to_str()) == Some(EXTENSION) {
                out.push(Foreign { path: fp, bytes: meta.len(), mtime: mtime_ms(&meta) });
            }
        }
    }
    out
}

impl Shared {
    fn run_writer(&self) {
        loop {
            let job = {
                let mut q = lock(&self.queue);
                loop {
                    if let Some(job) = q.jobs.pop_front() {
                        q.bytes -= job.bytes;
                        q.active_bytes = job.bytes;
                        q.active = Some((job.tokens.clone(), job.image_keys.clone()));
                        q.busy = true;
                        break Some(job);
                    }
                    if q.shutdown {
                        break None;
                    }
                    q = self.queue_cv.wait(q).unwrap_or_else(|p| p.into_inner());
                }
            };
            let Some(job) = job else {
                self.idle_cv.notify_all();
                return;
            };
            if let Err(e) = self.write_job(job) {
                eprintln!("warning: prefix-cache write failed: {e}");
            }
            {
                let mut q = lock(&self.queue);
                q.active_bytes = 0;
                q.active = None;
                q.busy = false;
            }
            self.idle_cv.notify_all();
        }
    }

    fn write_job(&self, job: Job) -> Result<(), String> {
        let n = job.payload.count();
        let lens: Vec<u64> = (0..n).map(|i| job.payload.bytes(i).len() as u64).collect();
        let mut crc = 0u32;
        for i in 0..n {
            crc = crc32c_update(crc, job.payload.bytes(i));
        }
        let header = encode_header(&self.fingerprint, job.kind, job.ephemeral, &job.tokens, &job.image_keys,
            &lens, &job.meta, &self.label, crc);
        let total = (header.len() as u64).saturating_add(lens.iter().copied().fold(0u64, u64::saturating_add));
        if total > self.cap {
            return Err(format!("snapshot of {total} bytes exceeds disk cap {}", self.cap));
        }
        ensure_private_dir(&self.root, &self.dir)?;
        let name = entry_name(&job.tokens, &job.image_keys);
        let tmp_name = format!(".tmp.{}.{}", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed));
        let _tmp_guard = ActiveTmpGuard::register(tmp_name.clone());
        let tmp = self.dir.join(&tmp_name);
        let result = (|| -> std::io::Result<()> {
            let mut f = OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            f.write_all(&header)?;
            for i in 0..n {
                f.write_all(job.payload.bytes(i))?;
            }
            f.sync_all()?;
            Ok(())
        })();
        drop(job.payload);
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp);
            return Err(format!("{}: {e}", tmp.display()));
        }
        let path = self.dir.join(&name);
        if let Err(e) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("{}: {e}", path.display()));
        }
        if let Ok(d) = File::open(&self.dir) {
            let _ = d.sync_all();
        }
        self.counters.bytes_written.fetch_add(total, Ordering::Relaxed);
        self.counters.writes.fetch_add(1, Ordering::Relaxed);
        let new_id = {
            let mut idx = lock(&self.index);
            let now = idx.tick();
            idx.entries.retain(|e| e.name != name);
            // Drop ephemeral intra-prompt checkpoints superseded by this longer prefix.
            let mut superseded = Vec::new();
            idx.entries.retain(|e| {
                let keep = !(e.ephemeral
                    && e.tokens.len() < job.tokens.len()
                    && multimodal_lcp(&job.tokens, &job.image_keys, &e.tokens, &e.image_keys) == e.tokens.len());
                if !keep {
                    superseded.push(e.name.clone());
                }
                keep
            });
            for s in superseded {
                let _ = fs::remove_file(self.dir.join(s));
            }
            let id = idx.next_id;
            idx.next_id += 1;
            idx.entries.push(Entry {
                id,
                name,
                tokens: job.tokens.into(),
                image_keys: job.image_keys,
                bytes: total,
                last_used: now,
                ephemeral: job.ephemeral,
            });
            id
        };
        self.enforce_cap(Some(new_id));
        Ok(())
    }

    /// Evict least-recently-used snapshots (this model's and other models') until
    /// total bytes under the root fit the hard cap. `keep` is evicted last.
    fn enforce_cap(&self, keep: Option<u64>) {
        let mut idx = lock(&self.index);
        // Reconcile our own index against disk: drop ghosts deleted by other processes
        // or `cache clear`, refresh sizes, and discover peer-written files in `self.dir`.
        let mut known_names = HashSet::with_capacity(idx.entries.len());
        idx.entries.retain_mut(|e| {
            let p = self.dir.join(&e.name);
            let Ok(m) = fs::symlink_metadata(&p) else { return false };
            if !m.file_type().is_file() || m.nlink() > 1 {
                return false;
            }
            e.bytes = m.len();
            known_names.insert(e.name.clone());
            true
        });
        idx.foreign = scan_foreign(&self.root, &self.dir);
        if let Ok(files) = fs::read_dir(&self.dir) {
            for f in files.flatten() {
                let fp = f.path();
                let name = f.file_name().to_string_lossy().into_owned();
                if known_names.contains(&name) || fp.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&fp) else { continue };
                if !meta.file_type().is_file() || meta.nlink() > 1 {
                    continue;
                }
                idx.foreign.push(Foreign { path: fp, bytes: meta.len(), mtime: mtime_ms(&meta) });
            }
        }
        let total = |idx: &Index| {
            idx.own_bytes()
                .saturating_add(idx.foreign.iter().map(|f| f.bytes).fold(0u64, u64::saturating_add))
        };
        while total(&idx) > self.cap {
            let own = idx.entries.iter().enumerate()
                .filter(|(_, e)| Some(e.id) != keep)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, e)| (i, e.last_used));
            let foreign = idx.foreign.iter().enumerate().min_by_key(|(_, f)| f.mtime).map(|(i, f)| (i, f.mtime));
            let removed = match (own, foreign) {
                (Some((i, t)), Some((_, ft))) if t <= ft => {
                    let e = idx.entries.remove(i);
                    fs::remove_file(self.dir.join(&e.name)).is_ok()
                }
                (_, Some((j, _))) => {
                    let f = idx.foreign.remove(j);
                    fs::remove_file(&f.path).is_ok()
                }
                (Some((i, _)), None) => {
                    let e = idx.entries.remove(i);
                    fs::remove_file(self.dir.join(&e.name)).is_ok()
                }
                (None, None) => {
                    // Only `keep` remains and it alone exceeds the cap.
                    if let Some(k) = keep {
                        if let Some(i) = idx.entries.iter().position(|e| e.id == k) {
                            let e = idx.entries.remove(i);
                            if fs::remove_file(self.dir.join(&e.name)).is_ok() {
                                self.counters.evictions.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    break;
                }
            };
            if removed {
                self.counters.evictions.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Directory-level management (`inferrax cache status|clear`).
// ---------------------------------------------------------------------------

/// Per-model summary of a cache directory.
#[derive(Clone, Debug, Default)]
pub struct DirModelSummary {
    pub fingerprint_dir: String,
    pub label: String,
    pub entries: usize,
    pub bytes: u64,
    pub max_tokens: usize,
    pub newest_ms: u64,
}

/// Summarize every model's snapshots under `root` (headers only; never follows symlinks).
pub fn summarize_dir(root: &Path) -> Vec<DirModelSummary> {
    let mut out = Vec::new();
    let Ok(rm) = fs::symlink_metadata(root) else { return out };
    if !rm.file_type().is_dir() {
        return out;
    }
    let Ok(rd) = fs::read_dir(root) else { return out };
    for sub in rd.flatten() {
        let Ok(sm) = fs::symlink_metadata(sub.path()) else { continue };
        if !sm.file_type().is_dir() {
            continue;
        }
        let mut s = DirModelSummary { fingerprint_dir: sub.file_name().to_string_lossy().into_owned(), ..Default::default() };
        let Ok(files) = fs::read_dir(sub.path()) else { continue };
        for f in files.flatten() {
            let p = f.path();
            if p.extension().and_then(|e| e.to_str()) != Some(EXTENSION) {
                continue;
            }
            let Ok(meta) = fs::symlink_metadata(&p) else { continue };
            if !meta.file_type().is_file() || meta.nlink() > 1 {
                continue;
            }
            s.entries += 1;
            s.bytes += meta.len();
            s.newest_ms = s.newest_ms.max(mtime_ms(&meta));
            if let Ok(h) = read_header(&p) {
                s.max_tokens = s.max_tokens.max(h.tokens.len());
                if s.label.is_empty() {
                    s.label = h.label;
                }
            }
        }
        if s.entries > 0 {
            out.push(s);
        }
    }
    out.sort_by(|a, b| b.newest_ms.cmp(&a.newest_ms));
    out
}

/// Delete all snapshot and stale temp files under `root` (only files this cache owns).
/// Refuses to follow a symlinked root directory or delete active live-process temp files.
pub fn clear_dir(root: &Path) -> Result<(usize, u64), String> {
    if let Ok(m) = fs::symlink_metadata(root) {
        if m.file_type().is_symlink() {
            return Err(format!("refusing to clear symlinked cache directory: {}", root.display()));
        }
        if !m.file_type().is_dir() {
            return Err(format!("cache path is not a directory: {}", root.display()));
        }
    } else {
        return Ok((0, 0));
    }
    let mut n = 0;
    let mut bytes = 0;
    let Ok(rd) = fs::read_dir(root) else { return Ok((0, 0)) };
    for sub in rd.flatten() {
        let Ok(st) = fs::symlink_metadata(sub.path()) else { continue };
        if !st.file_type().is_dir() {
            continue;
        }
        let Ok(files) = fs::read_dir(sub.path()) else { continue };
        for f in files.flatten() {
            let p = f.path();
            let Ok(ft) = fs::symlink_metadata(&p) else { continue };
            if !ft.file_type().is_file() || ft.nlink() > 1 {
                continue;
            }
            let name = f.file_name().to_string_lossy().into_owned();
            let ours = p.extension().and_then(|e| e.to_str()) == Some(EXTENSION)
                || (is_tmp(&name) && stale_tmp(&name, &ft));
            if !ours {
                continue;
            }
            let len = ft.len();
            if fs::remove_file(&p).is_ok() {
                n += 1;
                bytes += len;
            }
        }
        let _ = fs::remove_dir(sub.path());
    }
    Ok((n, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32c_matches_reference_vectors() {
        assert_eq!(crc32c_sw(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_update(0, b"123456789"), 0xE306_9283);
        let big: Vec<u8> = (0..200_003u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        assert_eq!(crc32c_update(0, &big), crc32c_sw(0, &big));
        let (a, b) = big.split_at(77_777);
        assert_eq!(crc32c_update(crc32c_update(0, a), b), crc32c_sw(0, &big));
    }

    #[test]
    fn meta_reader_rejects_truncated_and_huge_lengths() {
        let mut w = MetaWriter::default();
        w.u32(7).u32s(&[1, 2, 3]).f32s(&[1.5, -2.25]);
        let mut r = MetaReader::new(&w.0);
        assert_eq!(r.u32(), Some(7));
        assert_eq!(r.u32s(), Some(vec![1, 2, 3]));
        assert_eq!(r.f32s(), Some(vec![1.5, -2.25]));
        assert!(r.is_empty());
        let mut evil = MetaWriter::default();
        evil.u64(u64::MAX);
        assert!(MetaReader::new(&evil.0).u32s().is_none());
        assert!(MetaReader::new(&evil.0).f32s().is_none());
        assert!(MetaReader::new(&w.0[..14]).u32s().is_none());
    }
}
