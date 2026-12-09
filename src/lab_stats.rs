//! Lab-only counters read by iced's `ICED_GPU_STATS`: glyph quads drawn, their area in
//! physical pixels, and atlas bytes uploaded, since the last `take`.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static GLYPHS: AtomicU64 = AtomicU64::new(0);
static GLYPH_PX: AtomicU64 = AtomicU64::new(0);
static UPLOADS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static PREPARES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn drew(glyphs: u32, px: u64) {
    GLYPHS.fetch_add(u64::from(glyphs), Relaxed);
    GLYPH_PX.fetch_add(px, Relaxed);
}

pub(crate) fn uploaded(bytes: u64) {
    UPLOADS.fetch_add(1, Relaxed);
    UPLOAD_BYTES.fetch_add(bytes, Relaxed);
}

pub(crate) fn prepared() {
    PREPARES.fetch_add(1, Relaxed);
}

/// `(glyphs, glyph_px, uploads, upload_bytes, prepares)` since the last call.
pub fn take() -> (u64, u64, u64, u64, u64) {
    (
        GLYPHS.swap(0, Relaxed),
        GLYPH_PX.swap(0, Relaxed),
        UPLOADS.swap(0, Relaxed),
        UPLOAD_BYTES.swap(0, Relaxed),
        PREPARES.swap(0, Relaxed),
    )
}
