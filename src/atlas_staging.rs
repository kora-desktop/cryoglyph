/// A rectangle of texels, `[x0, y0, x1, y1]`, end exclusive.
pub(crate) type Rect = [u32; 4];

fn area(r: &Rect) -> u64 {
    (r[2] - r[0]) as u64 * (r[3] - r[1]) as u64
}

/// A CPU copy of one atlas texture and the rectangles written to it since the
/// last upload.
///
/// Uploading a glyph on its own costs a staging buffer and, on GLES, a
/// buffer-to-texture copy at submit, so a first frame with hundreds of new
/// glyphs spent tens of milliseconds there. Glyphs are written here instead,
/// and the dirty rectangle goes up in one `write_texture` call.
pub(crate) struct Staging {
    size: u32,
    channels: usize,
    data: Vec<u8>,
    dirty: Vec<Rect>,
}

impl Staging {
    pub(crate) fn new(size: u32, channels: usize) -> Self {
        Self {
            size,
            channels,
            data: vec![0; size as usize * size as usize * channels],
            dirty: Vec::new(),
        }
    }

    /// Bytes from one texel row to the next.
    pub(crate) fn channels(&self) -> usize {
        self.channels
    }

    pub(crate) fn stride(&self) -> usize {
        self.size as usize * self.channels
    }

    /// Copies a glyph bitmap in and marks its rectangle dirty. `bitmap` holds
    /// `height` rows of `width * channels` bytes.
    pub(crate) fn stage(&mut self, x: u32, y: u32, width: u32, height: u32, bitmap: &[u8]) {
        let stride = self.stride();
        let row_len = width as usize * self.channels;

        for row in 0..height as usize {
            let Some(src) = bitmap.get(row * row_len..(row + 1) * row_len) else {
                break;
            };
            let dst = (y as usize + row) * stride + x as usize * self.channels;
            self.data[dst..dst + row_len].copy_from_slice(src);
        }

        self.dirty.push([x, y, x + width, y + height]);
    }

    /// The bytes of `rect`: a slice that starts at its first texel and runs to
    /// the end of the copy, read with [`stride`](Self::stride) as the row pitch.
    pub(crate) fn region(&self, rect: Rect) -> &[u8] {
        &self.data[rect[1] as usize * self.stride() + rect[0] as usize * self.channels..]
    }

    /// Resizes the copy to a larger atlas. Texels keep their coordinates, and
    /// the dirty rectangles stay pending: the texture blit that grows the atlas
    /// does not carry them.
    pub(crate) fn grow(&mut self, new_size: u32) {
        let old_stride = self.stride();
        let mut data = vec![0; new_size as usize * new_size as usize * self.channels];
        let new_stride = new_size as usize * self.channels;

        for (row, src) in self.data.chunks_exact(old_stride).enumerate() {
            data[row * new_stride..row * new_stride + old_stride].copy_from_slice(src);
        }

        self.data = data;
        self.size = new_size;
    }

    /// The rectangles to upload for what was staged since the last call, and
    /// forgets them. Usually one: the bounding rectangle of everything staged.
    pub(crate) fn take_uploads(&mut self) -> Vec<Rect> {
        let mut rects = std::mem::take(&mut self.dirty);
        if rects.is_empty() {
            return rects;
        }

        let bounds = rects.iter().fold([u32::MAX, u32::MAX, 0, 0], |b, r| {
            [
                b[0].min(r[0]),
                b[1].min(r[1]),
                b[2].max(r[2]),
                b[3].max(r[3]),
            ]
        });
        let staged: u64 = rects.iter().map(area).sum();
        let bounds_bytes = area(&bounds) * self.channels as u64;

        // Scattered glyphs (holes left by eviction) would make the bounding
        // rectangle mostly unchanged texels, so split those into row bands.
        if bounds_bytes <= 256 * 1024 || area(&bounds) <= staged * 4 {
            return vec![bounds];
        }

        rects.sort_unstable_by_key(|r| r[1]);
        let mut bands = Vec::new();
        let mut band = rects[0];
        for r in &rects[1..] {
            if r[1] < band[3] {
                band = [
                    band[0].min(r[0]),
                    band[1],
                    band[2].max(r[2]),
                    band[3].max(r[3]),
                ];
            } else {
                bands.push(band);
                band = *r;
            }
        }
        bands.push(band);
        bands
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A texture the way the GPU holds it: only what was uploaded.
    struct Texture {
        size: u32,
        channels: usize,
        texels: Vec<u8>,
    }

    impl Texture {
        fn new(size: u32, channels: usize) -> Self {
            Self {
                size,
                channels,
                texels: vec![0; size as usize * size as usize * channels],
            }
        }

        /// What `Queue::write_texture` does with a rectangle of the copy.
        fn upload(&mut self, staging: &Staging, rect: Rect) {
            let region = staging.region(rect);
            for row in 0..(rect[3] - rect[1]) as usize {
                let len = (rect[2] - rect[0]) as usize * self.channels;
                let dst = (rect[1] as usize + row) * self.size as usize * self.channels
                    + rect[0] as usize * self.channels;
                self.texels[dst..dst + len]
                    .copy_from_slice(&region[row * staging.stride()..row * staging.stride() + len]);
            }
        }

        /// What the GPU blit does when the atlas grows.
        fn grow(&mut self, new_size: u32) {
            let mut grown = Texture::new(new_size, self.channels);
            let old_stride = self.size as usize * self.channels;
            let new_stride = new_size as usize * self.channels;
            for (row, src) in self.texels.chunks_exact(old_stride).enumerate() {
                grown.texels[row * new_stride..row * new_stride + old_stride].copy_from_slice(src);
            }
            *self = grown;
        }

        /// What one `write_texture` per glyph does.
        fn write_glyph(&mut self, x: u32, y: u32, w: u32, h: u32, bitmap: &[u8]) {
            let row_len = w as usize * self.channels;
            for row in 0..h as usize {
                let dst = (y as usize + row) * self.size as usize * self.channels
                    + x as usize * self.channels;
                self.texels[dst..dst + row_len]
                    .copy_from_slice(&bitmap[row * row_len..(row + 1) * row_len]);
            }
        }
    }

    /// A small deterministic generator, so the test needs no dependency.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as u32) % n
        }
    }

    /// Glyphs written over holes of earlier ones, across several flushes and
    /// atlas growths, end up as the same texture as one upload per glyph.
    fn same_texture_as_per_glyph_uploads(channels: usize, size: u32, flushes: usize) {
        let mut rng = Rng(7 + channels as u64);
        let mut size = size;
        let mut staging = Staging::new(size, channels);
        let mut batched = Texture::new(size, channels);
        let mut per_glyph = Texture::new(size, channels);

        for flush in 0..flushes {
            for _ in 0..rng.below(60) + 1 {
                let (w, h) = (rng.below(24) + 1, rng.below(24) + 1);
                let (x, y) = (rng.below(size - w + 1), rng.below(size - h + 1));
                let bitmap: Vec<u8> = (0..w * h * channels as u32)
                    .map(|_| rng.below(256) as u8)
                    .collect();
                staging.stage(x, y, w, h, &bitmap);
                per_glyph.write_glyph(x, y, w, h, &bitmap);
            }

            if flush % 3 == 2 {
                // The glyphs staged so far are not in the texture the blit copies.
                size *= 2;
                staging.grow(size);
                batched.grow(size);
                per_glyph.grow(size);
            }

            let uploads = staging.take_uploads();
            assert!(!uploads.is_empty());
            for rect in uploads {
                batched.upload(&staging, rect);
            }
            assert!(staging.take_uploads().is_empty());
            assert_eq!(batched.texels, per_glyph.texels);
        }
    }

    #[test]
    fn mask_atlas_matches_per_glyph_uploads() {
        same_texture_as_per_glyph_uploads(1, 128, 9);
    }

    #[test]
    fn color_atlas_matches_per_glyph_uploads() {
        same_texture_as_per_glyph_uploads(4, 64, 9);
    }

    #[test]
    fn a_dense_frame_is_one_upload() {
        let mut staging = Staging::new(1024, 1);
        for i in 0..300u32 {
            staging.stage((i % 40) * 20, (i / 40) * 20, 18, 18, &[1; 18 * 18]);
        }
        assert_eq!(staging.take_uploads(), vec![[0, 0, 798, 158]]);
    }

    #[test]
    fn scattered_glyphs_upload_in_row_bands() {
        let mut staging = Staging::new(2048, 4);
        staging.stage(0, 0, 8, 8, &[1; 8 * 8 * 4]);
        staging.stage(2000, 4, 8, 8, &[1; 8 * 8 * 4]);
        staging.stage(10, 1900, 8, 8, &[1; 8 * 8 * 4]);
        assert_eq!(
            staging.take_uploads(),
            vec![[0, 0, 2008, 12], [10, 1900, 18, 1908]]
        );
    }
}
