use crate::{Cache, CacheKey, FontSystem, GlyphDetails, SwashCache, text_render::ContentType};
use etagere::{Allocation, BucketedAtlasAllocator, size2};
use lru::LruCache;
use rustc_hash::FxHasher;
use std::{collections::HashSet, hash::BuildHasherDefault};
use wgpu::{
    BindGroup, DepthStencilState, Device, Extent3d, MultisampleState, Origin3d, Queue,
    RenderPipeline, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

type Hasher = BuildHasherDefault<FxHasher>;

#[allow(dead_code)]
pub(crate) struct InnerAtlas {
    pub kind: Kind,
    pub texture: Texture,
    pub texture_view: TextureView,
    pub packer: BucketedAtlasAllocator,
    pub size: u32,
    pub glyph_cache: LruCache<CacheKey, GlyphDetails, Hasher>,
    pub glyphs_in_use: HashSet<CacheKey, Hasher>,
    pub max_texture_dimension_2d: u32,
    /// CPU copy of the whole atlas, so a frame's new glyphs can go up in one
    /// `write_texture` call covering their dirty rectangle.
    shadow: Vec<u8>,
    /// Rectangles (`[x0, y0, x1, y1]`, end exclusive) written to `shadow` and
    /// not yet uploaded.
    dirty: Vec<[u32; 4]>,
}

impl InnerAtlas {
    fn new(device: &Device, _queue: &Queue, kind: Kind) -> Self {
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d;

        // Start the atlas large enough to hold a realistic working set without
        // LRU eviction — evicting then re-rasterizing glyphs on the render
        // thread (via swash) was a major scroll-stall source, and the original
        // 256² filled almost immediately (one screen of the thread list is
        // ~400 unique glyphs, more with CJK). The mask atlas (regular text,
        // 1 byte/px) does the heavy lifting and gets the most room; the color
        // atlas (emoji, 4 bytes/px) holds very few glyphs, so keep it small to
        // avoid wasting VRAM. Growth is now a cheap GPU blit (see `grow`), so
        // these are just sensible starting points, not hard caps.
        //   mask  1024² → ~1 MB,  ~thousands of glyphs
        //   color  512² → ~1 MB
        let initial_size = match kind {
            Kind::Mask => 1024,
            Kind::Color { .. } => 512,
        };
        let size = initial_size.min(max_texture_dimension_2d);

        let packer = BucketedAtlasAllocator::new(size2(size as i32, size as i32));

        // Create a texture to use for our atlas
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("glyphon atlas"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: kind.texture_format(),
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let texture_view = texture.create_view(&TextureViewDescriptor::default());

        let glyph_cache = LruCache::unbounded_with_hasher(Hasher::default());
        let glyphs_in_use = HashSet::with_hasher(Hasher::default());

        Self {
            kind,
            texture,
            texture_view,
            packer,
            size,
            glyph_cache,
            glyphs_in_use,
            max_texture_dimension_2d,
            shadow: vec![0; size as usize * size as usize * kind.num_channels()],
            dirty: Vec::new(),
        }
    }

    /// Copies a glyph bitmap into the CPU copy and marks its rectangle for
    /// the next [`flush`](Self::flush). `data` holds `height` rows of
    /// `width * num_channels` bytes.
    pub(crate) fn stage(&mut self, x: u32, y: u32, width: u32, height: u32, data: &[u8]) {
        let channels = self.num_channels();
        let stride = self.size as usize * channels;
        let row_len = width as usize * channels;

        for row in 0..height as usize {
            let Some(src) = data.get(row * row_len..(row + 1) * row_len) else {
                break;
            };
            let dst = (y as usize + row) * stride + x as usize * channels;
            self.shadow[dst..dst + row_len].copy_from_slice(src);
        }

        self.dirty.push([x, y, x + width, y + height]);
    }

    /// Uploads everything staged since the last flush. Usually one
    /// `write_texture` call: each call costs a staging buffer and, on GLES, a
    /// buffer-to-texture copy per row block, which dominated the first frame
    /// when every glyph went up on its own.
    pub(crate) fn flush(&mut self, queue: &Queue) {
        if self.dirty.is_empty() {
            return;
        }
        let mut rects = std::mem::take(&mut self.dirty);

        let area = |r: &[u32; 4]| (r[2] - r[0]) as u64 * (r[3] - r[1]) as u64;
        let bounds = rects.iter().fold([u32::MAX, u32::MAX, 0, 0], |b, r| {
            [
                b[0].min(r[0]),
                b[1].min(r[1]),
                b[2].max(r[2]),
                b[3].max(r[3]),
            ]
        });
        let staged: u64 = rects.iter().map(area).sum();
        let bounds_bytes = area(&bounds) * self.num_channels() as u64;

        // Scattered glyphs (holes left by eviction) would make the bounding
        // rectangle mostly unchanged texels, so split those into row bands.
        if bounds_bytes <= 256 * 1024 || area(&bounds) <= staged * 4 {
            self.upload(queue, bounds);
            return;
        }

        rects.sort_unstable_by_key(|r| r[1]);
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
                self.upload(queue, band);
                band = *r;
            }
        }
        self.upload(queue, band);
    }

    fn upload(&self, queue: &Queue, rect: [u32; 4]) {
        let channels = self.num_channels();
        let stride = self.size as usize * channels;
        let offset = rect[1] as usize * stride + rect[0] as usize * channels;

        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: rect[0],
                    y: rect[1],
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &self.shadow[offset..],
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride as u32),
                rows_per_image: None,
            },
            Extent3d {
                width: rect[2] - rect[0],
                height: rect[3] - rect[1],
                depth_or_array_layers: 1,
            },
        );
    }

    pub(crate) fn try_allocate(&mut self, width: usize, height: usize) -> Option<Allocation> {
        let size = size2(width as i32, height as i32);

        loop {
            let allocation = self.packer.allocate(size);

            if allocation.is_some() {
                return allocation;
            }

            // Try to free least recently used allocation
            let (mut key, mut value) = self.glyph_cache.peek_lru()?;

            // Find a glyph with an actual size
            while value.atlas_id.is_none() {
                // All sized glyphs are in use, cache is full
                if self.glyphs_in_use.contains(key) {
                    return None;
                }

                let _ = self.glyph_cache.pop_lru();

                (key, value) = self.glyph_cache.peek_lru()?;
            }

            // All sized glyphs are in use, cache is full
            if self.glyphs_in_use.contains(key) {
                return None;
            }

            let (_, value) = self.glyph_cache.pop_lru().unwrap();
            self.packer.deallocate(value.atlas_id.unwrap());
        }
    }

    pub fn num_channels(&self) -> usize {
        self.kind.num_channels()
    }

    pub(crate) fn grow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _font_system: &mut FontSystem,
        _cache: &mut SwashCache,
    ) -> bool {
        if self.size >= self.max_texture_dimension_2d {
            return false;
        }

        // Grow each dimension by a factor of 2. The growth factor was chosen to match the growth
        // factor of `Vec`.`
        const GROWTH_FACTOR: u32 = 2;
        let old_size = self.size;
        let new_size = (self.size * GROWTH_FACTOR).min(self.max_texture_dimension_2d);

        // `BucketedAtlasAllocator::grow` preserves the coordinates of existing
        // allocations, so every cached glyph stays at the same (x, y) in the
        // larger atlas.
        self.packer.grow(size2(new_size as i32, new_size as i32));

        // Create the new, larger atlas texture. `COPY_SRC` is added so that a
        // *future* grow can use this texture as the blit source.
        let new_texture = device.create_texture(&TextureDescriptor {
            label: Some("glyphon atlas"),
            size: Extent3d {
                width: new_size,
                height: new_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: self.kind.texture_format(),
            usage: TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_DST
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        // Preserve existing glyphs with a single GPU texture-to-texture blit
        // instead of re-rasterizing every cached glyph on the CPU (via swash)
        // and re-uploading them one by one. The old approach could stall the
        // render thread for hundreds of milliseconds on glyph-heavy / CJK
        // content — every time the atlas filled up while scrolling — which
        // manifested as severe scroll lag. The blit is a handful of µs.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("glyphon atlas grow blit"),
        });
        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &new_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            Extent3d {
                width: old_size,
                height: old_size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        // Glyphs staged but not yet uploaded are not in the old texture the
        // blit copied; the next flush uploads them from the CPU copy into the
        // new one, at the same coordinates.
        let channels = self.num_channels();
        let mut shadow = vec![0; new_size as usize * new_size as usize * channels];
        let (old_stride, new_stride) = (old_size as usize * channels, new_size as usize * channels);
        for (row, src) in self.shadow.chunks_exact(old_stride).enumerate() {
            shadow[row * new_stride..row * new_stride + old_stride].copy_from_slice(src);
        }
        self.shadow = shadow;

        self.texture = new_texture;
        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.size = new_size;

        true
    }

    fn trim(&mut self) {
        self.glyphs_in_use.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Mask,
    Color { srgb: bool },
}

impl Kind {
    fn num_channels(self) -> usize {
        match self {
            Kind::Mask => 1,
            Kind::Color { .. } => 4,
        }
    }

    fn texture_format(self) -> wgpu::TextureFormat {
        match self {
            Kind::Mask => TextureFormat::R8Unorm,
            Kind::Color { srgb } => {
                if srgb {
                    TextureFormat::Rgba8UnormSrgb
                } else {
                    TextureFormat::Rgba8Unorm
                }
            }
        }
    }
}

/// The color mode of an [`Atlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    /// Accurate color management.
    ///
    /// This mode will use a proper sRGB texture for colored glyphs. This will
    /// produce physically accurate color blending when rendering.
    Accurate,

    /// Web color management.
    ///
    /// This mode reproduces the color management strategy used in the Web and
    /// implemented by browsers.
    ///
    /// This entails storing glyphs colored using the sRGB color space in a
    /// linear RGB texture. Blending will not be physically accurate, but will
    /// produce the same results as most UI toolkits.
    ///
    /// This mode should be used to render to a linear RGB texture containing
    /// sRGB colors.
    Web,
}

/// An atlas containing a cache of rasterized glyphs that can be rendered.
pub struct TextAtlas {
    cache: Cache,
    pub(crate) bind_group: BindGroup,
    pub(crate) color_atlas: InnerAtlas,
    pub(crate) mask_atlas: InnerAtlas,
    pub(crate) format: TextureFormat,
    pub(crate) color_mode: ColorMode,
}

impl TextAtlas {
    /// Creates a new [`TextAtlas`].
    pub fn new(device: &Device, queue: &Queue, cache: &Cache, format: TextureFormat) -> Self {
        Self::with_color_mode(device, queue, cache, format, ColorMode::Accurate)
    }

    /// Creates a new [`TextAtlas`] with the given [`ColorMode`].
    pub fn with_color_mode(
        device: &Device,
        queue: &Queue,
        cache: &Cache,
        format: TextureFormat,
        color_mode: ColorMode,
    ) -> Self {
        let color_atlas = InnerAtlas::new(
            device,
            queue,
            Kind::Color {
                srgb: match color_mode {
                    ColorMode::Accurate => true,
                    ColorMode::Web => false,
                },
            },
        );
        let mask_atlas = InnerAtlas::new(device, queue, Kind::Mask);

        let bind_group = cache.create_atlas_bind_group(
            device,
            &color_atlas.texture_view,
            &mask_atlas.texture_view,
        );

        Self {
            cache: cache.clone(),
            bind_group,
            color_atlas,
            mask_atlas,
            format,
            color_mode,
        }
    }

    pub(crate) fn flush_uploads(&mut self, queue: &Queue) {
        self.mask_atlas.flush(queue);
        self.color_atlas.flush(queue);
    }

    pub fn trim(&mut self) {
        self.mask_atlas.trim();
        self.color_atlas.trim();
    }

    pub(crate) fn grow(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        font_system: &mut FontSystem,
        cache: &mut SwashCache,
        content_type: ContentType,
    ) -> bool {
        let did_grow = match content_type {
            ContentType::Mask => self.mask_atlas.grow(device, queue, font_system, cache),
            ContentType::Color => self.color_atlas.grow(device, queue, font_system, cache),
        };

        if did_grow {
            self.rebind(device);
        }

        did_grow
    }

    pub(crate) fn inner_for_content_mut(&mut self, content_type: ContentType) -> &mut InnerAtlas {
        match content_type {
            ContentType::Color => &mut self.color_atlas,
            ContentType::Mask => &mut self.mask_atlas,
        }
    }

    pub(crate) fn get_or_create_pipeline(
        &self,
        device: &Device,
        multisample: MultisampleState,
        depth_stencil: Option<DepthStencilState>,
    ) -> RenderPipeline {
        self.cache
            .get_or_create_pipeline(device, self.format, multisample, depth_stencil)
    }

    fn rebind(&mut self, device: &wgpu::Device) {
        self.bind_group = self.cache.create_atlas_bind_group(
            device,
            &self.color_atlas.texture_view,
            &self.mask_atlas.texture_view,
        );
    }
}
