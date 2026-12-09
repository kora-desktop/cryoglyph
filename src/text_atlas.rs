use crate::{
    Cache, CacheKey, FontSystem, GlyphDetails, SwashCache, atlas_staging::Staging,
    text_render::ContentType,
};
use etagere::{Allocation, BucketedAtlasAllocator, size2};
use lru::LruCache;
use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;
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
    /// Glyphs dropped to make room since the stats were last taken.
    pub(crate) evictions: u64,
    /// Monotonic frame counter, bumped by `trim`. A glyph whose `last_used` equals this value has
    /// been touched since the last `trim` and is considered in use for the current frame.
    pub generation: usize,
    pub max_texture_dimension_2d: u32,
    /// CPU copy of the atlas and what was written to it since the last upload.
    staging: Staging,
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
            texture_binding_view_dimension: None,
        });

        let texture_view = texture.create_view(&TextureViewDescriptor::default());

        let glyph_cache = LruCache::unbounded_with_hasher(Hasher::default());

        Self {
            kind,
            texture,
            texture_view,
            packer,
            size,
            glyph_cache,
            evictions: 0,
            generation: 0,
            max_texture_dimension_2d,
            staging: Staging::new(size, kind.num_channels()),
        }
    }

    /// Queues a glyph bitmap for the next [`flush`](Self::flush).
    pub(crate) fn stage(&mut self, x: u32, y: u32, width: u32, height: u32, bitmap: &[u8]) {
        self.staging.stage(x, y, width, height, bitmap);
    }

    /// Uploads everything staged since the last flush, in as few
    /// `write_texture` calls as keep the copied area small: usually one.
    pub(crate) fn flush(&mut self, queue: &Queue) {
        for rect in self.staging.take_uploads() {
            crate::lab_stats::uploaded(u64::from(rect[2] - rect[0]) * u64::from(rect[3] - rect[1]) * self.staging.channels() as u64);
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
                self.staging.region(rect),
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.staging.stride() as u32),
                    rows_per_image: None,
                },
                Extent3d {
                    width: rect[2] - rect[0],
                    height: rect[3] - rect[1],
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    pub(crate) fn try_allocate(&mut self, width: usize, height: usize) -> Option<Allocation> {
        let size = size2(width as i32, height as i32);

        loop {
            let allocation = self.packer.allocate(size);

            if allocation.is_some() {
                return allocation;
            }

            // Try to free least recently used allocation
            let (_, mut value) = self.glyph_cache.peek_lru()?;

            // Find a glyph with an actual size
            while value.atlas_id.is_none() {
                // All sized glyphs are in use, cache is full
                if value.last_used == self.generation {
                    return None;
                }

                let _ = self.glyph_cache.pop_lru();

                (_, value) = self.glyph_cache.peek_lru()?;
            }

            // All sized glyphs are in use, cache is full
            if value.last_used == self.generation {
                return None;
            }

            let (_, value) = self.glyph_cache.pop_lru().unwrap();
            self.packer.deallocate(value.atlas_id.unwrap());
            self.evictions += 1;
        }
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
            texture_binding_view_dimension: None,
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

        // Glyphs staged but not yet uploaded are not in the old texture the blit
        // copied; the next flush uploads them into the new one.
        self.staging.grow(new_size);

        self.texture = new_texture;
        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.size = new_size;

        true
    }

    fn trim(&mut self) {
        // Advance the frame counter so that glyphs touched before this point are no longer
        // considered in use and become eligible for eviction.
        self.generation = self.generation.wrapping_add(1);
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

/// How a [`TextAtlas`] served the glyphs prepared since its stats were last
/// taken.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtlasStats {
    /// Glyphs already in the atlas.
    pub hits: u64,
    /// Glyphs rasterized and uploaded.
    pub misses: u64,
    /// Bytes of glyph images uploaded.
    pub uploaded_bytes: u64,
    /// Glyphs dropped to make room for others.
    pub evictions: u64,
    /// Times an atlas texture grew.
    pub grows: u64,
}

impl AtlasStats {
    /// The share of glyphs found in the atlas, from 0 to 1; 1 when none were
    /// prepared.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;

        if total == 0 {
            1.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

/// An atlas containing a cache of rasterized glyphs that can be rendered.
pub struct TextAtlas {
    cache: Cache,
    pub(crate) stats: AtlasStats,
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
            stats: AtlasStats::default(),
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

    /// How the atlas served glyphs since [`Self::take_stats`] was last called.
    pub fn stats(&self) -> AtlasStats {
        AtlasStats {
            evictions: self.stats.evictions
                + self.mask_atlas.evictions
                + self.color_atlas.evictions,
            ..self.stats
        }
    }

    /// Returns [`Self::stats`] and starts counting again.
    pub fn take_stats(&mut self) -> AtlasStats {
        let stats = self.stats();
        self.stats = AtlasStats::default();
        self.mask_atlas.evictions = 0;
        self.color_atlas.evictions = 0;
        stats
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
            self.stats.grows += 1;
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
