use crate::{GlyphToRender, Params};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingResource, BindingType, BlendState, Buffer, BufferBindingType, ColorTargetState,
    ColorWrites, DepthStencilState, Device, FilterMode, FragmentState, MultisampleState,
    PipelineCache, PipelineCompilationOptions, PipelineLayout, PipelineLayoutDescriptor,
    PrimitiveState, PrimitiveTopology, RenderPipeline, RenderPipelineDescriptor, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, TextureFormat, TextureSampleType, TextureView, TextureViewDimension,
    VertexFormat, VertexState,
};

use std::borrow::Cow;
use std::mem;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone)]
pub struct Cache(Arc<Inner>);

#[derive(Debug)]
struct Inner {
    sampler: Sampler,
    shader: ShaderModule,
    vertex_buffers: [Option<wgpu::VertexBufferLayout<'static>>; 1],
    atlas_layout: BindGroupLayout,
    uniforms_layout: BindGroupLayout,
    pipeline_layout: PipelineLayout,
    pipeline_cache: Option<PipelineCache>,
    #[allow(clippy::type_complexity)]
    cache: Mutex<
        Vec<(
            TextureFormat,
            MultisampleState,
            Option<DepthStencilState>,
            Option<RenderPipeline>,
        )>,
    >,
}

impl Cache {
    pub fn new(device: &Device) -> Self {
        Self::with_pipeline_cache(device, None)
    }

    /// Creates a cache whose pipelines are compiled through `pipeline_cache`, so a driver can reuse
    /// what an earlier launch compiled.
    pub fn with_pipeline_cache(device: &Device, pipeline_cache: Option<PipelineCache>) -> Self {
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("glyphon sampler"),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            lod_min_clamp: 0f32,
            lod_max_clamp: 0f32,
            ..Default::default()
        });

        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("glyphon shader"),
            source: shader_source(),
        });

        let vertex_buffer_layout = wgpu::VertexBufferLayout {
            array_stride: mem::size_of::<GlyphToRender>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: VertexFormat::Sint32x2,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: mem::size_of::<u32>() as u64 * 2,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: mem::size_of::<u32>() as u64 * 3,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: mem::size_of::<u32>() as u64 * 4,
                    shader_location: 3,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: mem::size_of::<u32>() as u64 * 5,
                    shader_location: 4,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32,
                    offset: mem::size_of::<u32>() as u64 * 6,
                    shader_location: 5,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: mem::size_of::<u32>() as u64 * 7,
                    shader_location: 6,
                },
                wgpu::VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: mem::size_of::<u32>() as u64 * 11,
                    shader_location: 7,
                },
            ],
        };

        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        multisampled: false,
                        view_dimension: TextureViewDimension::D2,
                        sample_type: TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        multisampled: false,
                        view_dimension: TextureViewDimension::D2,
                        sample_type: TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
            label: Some("glyphon atlas bind group layout"),
        });

        let uniforms_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(mem::size_of::<Params>() as u64),
                },
                count: None,
            }],
            label: Some("glyphon uniforms bind group layout"),
        });

        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&atlas_layout), Some(&uniforms_layout)],
            immediate_size: 0,
        });

        Self(Arc::new(Inner {
            sampler,
            shader,
            vertex_buffers: [Some(vertex_buffer_layout)],
            uniforms_layout,
            atlas_layout,
            pipeline_layout,
            pipeline_cache,
            cache: Mutex::new(Vec::new()),
        }))
    }

    pub(crate) fn create_atlas_bind_group(
        &self,
        device: &Device,
        color_atlas: &TextureView,
        mask_atlas: &TextureView,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            layout: &self.0.atlas_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(color_atlas),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(mask_atlas),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.0.sampler),
                },
            ],
            label: Some("glyphon atlas bind group"),
        })
    }

    pub(crate) fn create_uniforms_bind_group(&self, device: &Device, buffer: &Buffer) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            layout: &self.0.uniforms_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
            label: Some("glyphon uniforms bind group"),
        })
    }

    /// The text pipeline for a target, built under error scopes of its own: drawing with one the
    /// driver refused would void every command of the frame. A refused one is built again
    /// without the pipeline cache, then from the WGSL source; `None` when all are refused.
    pub(crate) fn get_or_create_pipeline(
        &self,
        device: &Device,
        format: TextureFormat,
        multisample: MultisampleState,
        depth_stencil: Option<DepthStencilState>,
    ) -> Option<RenderPipeline> {
        let Inner {
            cache,
            pipeline_cache,
            shader,
            ..
        } = self.0.deref();

        let mut cache = cache.lock().expect("Write pipeline cache");

        if let Some((.., pipeline)) = cache
            .iter()
            .find(|(fmt, ms, ds, _)| fmt == &format && ms == &multisample && ds == &depth_stencil)
        {
            return pipeline.clone();
        }

        let build = |shader: &ShaderModule, pipeline_cache: Option<&PipelineCache>| {
            refusable(device, || {
                self.build_pipeline(
                    device,
                    shader,
                    pipeline_cache,
                    format,
                    multisample,
                    depth_stencil.clone(),
                )
            })
        };
        let pipeline = build(shader, pipeline_cache.as_ref())
            .or_else(|| {
                log::warn!("the GPU refused the text pipeline, building it without the cache");
                build(shader, None)
            })
            .or_else(|| {
                log::warn!("the GPU refused the text pipeline, building it from its source");
                let wgsl = refusable(device, || {
                    device.create_shader_module(ShaderModuleDescriptor {
                        label: Some("glyphon shader from source"),
                        source: ShaderSource::Wgsl(Cow::Borrowed(SHADER_WGSL)),
                    })
                })?;
                build(&wgsl, None)
            });
        if pipeline.is_none() {
            log::error!("the GPU refused every text pipeline for {format:?}: text is left out");
        }

        cache.push((format, multisample, depth_stencil, pipeline.clone()));
        pipeline
    }

    fn build_pipeline(
        &self,
        device: &Device,
        shader: &ShaderModule,
        pipeline_cache: Option<&PipelineCache>,
        format: TextureFormat,
        multisample: MultisampleState,
        depth_stencil: Option<DepthStencilState>,
    ) -> RenderPipeline {
        let Inner {
            pipeline_layout,
            vertex_buffers,
            ..
        } = self.0.deref();

        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("glyphon pipeline"),
            layout: Some(pipeline_layout),
            vertex: VertexState {
                module: shader,
                entry_point: Some("vs_main"),
                buffers: vertex_buffers,
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BLEND),
                    write_mask: ColorWrites::default(),
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleStrip,
                ..PrimitiveState::default()
            },
            depth_stencil,
            multisample,
            multiview_mask: None,
            cache: pipeline_cache,
        })
    }
}

/// Runs `new` under error scopes of its own. `None` when the driver refused what it built.
fn refusable<T>(device: &Device, new: impl FnOnce() -> T) -> Option<T> {
    // WebGPU reports the error later, to the device's uncaptured error handler.
    if device.adapter_info().backend == wgpu::Backend::BrowserWebGpu {
        return Some(new());
    }

    let scopes = [wgpu::ErrorFilter::Validation, wgpu::ErrorFilter::Internal]
        .map(|filter| device.push_error_scope(filter));
    let built = new();
    #[cfg(all(test, not(target_arch = "wasm32")))]
    tests::provoke(device);

    let mut refused = false;
    for scope in scopes.into_iter().rev() {
        refused |= ready(scope.pop()).is_some();
    }
    (!refused).then_some(built)
}

/// The output of a future that is ready at once, as popping an error scope is on every backend
/// but WebGPU.
fn ready<T>(future: impl std::future::Future<Output = Option<T>>) -> Option<T> {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(output) => output,
        std::task::Poll::Pending => None,
    }
}

/// The module `build.rs` parsed from the WGSL, which is kept for the web.
const SHADER_WGSL: &str = include_str!("shader.wgsl");
#[cfg(not(target_arch = "wasm32"))]
const SHADER_NAGA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shader.naga"));

fn shader_source() -> ShaderSource<'static> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Ok(module) = bincode::deserialize::<naga::Module>(SHADER_NAGA) {
        return ShaderSource::Naga(Cow::Owned(module));
    }

    ShaderSource::Wgsl(Cow::Borrowed(SHADER_WGSL))
}

/// Straight alpha "over", with the alpha written as `src * (1 - dst) + dst`, which equals
/// `src + dst * (1 - src)`, so every pixel reads the one under it: RADV on RDNA 3.5 sometimes
/// drops the writes of opaque pixels next to anti-aliased ones in the same draw.
const BLEND: BlendState = BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU32, Ordering};

    thread_local! {
        static REFUSE: Cell<u32> = const { Cell::new(0) };
    }

    /// Makes the driver refuse the next builds on this thread, as many as [`REFUSE`] holds,
    /// through a real error in their scope.
    pub(super) fn provoke(device: &Device) {
        let left = REFUSE.get();
        if left > 0 {
            REFUSE.set(left - 1);
            // Mapped at creation, a size that is not a multiple of four is invalid.
            let _ = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cryoglyph refused on purpose"),
                size: 3,
                usage: wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: true,
            });
        }
    }

    /// A device, and how many errors reached it outside a scope.
    fn device() -> (Device, Arc<AtomicU32>) {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .expect("a GPU adapter");
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("a device");
        let errors = Arc::new(AtomicU32::new(0));
        let counted = errors.clone();
        device.on_uncaptured_error(Arc::new(move |_| {
            let _ = counted.fetch_add(1, Ordering::SeqCst);
        }));
        (device, errors)
    }

    fn pipeline(cache: &Cache, device: &Device, format: TextureFormat) -> Option<RenderPipeline> {
        cache.get_or_create_pipeline(device, format, MultisampleState::default(), None)
    }

    /// A refused text pipeline is built again, without the cache, then from its source.
    #[test]
    #[ignore = "draws on a GPU"]
    fn a_refused_text_pipeline_is_built_again() {
        let (device, errors) = device();
        let cache = Cache::new(&device);

        REFUSE.set(1);
        assert!(pipeline(&cache, &device, TextureFormat::Rgba8UnormSrgb).is_some());
        REFUSE.set(2);
        assert!(pipeline(&cache, &device, TextureFormat::Bgra8UnormSrgb).is_some());

        assert_eq!(REFUSE.get(), 0);
        assert_eq!(errors.load(Ordering::SeqCst), 0);
    }

    /// When every way to build it is refused, there is no pipeline to void the frame with.
    #[test]
    #[ignore = "draws on a GPU"]
    fn a_text_pipeline_refused_every_way_is_left_out() {
        let (device, errors) = device();
        let cache = Cache::new(&device);

        REFUSE.set(3);
        assert!(pipeline(&cache, &device, TextureFormat::Rgba8UnormSrgb).is_none());
        // It is not built again for every text renderer.
        REFUSE.set(1);
        assert!(pipeline(&cache, &device, TextureFormat::Rgba8UnormSrgb).is_none());
        REFUSE.set(0);

        assert_eq!(errors.load(Ordering::SeqCst), 0);
    }

    /// The built module is the one the WGSL parses into, so every renderer draws the same pixels.
    #[test]
    fn built_module_matches_the_wgsl() {
        let built: naga::Module = bincode::deserialize(SHADER_NAGA).unwrap();
        let parsed = naga::front::wgsl::parse_str(SHADER_WGSL).unwrap();

        // Spans are not serialized: they only point into the WGSL for error messages.
        assert_eq!(bincode::serialize(&built).unwrap(), SHADER_NAGA);
        assert_eq!(bincode::serialize(&parsed).unwrap(), SHADER_NAGA);
    }
}
