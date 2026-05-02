use anyhow::{anyhow, Result};
use std::rc::Rc;
use wgpu::*;
use wgpu::util::DeviceExt;
use winit::{dpi::PhysicalSize, window::Window};

// Must match Camera struct layout in all WGSL shaders (80 bytes, align 16).
#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUniform {
    origin:     [f32; 3],
    pad0:       f32,
    lower_left: [f32; 3],
    pad1:       f32,
    horizontal: [f32; 3],
    pad2:       f32,
    vertical:   [f32; 3],
    pad3:       f32,
    img_width:  u32,
    img_height: u32,
    pad4:       [u32; 2],
}

impl CameraUniform {
    fn new(width: u32, height: u32) -> Self {
        let aspect = width as f32 / height as f32;
        let vh = 2.0 * (30.0_f32.to_radians()).tan(); // 60° vertical FOV
        let vw = aspect * vh;
        let origin = [0.0_f32, 0.0, 0.0];
        // Screen-space Y (y=0 is top): lower_left starts at top-left, vertical points down.
        let lower_left = [origin[0] - vw / 2.0, origin[1] + vh / 2.0, origin[2] - 1.0];
        let horizontal = [vw, 0.0, 0.0];
        let vertical   = [0.0, -vh, 0.0];
        Self {
            origin, pad0: 0.0,
            lower_left, pad1: 0.0,
            horizontal, pad2: 0.0,
            vertical, pad3: 0.0,
            img_width: width, img_height: height, pad4: [0, 0],
        }
    }
}

// Must match Scene struct in intersect.wgsl (16 bytes, align 16).
#[repr(C)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneUniform {
    sphere_center: [f32; 3],
    sphere_radius: f32,
}

pub struct GpuState {
    surface:            Surface<'static>,
    device:             Device,
    queue:              Queue,
    config:             SurfaceConfiguration,
    pub size:           PhysicalSize<u32>,

    camera_buffer:      Buffer,
    scene_buffer:       Buffer,
    ray_buffer:         Buffer,
    color_buffer:       Buffer,
    raygen_pipeline:    ComputePipeline,
    raygen_bg:          BindGroup,
    intersect_pipeline: ComputePipeline,
    intersect_bg:       BindGroup,
    debug_pipeline:     RenderPipeline,
    debug_bg:           BindGroup,
}

impl GpuState {
    pub async fn new(window: Rc<Window>) -> Result<Self> {
        let size = {
            #[cfg(target_arch = "wasm32")]
            {
                let canvas = web_sys::window().unwrap().document().unwrap()
                    .get_element_by_id("canvas").unwrap();
                let canvas: web_sys::HtmlCanvasElement =
                    wasm_bindgen::JsCast::dyn_into(canvas).unwrap();
                PhysicalSize::new(canvas.width(), canvas.height())
            }
            #[cfg(not(target_arch = "wasm32"))]
            { window.inner_size() }
        };

        let instance = Instance::new(&InstanceDescriptor {
            backends: Backends::BROWSER_WEBGPU,
            ..Default::default()
        });
        let surface = instance.create_surface(window)?;
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| anyhow!("No adapter: {:?}", e))?;

        let (device, queue) = adapter
            .request_device(&DeviceDescriptor {
                label: Some("Main Device"),
                required_features: Features::empty(),
                required_limits: Limits::default(),
                experimental_features: ExperimentalFeatures::default(),
                memory_hints: Default::default(),
                trace: Trace::Off,
            })
            .await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps.formats.iter()
            .find(|f| f.is_srgb()).copied()
            .unwrap_or(surface_caps.formats[0]);

        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let camera_buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Camera"),
            contents: bytemuck::bytes_of(&CameraUniform::new(size.width, size.height)),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let scene_buffer = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Scene"),
            contents: bytemuck::bytes_of(&SceneUniform {
                sphere_center: [0.0, 0.0, -2.0],
                sphere_radius: 0.5,
            }),
            usage: BufferUsages::UNIFORM,
        });

        let ray_buffer   = Self::make_ray_buffer(&device, size.width, size.height);
        let color_buffer = Self::make_color_buffer(&device, size.width, size.height);

        let raygen_pipeline    = Self::create_raygen_pipeline(&device);
        let raygen_bg          = Self::make_raygen_bg(&device, &raygen_pipeline, &camera_buffer, &ray_buffer);
        let intersect_pipeline = Self::create_intersect_pipeline(&device);
        let intersect_bg       = Self::make_intersect_bg(&device, &intersect_pipeline, &camera_buffer, &scene_buffer, &ray_buffer, &color_buffer);
        let debug_pipeline     = Self::create_debug_pipeline(&device, &config);
        let debug_bg           = Self::make_debug_bg(&device, &debug_pipeline, &camera_buffer, &color_buffer);

        log::info!("Pipelines ready — {}×{}, sphere at (0,0,-2) r=0.5", size.width, size.height);

        Ok(Self {
            surface, device, queue, config, size,
            camera_buffer, scene_buffer, ray_buffer, color_buffer,
            raygen_pipeline, raygen_bg,
            intersect_pipeline, intersect_bg,
            debug_pipeline, debug_bg,
        })
    }

    fn make_ray_buffer(device: &Device, width: u32, height: u32) -> Buffer {
        device.create_buffer(&BufferDescriptor {
            label: Some("Ray Buffer"),
            size: (width * height) as u64 * 32, // Ray = 2× vec3<f32> + pad = 32 bytes
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn make_color_buffer(device: &Device, width: u32, height: u32) -> Buffer {
        device.create_buffer(&BufferDescriptor {
            label: Some("Color Buffer"),
            size: (width * height) as u64 * 16, // vec4<f32> = 16 bytes
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    fn create_raygen_pipeline(device: &Device) -> ComputePipeline {
        let shader = device.create_shader_module(include_wgsl!("raygen.wgsl"));
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Raygen BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Raygen Layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Raygen Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn make_raygen_bg(device: &Device, pipeline: &ComputePipeline, cam_buf: &Buffer, ray_buf: &Buffer) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Raygen BG"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: ray_buf.as_entire_binding() },
            ],
        })
    }

    fn create_intersect_pipeline(device: &Device) -> ComputePipeline {
        let shader = device.create_shader_module(include_wgsl!("intersect.wgsl"));
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Intersect BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Intersect Layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Intersect Pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn make_intersect_bg(
        device: &Device, pipeline: &ComputePipeline,
        cam_buf: &Buffer, scene_buf: &Buffer, ray_buf: &Buffer, color_buf: &Buffer,
    ) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Intersect BG"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: scene_buf.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: ray_buf.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: color_buf.as_entire_binding() },
            ],
        })
    }

    fn create_debug_pipeline(device: &Device, config: &SurfaceConfiguration) -> RenderPipeline {
        let shader = device.create_shader_module(include_wgsl!("debug.wgsl"));
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Debug BGL"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Debug Layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Debug Pipeline"),
            layout: Some(&layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(ColorTargetState {
                    format: config.format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    }

    fn make_debug_bg(device: &Device, pipeline: &RenderPipeline, cam_buf: &Buffer, color_buf: &Buffer) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("Debug BG"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: cam_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: color_buf.as_entire_binding() },
            ],
        })
    }

    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);

            self.queue.write_buffer(
                &self.camera_buffer, 0,
                bytemuck::bytes_of(&CameraUniform::new(new_size.width, new_size.height)),
            );
            self.ray_buffer   = Self::make_ray_buffer(&self.device, new_size.width, new_size.height);
            self.color_buffer = Self::make_color_buffer(&self.device, new_size.width, new_size.height);
            self.raygen_bg = Self::make_raygen_bg(
                &self.device, &self.raygen_pipeline, &self.camera_buffer, &self.ray_buffer,
            );
            self.intersect_bg = Self::make_intersect_bg(
                &self.device, &self.intersect_pipeline,
                &self.camera_buffer, &self.scene_buffer, &self.ray_buffer, &self.color_buffer,
            );
            self.debug_bg = Self::make_debug_bg(
                &self.device, &self.debug_pipeline, &self.camera_buffer, &self.color_buffer,
            );
        }
    }

    pub fn reconfigure(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    pub fn render(&mut self) -> Result<(), SurfaceError> {
        let output = self.surface.get_current_texture()?;
        let view   = output.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Frame Encoder"),
        });

        // Pass 1: generate one ray per pixel → ray_buffer.
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Raygen"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.raygen_pipeline);
            pass.set_bind_group(0, &self.raygen_bg, &[]);
            pass.dispatch_workgroups(
                (self.size.width  + 7) / 8,
                (self.size.height + 7) / 8,
                1,
            );
        }

        // Pass 2: intersect rays with scene → color_buffer.
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Intersect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.intersect_pipeline);
            pass.set_bind_group(0, &self.intersect_bg, &[]);
            pass.dispatch_workgroups(
                (self.size.width  + 7) / 8,
                (self.size.height + 7) / 8,
                1,
            );
        }

        // Pass 3: blit color_buffer to canvas.
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Present"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.debug_pipeline);
            pass.set_bind_group(0, &self.debug_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        output.present();
        Ok(())
    }
}
