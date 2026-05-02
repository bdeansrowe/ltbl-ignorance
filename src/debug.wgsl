// Present pass: blits the pre-shaded color_buffer to the canvas.

struct Camera {
    origin:     vec3<f32>,
    pad0:       f32,
    lower_left: vec3<f32>,
    pad1:       f32,
    horizontal: vec3<f32>,
    pad2:       f32,
    vertical:   vec3<f32>,
    pad3:       f32,
    img_width:  u32,
    img_height: u32,
    pad4:       vec2<u32>,
}

@group(0) @binding(0) var<uniform>       cam:    Camera;
@group(0) @binding(1) var<storage, read> colors: array<vec4<f32>>;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[vi], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = u32(frag_pos.x);
    let py = u32(frag_pos.y);
    return colors[py * cam.img_width + px];
}
