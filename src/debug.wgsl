// Debug pass: reads ray directions from the storage buffer and maps them to RGB.
// direction * 0.5 + 0.5 puts [-1,1] into [0,1]:
//   center pixel → (0.5, 0.5, ~0) yellowish
//   left/right edges → low/high red
//   top/bottom edges → high/low green (screen-space Y convention)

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

struct Ray {
    origin:    vec3<f32>,
    pad0:      f32,
    direction: vec3<f32>,
    pad1:      f32,
}

@group(0) @binding(0) var<uniform>       cam:  Camera;
@group(0) @binding(1) var<storage, read> rays: array<Ray>;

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
    let px  = u32(frag_pos.x);
    let py  = u32(frag_pos.y);
    let dir = rays[py * cam.img_width + px].direction;
    return vec4<f32>(dir * 0.5 + 0.5, 1.0);
}
