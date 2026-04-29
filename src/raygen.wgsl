// Pinhole camera ray generation — writes one Ray per pixel into the storage buffer.
// Camera convention: eye at origin, looking toward -Z, screen-space Y (y=0 is top).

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

@group(0) @binding(0) var<uniform>            cam:  Camera;
@group(0) @binding(1) var<storage, read_write> rays: array<Ray>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = cam.img_width;
    let h = cam.img_height;
    if gid.x >= w || gid.y >= h {
        return;
    }

    let u = f32(gid.x) / f32(w - 1u);
    let v = f32(gid.y) / f32(h - 1u);

    var ray: Ray;
    ray.origin    = cam.origin;
    ray.pad0      = 0.0;
    ray.direction = normalize(cam.lower_left + u * cam.horizontal + v * cam.vertical - cam.origin);
    ray.pad1      = 0.0;
    rays[gid.y * w + gid.x] = ray;
}
