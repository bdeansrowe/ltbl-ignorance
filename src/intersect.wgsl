// Analytic sphere intersection — one thread per pixel.
// Reads rays from ray_buffer, writes shaded colors to color_buffer.
// Hit:  normal-as-color (n * 0.5 + 0.5)
// Miss: RTIOW sky gradient (white → sky-blue, bottom to top)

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

struct Scene {
    center: vec3<f32>,
    radius: f32,
}

struct Ray {
    origin:    vec3<f32>,
    pad0:      f32,
    direction: vec3<f32>,
    pad1:      f32,
}

@group(0) @binding(0) var<uniform>            cam:    Camera;
@group(0) @binding(1) var<uniform>            scene:  Scene;
@group(0) @binding(2) var<storage, read>      rays:   array<Ray>;
@group(0) @binding(3) var<storage, read_write> colors: array<vec4<f32>>;

// Ray-sphere intersection using the half-b form (assumes |d| == 1).
// Returns t of nearest hit in (t_min, +inf), or -1 on miss.
fn hit_sphere(o: vec3<f32>, d: vec3<f32>) -> f32 {
    let oc     = o - scene.center;
    let half_b = dot(oc, d);
    let c      = dot(oc, oc) - scene.radius * scene.radius;
    let disc   = half_b * half_b - c;
    if disc < 0.0 { return -1.0; }
    let sqrtd = sqrt(disc);
    var t = -half_b - sqrtd;          // near root
    if t < 0.001 { t = -half_b + sqrtd; } // far root
    if t < 0.001 { return -1.0; }
    return t;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = cam.img_width;
    let h = cam.img_height;
    if gid.x >= w || gid.y >= h { return; }

    let idx = gid.y * w + gid.x;
    let ray = rays[idx];

    let t = hit_sphere(ray.origin, ray.direction);

    var color: vec4<f32>;
    if t > 0.0 {
        let n = normalize(ray.origin + t * ray.direction - scene.center);
        color = vec4<f32>(n * 0.5 + 0.5, 1.0);
    } else {
        // Sky gradient: white at bottom (dir.y < 0), sky-blue at top (dir.y > 0).
        let a = 0.5 * (ray.direction.y + 1.0);
        color = vec4<f32>(mix(vec3<f32>(1.0), vec3<f32>(0.5, 0.7, 1.0), a), 1.0);
    }

    colors[idx] = color;
}