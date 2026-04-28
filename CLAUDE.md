# CLAUDE.md — ltbl

## Project Context

I'm building a WebGPU ray-traced pinball game in Rust/WASM as both a personal project
and a deliberate learning exercise in agentic development methodology using Claude Code.
The project is called "ltbl" (Let There Be Light).

## Current Technical State

- Working Rust/WASM/WebGPU scaffold that renders a single RGB triangle in the browser
- Built with: Rust, wgpu 27, winit 0.30, wasm-bindgen, wasm-pack
- Two-pass render architecture: compute pass → HDR storage texture, then tonemap blit to canvas
- Served locally via a simple HTTP server — port TBD, confirm with developer before first serve command
- Development environment: Vivaldi (Chromium 144) on ARM64 Mac M2
- Project structure: ltbl/ with src/ (lib.rs, app.rs, gpu.rs, shader.wgsl) and web/ (index.html, pkg/)

## Planned Architecture

- Wavefront path tracing (not megakernel) with separate compute kernels per stage
- Two-level BVH (TLAS/BLAS) for scene traversal
- RGB path tracing (not spectral)
- Variable per-pixel sample counts as foundational architectural decision
- HDR linear rendering throughout
- Pipeline order: path trace → temporal accumulation → denoiser → tone mapping → bloom → display
- Tonemapping: Khronos PBR Neutral
- Target: glass egg enclosure with chrome ball, refractive surfaces, emissive lights, caustics
- 8-16+ bounces for glass geometry

## Key Technical Decisions Already Made

- Compute shaders (not fragment shaders) for ray tracing
- Rc/RefCell (not Arc/Mutex) for WASM compatibility — no threading primitives available in WASM
- Async GPU init via wasm_bindgen_futures::spawn_local
- wgpu 27 API (not earlier versions)
- Canvas size read from DOM directly on WASM to avoid 0x0 initialization issue

## Dev Commands

```bash
# Full build
./build.sh

# Fast type/borrow check (use before full build)
cargo check --target wasm32-unknown-unknown

# Serve locally (after build) — confirm port with developer before running
cd web && basic-http-server --addr 127.0.0.1:PORT .

# Note: build.sh handles build + serve together
```

Browser: Vivaldi at http://localhost:PORT — confirm port with developer before first use.

## Implementation Order

1. ~~Install Claude Code~~ ✓
2. ~~Create CLAUDE.md~~ ✓ (this file)
3. Ray generation kernel — pinhole camera, rays into storage buffer, no intersection yet
4. Analytic sphere intersection — shade by normal, first ray-traced output
5. BVH scaffold — TLAS/BLAS with trivial scene
6. Material system — diffuse first, then specular, then glass BSDF
7. Full wavefront pipeline

Do not proceed to the next step until the current step produces correct, validated output.
Commit after each working step.

## Methodology Note

This project is intentionally shifting from using Claude as a pair programmer to using
Claude Code with a full agentic methodology. The goal is to build real experience with
agentic development — both for personal growth and to speak credibly about it in a
professional context (senior software engineer potentially returning to a medtech startup
considering adopting agentic development).

## Developer Background

Senior software engineer and creative technologist, 35 years experience, strong in
graphics and real-time 3D. Relatively new to Rust (learning it for this project). Not
new to GPU programming concepts. Previously used Claude as a pair programmer to get the
scaffold working, resolving numerous wgpu/winit API compatibility issues along the way.
