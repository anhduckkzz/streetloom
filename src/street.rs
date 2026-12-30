//! Street scene with real meshes, textures and shadows. Same idea as the box benchmark: every camera is drawn by one
//! pass, and RGB, depth, semantics and instance ids all come from that pass.
use crate::{bounce, city::{Light, Scene}, eyes::{self, Eye, EyeCfg, Film, Group, Plan, Pose}, gpu::*, lens, lidar::{Lidar, Ranger, Voxels}, pack::*, scene::{self, Instance, Rng, Traffic, NEAR, ROAD, TILE}, stream::{Load, Stream, MIB}};
use ash::vk;
use bytemuck::{Pod, Zeroable};

// ---------- the city ----------
/// The first street scene (assets/street.lsp), kept as a benchmark.
pub struct Street { pub scene: Scene, pub car: u32 }
impl Street {
    pub fn new(p: &Pack, side: usize, trees: bool, seed: u64) -> R<Street> {
        let m = |n: &str| p.mesh(n);
        let (asphalt, walk, grass, roof, plaster, brick, kerb, line) = (m("box_asphalt_02")?, m("box_concrete_pavement")?, m("box_leafy_grass")?, m("box_bitumen")?, m("box_concrete_wall_008")?, m("box_brown_brick_02")?, m("box_kerb")?, m("box_paint_line")?);
        let apt_g = [m("apt_g_window")?, m("apt_g_double")?, m("apt_g_window")?, m("apt_g_door")?]; let apt = [m("apt_large")?, m("apt_double")?, m("apt_small")?, m("apt_plain")?];
        let fac_g = [m("fac_g_window")?, m("fac_g_double")?, m("fac_g_window")?, m("fac_g_door")?]; let fac = [m("fac_large")?, m("fac_double")?, m("fac_medium")?, m("fac_large")?];
        let (apt_wall, apt_crown, apt_pier, fac_wall, fac_crown, fac_pier) = (m("apt_wall")?, m("apt_crown")?, m("apt_pier")?, m("fac_wall")?, m("fac_crown")?, m("fac_pier")?);
        let (lamp, hydrant, trash, util1, util2, bag, bench, manhole, aircon, tree, covered, car, barrier) = (m("lamp")?, m("hydrant")?, m("trash_can")?, m("utility_1")?, m("utility_2")?, m("trashbag")?, m("bench")?, m("manhole")?, m("aircon")?, m("tree")?, m("covered_car")?, m("sedan")?, m("barrier")?);
        let (mut v, mut obj) = (vec![], 1u32);
        let q = std::f64::consts::FRAC_PI_2;
        for ty in 0..side { for tx in 0..side {
            let mut r = Rng::new(seed ^ ((tx as u64) << 32 | ty as u64).wrapping_mul(0xD6E8FEB86659FD93));
            let (ox, oy) = (tx as f64 * TILE, ty as f64 * TILE);
            let mut id = || { let o = obj; obj += 1; o };
            let bx = |c: [f64; 3], z0: f64, s: [f64; 3], mesh: u32, seed: u32, o: u32| { let mut i = scene::make_box([ox + c[0], oy + c[1], z0 + s[2] * 0.5], s, 0.0, scene::Mat::Road, o); (i.mesh, i.material) = (mesh, seed); i };
            let mut flat = |x: f64, y: f64, z0: f64, s: [f64; 3], mesh: u32, o: u32| v.push(bx([x, y, 0.0], z0, s, mesh, o, o));
            // Ground, markings, kerbs. Tops: road 0, markings 0.005, pavement 0.15.
            let (b0, b1) = (ROAD, TILE); let mid = (b0 + b1) * 0.5; let len = b1 - b0;
            flat(TILE / 2.0, ROAD / 2.0, -0.5, [TILE, ROAD, 0.5], asphalt, id()); flat(ROAD / 2.0, mid, -0.5, [ROAD, len, 0.5], asphalt, id());
            flat(mid, mid, -0.4, [len - 7.2, len - 7.2, 0.52], grass, id());
            for (x, y, s) in [(mid, b0 + 1.9, [len, 3.4, 0.55]), (mid, b1 - 1.9, [len, 3.4, 0.55]), (b0 + 1.9, mid, [3.4, len - 7.2, 0.55]), (b1 - 1.9, mid, [3.4, len - 7.2, 0.55])] { flat(x, y, -0.4, s, walk, id()) }
            let k = id(); for (x, y, s) in [(mid, b0 + 0.1, [len, 0.2, 0.57]), (mid, b1 - 0.1, [len, 0.2, 0.57]), (b0 + 0.1, mid, [0.2, len - 0.4, 0.57]), (b1 - 0.1, mid, [0.2, len - 0.4, 0.57])] { flat(x, y, -0.4, s, kerb, k) }
            for k in 0..13 { let a = ROAD + 8.0 + k as f64 * 8.0; if a > TILE - 6.0 { break }
                for l in [2.0, 5.5, 8.9, 9.1, 12.5, 16.0] { let n = if (l - 9.0f64).abs() < 0.2 { 8.0 } else { 3.0 }; let o = id(); flat(a, l, -0.02, [n, 0.12, 0.025], line, o); flat(l, a, -0.02, [0.12, n, 0.025], line, o); } }
            for s in [ROAD + 2.4, TILE - 2.4] { let o = id(); for k in 0..14 { let a = 1.3 + k as f64 * 1.18; flat(s, a, -0.02, [3.0, 0.5, 0.025], line, o); flat(a, s, -0.02, [0.5, 3.0, 0.025], line, o); } }
            // Four street walls of 3 m facade modules, split into buildings.
            for sd in 0..4 {
                let (inner, n) = (b0 + 3.6, 34usize); let margin = (len - 7.2 - n as f64 * 3.0) / 2.0;
                // Along the wall `a`, into the block `d`; the module front looks towards the street.
                let at = |a: f64, d: f64| match sd { 0 => (inner + a, inner + d), 1 => (b1 - 3.6 - d, inner + a), 2 => (b1 - 3.6 - a, b1 - 3.6 - d), _ => (inner + d, b1 - 3.6 - a) };
                let yaw = sd as f64 * q; let mut k = 0;
                while k < n {
                    let mut w = 4 + r.below(5); if n - k < w + 4 { w = n - k }
                    let (o, brickish, floors) = (id(), r.f() < 0.4, if r.f() < 0.15 { 9 + r.below(3) } else { 4 + r.below(4) }); let (door, ac, base) = (r.below(w), r.f() < 0.4, 0.12);
                    let (g, u, wall, crown, pier) = if brickish { (fac_g, fac, fac_wall, fac_crown, fac_pier) } else { (apt_g, apt, apt_wall, apt_crown, apt_pier) }; let (gk, uk) = (r.below(3), r.below(4));
                    let mut put = |a: f64, d: f64, z: f64, y: f64, mesh: u32| { let (x, yy) = at(margin + a, d); let mut i = scene::place([ox + x, oy + yy, z], 1.0, yaw + y, mesh, o); i.material = o; v.push(i) };
                    for c in 0..w { let a = (k + c) as f64 * 3.0 + 3.0;
                        for f in 0..floors { let z = base + f as f64 * 3.0;
                            let mesh = if f == 0 { if c == door { g[3] } else { g[gk] } } else if (c == 0 || c == w - 1) && w > 5 { wall } else { u[(uk + (c % 3 == 1) as usize) % 4] }; put(a, 0.0, z, 0.0, mesh);
                            if ac && f > 0 && mesh != wall && r.f() < 0.25 { put(a - 0.45, -0.2, z + 0.35, 0.0, aircon) }
                            if c == 0 { put(a - 3.0 + 0.16, 0.0, z, 0.0, pier) } if c == w - 1 { put(a - 0.16, 0.0, z, 0.0, pier) } }
                        put(a, 0.0, base + floors as f64 * 3.0, 0.0, crown); }
                    // The body behind the facade: visible where a neighbour is lower.
                    let (h, wide, deep) = (floors as f64 * 3.0 + if brickish { 0.25 } else { 0.6 }, w as f64 * 3.0, 12.0); let (cx, cy) = at(margin + k as f64 * 3.0 + wide / 2.0, 0.3 + deep / 2.0); let (sx, sy) = if sd % 2 == 0 { (wide - 0.04, deep) } else { (deep, wide - 0.04) };
                    v.push(bx([cx, cy, 0.0], base - 0.3, [sx, sy, h + 0.3], if brickish { brick } else { plaster }, o, o)); v.push(bx([cx, cy, 0.0], base + h, [sx - 0.5, sy - 0.5, 0.06], roof, o, o));
                    if r.f() < 0.6 { let (cx, cy) = at(margin + k as f64 * 3.0 + wide * r.range(0.3, 0.7), 6.0); v.push(bx([cx, cy, 0.0], base + h, [3.4, 3.0, 2.5], plaster, o, o)) }
                    k += w;
                }
                // Pavement furniture and parked cars.
                let kerbside = |a: f64, d: f64| at(a - 3.6, d - 3.6); let z = 0.15;
                let mut prop = |a: f64, d: f64, z: f64, s: f64, y: f64, mesh: u32, o: u32| { let (x, yy) = kerbside(a, d); v.push(scene::place([ox + x, oy + yy, z], s, yaw + y, mesh, o)) };
                if trees { for t in 0..10 { let a = 8.0 + t as f64 * 10.4 + r.range(-0.6, 0.6); prop(a, 0.95, z - 0.05, r.range(0.72, 1.0), r.range(0.0, 6.2), tree, id()) } }
                for t in 0..7 { prop(5.0 + t as f64 * 16.0, 0.6, z, 1.35, 0.0, lamp, id()) }
                for (mesh, n) in [(trash, 2), (util1, 1), (util2, 1), (hydrant, 1), (bench, 2), (bag, 2)] { for _ in 0..n { let (a, wallside) = (r.range(6.0, 102.0), mesh != hydrant && mesh != trash); prop(a, if wallside { 3.05 } else { 0.55 }, z, 1.0, 0.0, mesh, id()) } }
                for t in 0..14 { let a = 9.0 + t as f64 * 6.6; if r.f() > 0.62 { continue } let o = id(); let flip = if r.f() < 0.5 { std::f64::consts::PI } else { 0.0 };
                    if r.f() < 0.12 { prop(a, -1.05, 0.0, 1.0, q + flip, covered, o) } else { prop(a, -1.05, 0.0, 1.0, flip, car, o) } }
                prop(r.range(20.0, 90.0), -4.6, -0.02, 1.0, 0.0, manhole, id());
                if r.f() < 0.15 { let a = r.range(20.0, 80.0); for t in 0..4 { prop(a + t as f64 * 1.7, -2.4, 0.0, 1.0, 0.0, barrier, id()) } }
            }
        } }
        Ok(Street { scene: Scene { instances: v, side, objects: obj, ..Default::default() }, car })
    }
}

// ---------- GPU structures (shaders/street/common.glsl) ----------
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct View { pub v: scene::View, pub ext: [f32; 4], pub ext2: [f32; 4] }
/// What one world looks like: sky preset, wetness and rain in [0, 1], fog density per metre, artificial light in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Weather { pub sky: u32, pub wet: f32, pub rain: f32, pub fog: f32, pub night: f32, /** How much of the paint on the road is gone, in [0, 1]. It is no weather, but belongs to a world just the same. */ pub worn: f32 }
impl Weather {
    pub const NAMES: [&'static str; 10] = ["clear", "morning", "cloudy", "sunset", "mist", "night", "rain", "night_rain", "after_rain", "storm"];
    /// Which preset this is, if one.
    pub fn name(&self) -> Option<usize> { (0..Weather::NAMES.len()).find(|i| Weather::preset(*i) == *self) }
    pub fn preset(i: usize) -> Weather { let w = |sky, wet, rain, fog, night| Weather { sky, wet, rain, fog, night, worn: 0.0 }; [w(0, 0.0, 0.0, 0.0, 0.0), w(1, 0.0, 0.0, 0.0003, 0.0), w(2, 0.0, 0.0, 0.0006, 0.0), w(3, 0.0, 0.0, 0.0008, 0.35), w(4, 0.15, 0.0, 0.011, 0.2), w(5, 0.0, 0.0, 0.0004, 1.0), w(2, 0.85, 0.6, 0.003, 0.0), w(5, 1.0, 0.7, 0.003, 1.0), w(1, 0.9, 0.0, 0.0006, 0.0), w(2, 1.0, 1.0, 0.009, 0.25)][i % 10] }
}
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Globals {
    instances: u64, meshes: u64, meshlets: u64, vertices: u64, tris: u64, materials: u64, views: u64, env: u64,
    groups: u64, inst_offsets: u64, inst: u64, lod_first: u64, cl_offsets: u64, masks_o: u64, masks_m: u64, cl_counts: u64, blocks: u64, args: u64, draw: u64, clusters: u64,
    o_rgb: u64, o_depth: u64, o_sem: u64, need: u64, o_inst: u64, decals: u64, lights: u64, moving: u64, cells: u64, items: u64,
    statics: u32, dyn_per_world: u32, views_cam: u32, cols: u32, view_w: u32, view_h: u32, cap_inst: u32, cap_cl: u32,
    atlas: [f32; 2], near: f32, small_px: f32, lod_px: f32, ss: u32, shadow_views: u32, sky_tex: u32, shadow_half: [f32; 4], shadow_res: f32, exposure: f32, features: u32, cams: u32, side: u32, n_moving: u32, shadow_atlas: [f32; 2], tex_dims: u64, n_tex: u32, cap_vis: u32, solids: u64, hzb: u64, rays: u64, before: u64,
    eyes: u64, meters: u64, boxes: u64, labels: u64, film: u64, o_normal: u64, o_flow: u64, o_event: u64, n_labels: u32, posts: u32, glow: u64, bounce: u64, optics: u64, photo: u64, passes: u32, pad: u32,
}
/// One copy per group of views, this far apart.
const GLOBALS: u64 = 512;
const _: () = assert!(size_of::<View>() == 256 && size_of::<Globals>() == 512);
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] struct Pc { g: u64, a: u32, b: u32, c: u32, d: u32 }

#[derive(Clone)]
pub struct Cfg { pub worlds: u32, pub cams: u32, pub w: u32, pub h: u32, pub ss: u32, pub actors: usize, pub far: f32, pub small_px: f32, pub lod_px: f32, pub shadows: bool, pub shadow_res: u32, pub ao: bool, /** Light thrown back by streets and walls, and sky hidden by buildings. */ pub bounce: bool, pub hide_ego: bool, pub export: bool,
    /// Texture pool in MiB, a limit for all GPU memory in MiB (0: none), and whether to load every texture in full instead of streaming.
    pub pool_mib: u32, pub vram_mib: u32, pub full_textures: bool,
    /// Skip what is wholly behind solid building bodies. The images are the same either way.
    pub occlusion: bool,
    /// Sun shadows by ray tracing instead of shadow maps. Needs `add_lidar`.
    pub sun_rays: bool,
    /// Rays also find what darkens a corner, what paint, glass and puddles mirror, and what stands before a lamp. Needs `sun_rays`.
    pub traced: bool,
    /// So many passes of ray tracing make one picture, slowly but as light really spreads; 0 for the quick way. Needs `sun_rays`.
    pub photo: u32,
    /// Images wanted, one bit each: rgb, depth, semantic, instance, normal, flow, events, boxes. The others take no memory. None: no camera is drawn at all. Flow needs `motion`.
    pub outputs: u32,
    /// The cameras of each world. Empty: `cams` plain ones of `w` x `h`.
    pub eyes: Vec<EyeCfg>,
    /// How many posts with two traffic lights each world shows, in its last slots, and how many the map has.
    pub posts: [u32; 2],
    /// Static instances that get boxes.
    pub marked: Vec<u32>,
    /// Most clusters drawn at once, 0 for the default. When a batch of views has more it is split.
    pub list: u32,
    /// Something needs to know where the actors were one step ago.
    pub motion: bool,
    /// Also keeps a complete copy of all textures; `complete` picks which one a frame is drawn with. For tests.
    pub reference: bool }
/// Summed over the batches of cameras. "upload" runs from the end of occlusion or LiDAR to the start of shading: texture copies plus any time the GPU waits for the CPU.
pub const PASSES: [&str; 10] = ["shadow_cull", "shadow_draw", "cull", "draw", "need", "ao", "lidar", "upload", "shade", "copy"];
/// `need_mib`: texture levels the frame read. `wait_ms`: CPU waiting for that list, `stream_ms`: CPU loading what was missing.
#[derive(Clone, Copy, Default)] pub struct Stats { pub ms: [f64; PASSES.len()], pub gpu: f64, pub need_mib: f64, pub load: Load, pub wait_ms: f64, pub stream_ms: f64, pub instances: u32, pub clusters: u32, pub shadow_clusters: u32,
    /// Batches drawn for cameras and for shadows, and how full the fullest was: instances, clusters tested, clusters drawn.
    pub batches: [u32; 2], pub fullest: [u32; 3] }
/// Room for one batch: visible instances, clusters to test, clusters to draw.
const CAP: [u32; 3] = [160_000, 3_000_000, 640_000];
/// Samples in the shared camera atlas, unless a single camera has more.
const ATLAS: u64 = 2560 * 1440;
const CASCADE: [f32; 4] = [11.0, 34.0, 110.0, 360.0];
/// Moving lights per world.
pub const MOVING: usize = 12;
/// Draws are split into chunks of 65536 mesh tasks: llvmpipe silently drops a draw whose output passes 4 GB.
const CHUNKS: u32 = 32;
const DRAW: u64 = 16 + 2 * CHUNKS as u64 * 12;
/// What is read back per batch: the counts, then the head of the draw arguments.
const ARGS: u64 = 96;
const MARKS: usize = 1024;
const LIGHT_DEPTH: f64 = 900.0;

/// Work buffers of a cull run, with room for `caps`. They grow when a single view needs more.
struct Lists { caps: [u32; 3], bufs: Vec<Buf> }
impl Lists {
    fn new(g: &Gpu, caps: [u32; 3], groups: u64) -> R<Lists> {
        let ([inst, _, vis], ncg) = (caps.map(|c| c as u64), caps[1].div_ceil(128) as u64); let mut l = Lists { caps, bufs: vec![] };
        for s in [groups * 32, groups * 4, inst * 8, inst * 4, inst * 4, ncg * 16, ncg * 16, ncg * 8, groups.max(inst).max(ncg * 2) / 256 * 4 + 64, vis * 8] { match g.buffer(s, vk::BufferUsageFlags::STORAGE_BUFFER, &[vk::MemoryPropertyFlags::DEVICE_LOCAL]) { Ok(b) => l.bufs.push(b), Err(e) => { l.free(g); return Err(e) } } } Ok(l)
    }
    fn free(&mut self, g: &Gpu) { for b in self.bufs.drain(..) { g.free(&b) } }
    fn point(&self, gl: &mut Globals) { let a = |i: usize| self.bufs[i].addr; (gl.groups, gl.inst_offsets, gl.inst, gl.lod_first, gl.cl_offsets, gl.masks_o, gl.masks_m, gl.cl_counts, gl.blocks, gl.clusters) = (a(0), a(1), a(2), a(3), a(4), a(5), a(6), a(7), a(8), a(9)); [gl.cap_inst, gl.cap_cl, gl.cap_vis] = self.caps }
}

pub struct Renderer<'g> {
    g: &'g Gpu, pub cfg: Cfg, pub cols: u32, pub atlas: [u32; 2], statics: u32, suns: Vec<([f64; 3], bool)>, shadow_atlas: [u32; 2], sunny: std::cell::Cell<bool>, night: std::cell::Cell<bool>, moving: usize, nviews: u32, nshadow: u32, groups_per_view: u32, /** Views per batch for cameras and shadows (lowered when a list overflows). */ batch: [std::cell::Cell<u32>; 2], lists: std::cell::RefCell<Lists>, shared: Globals, groups: u64, pub plan: Plan, /** Which copy of the globals the shaders read. */ group: std::cell::Cell<usize>, extra: [usize; 2], eyes: usize, lens_at: Vec<u64>, pub labels: usize, nsolid: u32, /** Whether to skip hidden things, for tests. */ pub occlude: std::cell::Cell<bool>, /** Which effects of the lens to draw, of those the cameras have: blur, flare, drops. */ pub optics: std::cell::Cell<[bool; 3]>, /** For tests: everything in the shade. */ pub no_sun: std::cell::Cell<bool>, /** Draw the ego too, although `hide_ego` is set. */ pub show_ego: std::cell::Cell<bool>,
    bufs: Vec<Buf>, instances: usize, views: usize, before: usize, globals: usize, args: usize, draw: usize, stage: Buf, pub out: [Buf; 8], read: [Buf; 8], read_args: Buf,
    stream: std::cell::RefCell<Stream>, targets: Vec<Img>, /** The shadow map, made when the sun first shines and dropped after a long time without it. */ sun_map: std::cell::Cell<Option<Img>>, dark: std::cell::Cell<u32>, sampler: vk::Sampler, dsl: vk::DescriptorSetLayout, dpool: vk::DescriptorPool, sets: Vec<vk::DescriptorSet>, whole: Option<std::cell::RefCell<Stream>>, pub complete: std::cell::Cell<bool>, pl: vk::PipelineLayout, pipes: Vec<vk::Pipeline>,
    cb: std::cell::Cell<vk::CommandBuffer>, cbs: [vk::CommandBuffer; 4], fence: vk::Fence, seen: vk::Fence, qp: vk::QueryPool, pub lidar: Option<Lidar>, need: usize, read_need: Buf, textures: usize, skies: Vec<usize>, marks: std::cell::RefCell<Vec<usize>>,
}
// Pipeline indices.
const CULL: usize = 0; const EMIT: usize = 4; const LOD: usize = 5; const CLC: usize = 6; const CLE: usize = 7; const AO: usize = 8; const SHADE: usize = 9; const NEED: usize = 10; const OPAQUE: usize = 11; const SOPAQUE: usize = 13; // each followed by its alpha-tested twin
const SOLID: usize = 15; const SSOLID: usize = 16; const HZB: usize = 17; const NEED_LENS: usize = 18; const SHADE_LENS: usize = 19; const METER: usize = 20; const METER_LENS: usize = 21; const EXPOSE: usize = 22; const GLOW: usize = 23; const OPTICS: usize = 27; const CALM: usize = 31; const DEVELOP: usize = 32; const JPEG: usize = 36; const ROLL: usize = 37;
const HZB_LEVELS: u32 = 8;
macro_rules! spv { ($n:literal) => { include_bytes!(concat!("../shaders/street/", $n, ".spv")) } }

impl<'g> Renderer<'g> {
    pub fn new(g: &'g Gpu, mut cfg: Cfg, pack: &Pack, city: &Scene) -> R<Self> { unsafe {
        if cfg.outputs & 65 == 0 { (cfg.shadows, cfg.ao, cfg.bounce, cfg.photo) = (false, false, false, 0) } if cfg.photo > 0 { cfg.ao = false } let draws = cfg.outputs & 255 != 0; // light only matters for colour and events
        if cfg.eyes.is_empty() { cfg.eyes = vec![EyeCfg { w: cfg.w, h: cfg.h, lens: None, film: Film::default() }; cfg.cams as usize] } cfg.cams = cfg.eyes.len() as u32;
        if cfg.outputs & 1 != 0 { for e in &cfg.eyes { if e.film.blur > 0.0 || e.film.roll > 0.0 { cfg.outputs |= 34; cfg.motion = true } if e.film.flare > 0.0 { cfg.outputs |= 2 } } } // these effects need depth and motion
        use vk::{BufferUsageFlags as U, MemoryPropertyFlags as M};
        let d = &g.dev;
        let mapped = cfg.shadows && !cfg.sun_rays; let nshadow = if mapped { 4 * cfg.worlds } else { 0 }; let sc = (cfg.worlds as f64).sqrt().ceil() as u32; let shadow_atlas = if mapped { [sc * 2 * cfg.shadow_res, cfg.worlds.div_ceil(sc) * 2 * cfg.shadow_res] } else { [4, 4] };
        let limit = g.inst.get_physical_device_properties(g.pd).limits.max_image_dimension2_d; let plan = Plan::new(cfg.worlds, &cfg.eyes, cfg.ss, ATLAS, limit)?; let (n, atlas, cols, block) = (plan.slots.len() as u32, plan.atlas, plan.groups[0].cols, plan.groups.iter().map(|g| g.block).max().unwrap()); let ncam = (cfg.worlds * cfg.cams) as u64;
        if atlas.iter().chain(&shadow_atlas).any(|a| *a > limit) { return Err(format!("image atlas {atlas:?} or shadow atlas {shadow_atlas:?} exceeds {limit} px").into()) }
        let (statics, dpw) = (city.instances.len() as u32, cfg.actors as u32); let dynamic = (cfg.worlds * dpw) as u64;
        let gv = statics.div_ceil(128) + dpw.div_ceil(128); let nv = block.max(nshadow) as u64; let caps = if draws { [CAP[0], CAP[1], if cfg.list > 0 { cfg.list } else { CAP[2] }] } else { [256; 3] }; 
        let (local, host) = ([M::DEVICE_LOCAL], [M::HOST_VISIBLE | M::HOST_COHERENT]); let cached = [M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, M::HOST_VISIBLE | M::HOST_COHERENT];
        let st = U::STORAGE_BUFFER | U::TRANSFER_DST;
        let mut bufs: Vec<Buf> = vec![]; let mut add = |size: u64, u| -> R<usize> { bufs.push(g.buffer(size, u, &local)?); Ok(bufs.len() - 1) };
        let instances = add((statics as u64 + dynamic) * 64, st)?;
        let (lets, words) = if draws { clusters(pack) } else { Default::default() }; let slim: Vec<u8> = if draws { pack.section(2).chunks_exact(16).flat_map(|v| v[..8].iter().copied()).collect() } else { vec![] };
        let parts: Vec<usize> = [0, 1, 2, 3, 4, 6].iter().map(|s| add(if !draws && (1..4).contains(s) { 0 } else if *s == 2 { slim.len() as u64 } else if *s == 3 { words.len() as u64 * 4 } else { pack.section(*s).len() as u64 }, st)).collect::<R<_>>()?;
        let views = add((n + nshadow) as u64 * 256, st)?; let globals = add(plan.groups.len() as u64 * GLOBALS, st)?;
        let ind = st | U::INDIRECT_BUFFER | U::TRANSFER_SRC; let args = add(64, ind)?; let draw = add(DRAW, ind)?;
        let sky: Vec<Option<[f64; 3]>> = bytemuck::cast_slice::<u8, f32>(pack.section(6)).chunks_exact(44).map(|e| (e[5] > 0.03).then(|| [e[0] as f64, e[1] as f64, e[2] as f64])).collect(); let nsun = sky.iter().flatten().count(); let field = (cfg.bounce && nsun <= bounce::SUNS).then(|| bounce::Field::new(pack, city)); let light = match &field { Some(f) => f.sizes(nsun).map(|n| add(n, st)).into_iter().collect::<R<Vec<_>>>()?, None => vec![] };
        let moving = add(cfg.worlds as u64 * MOVING as u64 * 48, st)?; let before = add(if cfg.motion { dynamic * 48 } else { 0 }, st)?;
        let solid_list = solid_boxes(pack, city); let nsolid = if cfg.occlusion && draws { solid_list.len() as u32 } else { 0 }; let solids = add(solid_list.len() as u64 * 4, st)?;
        let n_labels = dpw + cfg.marked.len() as u32 + cfg.posts[0]; let boxed = cfg.outputs & 128 != 0; let tables = plan.tables(); let px = plan.px * cfg.worlds as u64;
        let eyes = add(n as u64 * 272, st)?; let meters = add(if cfg.eyes.iter().any(|e| e.film.auto) { ncam * 260 } else { 0 }, st)?; let glow = add(if cfg.outputs & 1 != 0 { plan.groups.iter().filter(|q| !q.lens).map(|q| q.block as u64 * q.w.div_ceil(8) as u64 * q.h.div_ceil(8) as u64 * 16).max().unwrap_or(0) } else { 0 }, st)?; let film = add(if cfg.outputs & 64 != 0 { px * 8 } else { 0 }, st)?; let shot = if cfg.outputs & 1 != 0 { cfg.eyes.iter().filter(|e| e.film.optics()).map(|e| (e.w as u64 * e.h as u64 * 2 + e.w.div_ceil(32) as u64 * e.h.div_ceil(32) as u64) * 4).max().unwrap_or(0) } else { 0 }; let optics = add(shot, st)?; let lens_tables = add(tables.len() as u64 * 4, st)?; let labels = add(if boxed { statics as u64 * 4 } else { 0 }, st)?; let sums = add(if cfg.photo > 0 { plan.groups.iter().map(|q| q.block as u64 * q.most[0].max(q.w) as u64 * q.most[1].max(q.h) as u64 * 256).max().unwrap_or(0) } else { 0 }, st)?;
        let lens_at = { let mut k = 0; plan.lenses.iter().map(|l| if l.is_some() { k += 1; bufs_addr(&bufs, lens_tables) + (k - 1) * eyes::TABLE as u64 * 4 } else { 0 }).collect::<Vec<_>>() }; let mut add = |size: u64, u| -> R<usize> { bufs.push(g.buffer(size, u, &local)?); Ok(bufs.len() - 1) };
        let hzb = add(if nsolid > 0 { hzb_size(atlas).max(hzb_size(shadow_atlas)) } else { 0 }, st)?;
        let (cells, items) = grid(city); let extra: Vec<(usize, &[u8])> = [bytemuck::cast_slice(&city.decals), bytemuck::cast_slice(&city.lights), bytemuck::cast_slice(&cells), bytemuck::cast_slice(&items)].into_iter().map(|b: &[u8]| Ok((add(b.len() as u64, st)?, b))).collect::<R<_>>()?;
        let dims: Vec<u32> = pack.textures.iter().map(|t| t.w | t.h << 16).collect(); let need = add(dims.len() as u64 * 4, st | U::TRANSFER_SRC)?; let tex_dims = add(dims.len() as u64 * 4, st)?; let read_need = g.buffer(dims.len() as u64 * 4, U::TRANSFER_DST, &cached)?;
        let stage = g.buffer(dynamic * 64 + (n + nshadow) as u64 * 256 + cfg.worlds as u64 * MOVING as u64 * 48 + n as u64 * 272 + if cfg.motion { dynamic * 48 } else { 0 }, U::TRANSFER_SRC, &host)?;
        let mut sizes = [px * 3, px * 4, px, px * 4, px * 3, px * 8, px * 4, ncam * n_labels as u64 * 20]; for (k, s) in sizes.iter_mut().enumerate() { if cfg.outputs >> k & 1 == 0 { *s = 0 } }
        let mk = |u, w: &[M]| -> R<[Buf; 8]> { Ok(sizes.iter().map(|s| g.buffer(*s, u, w)).collect::<R<Vec<_>>>()?.try_into().map_err(|_| "outputs")?) };
        let out: [Buf; 8] = if cfg.export { sizes.iter().map(|s| g.buffer_shared(*s, U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST)).collect::<R<Vec<_>>>()?.try_into().map_err(|_| "outputs")? } else { mk(U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST, &local)? };
        let (out, read) = (out, mk(U::TRANSFER_DST, &cached)?); let read_args = g.buffer((n + nshadow) as u64 * ARGS, U::TRANSFER_DST, &cached)?;
        let (ca, da, iu) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        let targets = vec![g.image(atlas[0], atlas[1], vk::Format::R32_UINT, vk::ImageUsageFlags::COLOR_ATTACHMENT, ca)?, g.image(atlas[0], atlas[1], vk::Format::D32_SFLOAT, iu, da)?, g.image(4, 4, vk::Format::D32_SFLOAT, iu, da)?, g.image(atlas[0].div_ceil(2), atlas[1].div_ceil(2), vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::STORAGE, ca)?];
        let sampler = d.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).mipmap_mode(vk::SamplerMipmapMode::LINEAR).anisotropy_enable(true).max_anisotropy(16.0).max_lod(16.0), None)?;

        // Descriptors: 0 sampler, 1 textures, 2 visibility, 3 depth, 4 shadow, 5 AO (write), 6 AO (read). Buffers go by address.
        use vk::DescriptorType as T; let stages = vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT; let nt = pack.textures.len() as u32;
        let ns = 1 + cfg.reference as u32; let kinds = [(T::SAMPLER, 1), (T::SAMPLED_IMAGE, nt), (T::SAMPLED_IMAGE, 1), (T::SAMPLED_IMAGE, 1), (T::SAMPLED_IMAGE, 1), (T::STORAGE_IMAGE, 1), (T::SAMPLED_IMAGE, 1)];
        let binds: Vec<_> = kinds.iter().enumerate().map(|(i, (t, c))| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(*t).descriptor_count(*c).stage_flags(stages)).collect();
let dsl = d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds), None)?;
        let sz = [vk::DescriptorPoolSize { ty: T::SAMPLER, descriptor_count: ns }, vk::DescriptorPoolSize { ty: T::SAMPLED_IMAGE, descriptor_count: ns * (nt + 4) }, vk::DescriptorPoolSize { ty: T::STORAGE_IMAGE, descriptor_count: ns }];
        let dpool = d.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(ns).pool_sizes(&sz), None)?; let dsls = [dsl];
        let sets = d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(dpool).set_layouts(&vec![dsl; ns as usize]))?;
        let ro = vk::ImageLayout::READ_ONLY_OPTIMAL; let info = |v, l| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: l };
        let si = [vk::DescriptorImageInfo { sampler, ..Default::default() }];
        let gen = vk::ImageLayout::GENERAL; let one = [[info(targets[0].2, ro)], [info(targets[1].2, ro)], [info(targets[2].2, ro)], [info(targets[3].2, gen)], [info(targets[3].2, gen)]];
        for &set in &sets {
        let mut wr = vec![vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(T::SAMPLER).image_info(&si)];
        for i in 0..5 { wr.push(vk::WriteDescriptorSet::default().dst_set(set).dst_binding(2 + i as u32).descriptor_type(kinds[2 + i].0).image_info(&one[i])) }
        d.update_descriptor_sets(&wr, &[]); }
        let pcr = [vk::PushConstantRange { stage_flags: Self::STAGES, offset: 0, size: 24 }];
        let pl = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr), None)?;
        let entry = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
        let comp = |code: &[u8], step: u32| -> R<vk::Pipeline> {
            let m = g.shader(code)?; let data = step.to_ne_bytes(); let sp = vk::SpecializationInfo::default().map_entries(&entry).data(&data);
            let ci = vk::ComputePipelineCreateInfo::default().layout(pl).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&sp));
            let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0]; d.destroy_shader_module(m, None); Ok(p) };
        let raster = |masked: bool, shadow: bool| -> R<vk::Pipeline> {
            let (ms, fs) = (g.shader(spv!("cluster.mesh"))?, g.shader(if masked && shadow { spv!("masked_depth.frag") } else if masked { spv!("masked.frag") } else { spv!("opaque.frag") })?);
            let mut sg = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::MESH_EXT).module(ms).name(c"main")]; if masked || !shadow { sg.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main")) }
            let (w, h) = if shadow { (shadow_atlas[0], shadow_atlas[1]) } else { (atlas[0], atlas[1]) }; let vp = [vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]; let sc = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } }];
            let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(if masked || shadow { vk::CullModeFlags::NONE } else { vk::CullModeFlags::BACK }).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0).depth_clamp_enable(shadow);
            let mss = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1); let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::GREATER);
            let ba = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::R)]; let cbs = vk::PipelineColorBlendStateCreateInfo::default().attachments(if shadow { &[] } else { &ba }); let fm = [vk::Format::R32_UINT];
            let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(if shadow { &[] } else { &fm }).depth_attachment_format(vk::Format::D32_SFLOAT);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT]);
            let ci = vk::GraphicsPipelineCreateInfo::default().dynamic_state(&dynamic).stages(&sg).viewport_state(&vps).rasterization_state(&rs).multisample_state(&mss).depth_stencil_state(&ds).color_blend_state(&cbs).layout(pl).push_next(&mut rend);
            let p = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0]; d.destroy_shader_module(ms, None); d.destroy_shader_module(fs, None); Ok(p) };
        let solid = |shadow: bool| -> R<vk::Pipeline> {
            let ms = g.shader(spv!("occluder.mesh"))?;
            let sg = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::MESH_EXT).module(ms).name(c"main")];
            let (w, h) = if shadow { (shadow_atlas[0], shadow_atlas[1]) } else { (atlas[0], atlas[1]) }; let vp = [vk::Viewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 }]; let sc = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } }];
            let vps = vk::PipelineViewportStateCreateInfo::default().viewports(&vp).scissors(&sc);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().cull_mode(vk::CullModeFlags::NONE).front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0).depth_clamp_enable(shadow);
            let mss = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1); let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(vk::CompareOp::GREATER);
            let cbs = vk::PipelineColorBlendStateCreateInfo::default(); let mut rend = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT]);
            let ci = vk::GraphicsPipelineCreateInfo::default().dynamic_state(&dynamic).stages(&sg).viewport_state(&vps).rasterization_state(&rs).multisample_state(&mss).depth_stencil_state(&ds).color_blend_state(&cbs).layout(pl).push_next(&mut rend);
            let p = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|e| e.1)?[0]; d.destroy_shader_module(ms, None); Ok(p) };
        let pipes = vec![comp(spv!("inst_cull.comp"), 0)?, comp(spv!("scan.comp"), 0)?, comp(spv!("scan.comp"), 1)?, comp(spv!("scan.comp"), 2)?, comp(spv!("inst_emit.comp"), 0)?, comp(spv!("lod.comp"), 0)?, comp(spv!("cl_cull.comp"), 0)?, comp(spv!("cl_emit.comp"), 0)?, comp(if cfg.traced { spv!("ao_rays.comp") } else { spv!("ao.comp") }, 0)?, comp(if cfg.photo > 0 { spv!("shade_photo.comp") } else if cfg.sun_rays { spv!("shade_rays.comp") } else { spv!("shade.comp") }, 0)?, comp(spv!("need.comp"), 0)?,
            raster(false, false)?, raster(true, false)?, raster(false, true)?, raster(true, true)?, solid(false)?, solid(true)?, comp(spv!("hzb.comp"), 0)?]; let mut pipes = pipes; let (wide, metered, rays) = (plan.lenses.iter().any(|l| l.is_some()), cfg.eyes.iter().any(|e| e.film.auto), cfg.sun_rays);
        for (want, code) in [(wide, spv!("need_lens.comp") as &[u8]), (wide, if cfg.photo > 0 { spv!("shade_photo_lens.comp") } else if rays { spv!("shade_rays_lens.comp") } else { spv!("shade_lens.comp") }), (metered, if rays { spv!("shade_rays_meter.comp") } else { spv!("shade_meter.comp") }), (metered && wide, if rays { spv!("shade_rays_lens_meter.comp") } else { spv!("shade_lens_meter.comp") }), (metered, spv!("expose.comp"))] { pipes.push(if want { comp(code, 0)? } else { vk::Pipeline::null() }) } for step in 0..4 { pipes.push(comp(spv!("glow.comp"), step)?) } for step in 0..4 { pipes.push(if shot > 0 { comp(spv!("optics.comp"), step)? } else { vk::Pipeline::null() }) } pipes.push(if cfg.photo > 0 { comp(spv!("calm.comp"), 0)? } else { vk::Pipeline::null() }); for step in 4..8 { pipes.push(if shot > 0 { comp(spv!("optics.comp"), step)? } else { vk::Pipeline::null() }) } pipes.push(if shot > 0 { comp(spv!("jpeg.comp"), 0)? } else { vk::Pipeline::null() }); pipes.push(if cfg.eyes.iter().any(|e| e.film.roll > 0.0) && shot > 0 { comp(spv!("optics.comp"), 8)? } else { vk::Pipeline::null() });
        let cbs: [vk::CommandBuffer; 4] = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(g.pool).command_buffer_count(4))?.try_into().map_err(|_| "command buffers")?; let cb = std::cell::Cell::new(cbs[0]); let mk_fence = || d.create_fence(&vk::FenceCreateInfo::default(), None); let (fence, seen) = (mk_fence()?, mk_fence()?);
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MARKS as u32), None)?;
        let mut env: Vec<f32> = bytemuck::cast_slice(pack.section(6)).to_vec(); for e in env.chunks_exact_mut(44) { if e[2] > 0.0 && e[2] < 0.15 && e[4] > 0.03 && e[4] < 0.5 { for (k, by) in [9.0, 8.0, 9.0].into_iter().enumerate() { e[4 + k] *= by } } } /* a low sun: the photograph of the sky has cut off its brightest part */ let suns: Vec<([f64; 3], bool)> = env.chunks_exact(44).map(|e| ([e[0] as f64, e[1] as f64, e[2] as f64], e[5] > 0.03)).collect();
        for e in env.chunks_exact_mut(44) { if e[3] == 0.0 { e[3] = (nt - 1) as f32; e[7] = 1.0 } e[11] = if e[7] < 0.1 { 0.95 } else { 0.85 * (0.9 / e[7].min(0.9)).powf(0.35) * if field.is_some() { 1.12 } else { 1.0 } } } // sky texture, exposure
        let skies = env.chunks_exact(44).map(|e| e[3] as usize).collect();
        let a = |i: usize| bufs[i].addr;
        let gl = Globals { instances: a(instances), meshes: a(parts[0]), meshlets: a(parts[1]), vertices: a(parts[2]), tris: a(parts[3]), materials: a(parts[4]), env: a(parts[5]), views: a(views),
            args: a(args), draw: a(draw),
            o_rgb: out[0].addr, o_depth: out[1].addr, o_sem: out[2].addr, need: a(need), o_inst: out[3].addr, decals: a(extra[0].0), lights: a(extra[1].0), moving: a(moving), cells: a(extra[2].0), items: a(extra[3].0), statics, dyn_per_world: dpw, views_cam: n, cols, view_w: cfg.w, view_h: cfg.h, atlas: [atlas[0] as f32, atlas[1] as f32], near: NEAR, small_px: cfg.small_px, lod_px: cfg.lod_px, ss: cfg.ss,
            shadow_views: nshadow, sky_tex: nt - 1, shadow_half: CASCADE, shadow_res: cfg.shadow_res as f32, exposure: 0.85, features: cfg.shadows as u32 | (cfg.ao as u32) << 1 | (cfg.hide_ego as u32) << 2 | (!city.decals.is_empty() as u32) << 3 | (cfg.outputs & 255) << 4 | (field.is_some() as u32) << 18 | (cfg.traced as u32) << 19,
            cams: cfg.cams, side: if city.wrap { city.side as u32 } else { 0 }, n_moving: MOVING as u32, shadow_atlas: shadow_atlas.map(|v| v as f32), tex_dims: a(tex_dims), n_tex: nt, solids: a(solids), hzb: a(hzb), before: if cfg.motion { a(before) } else { 0 }, eyes: a(eyes), meters: a(meters), boxes: out[7].addr, labels: a(labels), film: a(film), o_normal: out[4].addr, o_flow: out[5].addr, o_event: out[6].addr, n_labels, posts: cfg.posts[1] << 8 | cfg.posts[0], glow: a(glow), bounce: if field.is_some() { a(light[0]) } else { 0 }, optics: a(optics), photo: a(sums), passes: cfg.photo, ..Default::default() };
        // Which meshes cast shadows into coarse cascades: facade modules stop once a texel passes 6 cm, because the solid
        // building body right behind them throws the same shadow. ext.w holds the largest texel a mesh still casts into.
        let mut meshes = pack.meshes.clone();
        // The errors in the pack count how far the shape moves, not how far the borders of lamps, windows and paint do; those move about three times as much.
        for m in meshes.iter_mut().filter(|m| m.name.starts_with(b"car_")) { for l in &mut m.lods { l.err *= 3.0 } }
        for m in &mut meshes { let n = m.name; m.ext[3] = if [&b"apt_"[..], b"fac_", b"shop_", b"belt_", b"cornice_", b"pipe_"].iter().any(|p| n.starts_with(p)) || (matches!(n[0], b'a' | b'f') && n[1].is_ascii_digit()) { 0.06 } else { m.sphere[3] * 0.5 } }
        // Every texture image exists from the start; what a frame reads is loaded in `fetch`.
        let begin = || d.begin_command_buffer(cb.get(), &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)); let end = || -> R<()> { d.end_command_buffer(cb.get())?; d.queue_submit2(g.q, &[vk::SubmitInfo2::default().command_buffer_infos(&[vk::CommandBufferSubmitInfo::default().command_buffer(cb.get())])], fence)?; d.wait_for_fences(&[fence], true, 600_000_000_000)?; d.reset_fences(&[fence])?; Ok(()) };
        let load = |full| -> R<Stream> { begin()?; let s = Stream::new(g, pack, (cfg.pool_mib as u64) << 20, (cfg.vram_mib as u64) << 20, full, cb.get(), &|_| { end()?; begin()?; Ok(()) })?; end()?; Ok(s) };
        let stream = load(cfg.full_textures)?; let whole = if cfg.reference { Some(load(true)?) } else { None };
        for (s, set) in [&stream].into_iter().chain(&whole).zip(&sets) { let info: Vec<_> = s.views().map(|v| vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: v, image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL }).collect(); d.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) }
        let whole = whole.map(std::cell::RefCell::new);
        let me = Renderer { g, cols, atlas, statics, suns, shadow_atlas, sunny: true.into(), night: false.into(), moving, nviews: n, nshadow, groups_per_view: gv, batch: [block.into(), nshadow.into()], lists: std::cell::RefCell::new(Lists::new(g, caps, nv * gv as u64)?), shared: gl, groups: nv * gv as u64, plan, group: 0.into(), extra: [meters, film], eyes, lens_at, labels: n_labels as usize, nsolid, occlude: true.into(), optics: [true; 3].into(), no_sun: false.into(), show_ego: false.into(), bufs, instances, views, before, globals, args, draw, stage, out, read, read_args, stream: std::cell::RefCell::new(stream), targets, sun_map: None.into(), dark: 0.into(), sampler, dsl, dpool, sets, whole, complete: std::cell::Cell::new(false), pl, pipes, cb, cbs, fence, seen, qp, lidar: None, need, read_need, textures: nt as usize, skies, marks: Default::default(), cfg };
        let slots: Vec<u32> = if boxed { let mut v = vec![u32::MAX; statics as usize]; for (i, s) in me.cfg.marked.iter().enumerate() { v[*s as usize] = dpw + i as u32 } v } else { vec![] };
        // Upload static data, one staging buffer per item so host memory stays small.
        let upload = |bytes: &[u8], rec: &dyn Fn(vk::Buffer)| -> R<()> { let s = g.buffer(bytes.len() as u64, U::TRANSFER_SRC, &host)?; s.slice::<u8>(bytes.len()).copy_from_slice(bytes); me.begin()?; rec(s.raw); me.submit()?; g.free(&s); Ok(()) };
        let whole = |b: usize| move |s: vk::Buffer, me: &Renderer, n: u64| me.g.dev.cmd_copy_buffer(me.cb.get(), s, me.bufs[b].raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: n }]);
        for (b, data) in [(instances, bytemuck::cast_slice(&city.instances)), (tex_dims, bytemuck::cast_slice(&dims)), (solids, bytemuck::cast_slice(&solid_list)), (lens_tables, bytemuck::cast_slice(&tables)), (labels, bytemuck::cast_slice(&slots))].into_iter().chain(extra.iter().copied()).filter(|e| !e.1.is_empty()).chain(parts.iter().zip([0, 1, 2, 3, 4, 6]).filter(|(_, s)| draws || !(1..4).contains(s)).map(|(b, s)| (*b, if s == 0 { bytemuck::cast_slice(&meshes) } else if s == 6 { bytemuck::cast_slice(&env) } else if s == 2 { &slim } else if s == 1 { bytemuck::cast_slice(&lets) } else if s == 3 { bytemuck::cast_slice(&words) } else { pack.section(s) }))) { let f = whole(b); upload(data, &|s| f(s, &me, data.len() as u64))? }
        if let Some(f) = &field { f.bake(g, me.pl, &sky, [0, 1, 2].map(|k| &me.bufs[light[k]]), &|rec| { me.begin()?; rec(me.cb.get()); me.sync(); me.submit() })? }
        Ok(me)
    } }
    /// Direction to the sun under this weather.
    pub fn sun_dir(&self, w: &Weather) -> [f64; 3] { self.suns[(w.sky as usize).min(self.suns.len() - 1)].0 }
    /// The LiDAR, if there is one: its structures may also exist for sun shadows alone.
    /// Brings the ray tracing structures up to date, see `Lidar::update`.
    pub fn trace(&self, dynamic: &[Instance], before: &[[[f32; 4]; 3]], anchor: &[[f64; 3]], places: &[crate::lidar::Place]) -> R<()> { self.lidar.as_ref().map_or(Ok(()), |l| l.update(self.g, dynamic, before, anchor, places)) }
    pub fn scan(&self) -> Option<&Lidar> { self.lidar.as_ref().filter(|l| !l.sensors.is_empty() || l.voxels.is_some()) }
    /// Builds the ray tracing structures. No sensors: only for sun shadows.
    pub fn add_lidar(&mut self, sensors: &[Ranger], voxels: Option<Voxels>, dt: f64, pack: &Pack, city: &Scene) -> R<()> { self.lidar = Some(Lidar::new(self.g, sensors, voxels, dt, pack, city, self.cfg.worlds, self.cfg.actors as u32, self.cfg.export, self.cfg.sun_rays, if self.cfg.photo > 0 { 0.006 } else { crate::lidar::SHAPE_ERROR }, self.pl, &|f| unsafe { self.begin()?; f(self.cb.get()); self.submit() })?); self.shared.rays = self.lidar.as_ref().unwrap().addr(); Ok(()) }
    const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::COMPUTE.as_raw() | vk::ShaderStageFlags::MESH_EXT.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw());
    unsafe fn begin(&self) -> R<()> { self.g.dev.begin_command_buffer(self.cb.get(), &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?; Ok(()) }
    unsafe fn submit(&self) -> R<()> { let w = self.stream.borrow_mut().pending(); self.send(w, self.fence) }
    /// Runs the current command buffer to its end, after the semaphore if there is one.
    unsafe fn send(&self, after: Option<vk::Semaphore>, fence: vk::Fence) -> R<()> {
        let d = &self.g.dev; d.end_command_buffer(self.cb.get())?; let c = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cb.get())]; let w: Vec<_> = after.iter().map(|s| vk::SemaphoreSubmitInfo::default().semaphore(*s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        d.queue_submit2(self.g.q, &[vk::SubmitInfo2::default().command_buffer_infos(&c).wait_semaphore_infos(&w)], fence)?; d.wait_for_fences(&[fence], true, 600_000_000_000)?; d.reset_fences(&[fence])?; Ok(())
    }
    unsafe fn image_barrier(&self, i: vk::Image, r: vk::ImageSubresourceRange, a: vk::ImageLayout, b: vk::ImageLayout) {
        let s = vk::PipelineStageFlags2::ALL_COMMANDS; let m = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let b = [vk::ImageMemoryBarrier2 { image: i, subresource_range: r, old_layout: a, new_layout: b, src_stage_mask: s, dst_stage_mask: s, src_access_mask: m, dst_access_mask: m, ..Default::default() }]; self.g.dev.cmd_pipeline_barrier2(self.cb.get(), &vk::DependencyInfo::default().image_memory_barriers(&b));
    }
    unsafe fn sync(&self) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let m = [vk::MemoryBarrier2 { src_stage_mask: S::COMPUTE_SHADER | S::MESH_SHADER_EXT | S::ALL_TRANSFER, src_access_mask: A::SHADER_WRITE | A::TRANSFER_WRITE, dst_stage_mask: S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::MESH_SHADER_EXT | S::FRAGMENT_SHADER | S::ALL_TRANSFER, dst_access_mask: A::SHADER_READ | A::SHADER_WRITE | A::INDIRECT_COMMAND_READ | A::TRANSFER_READ | A::TRANSFER_WRITE, ..Default::default() }];
        self.g.dev.cmd_pipeline_barrier2(self.cb.get(), &vk::DependencyInfo::default().memory_barriers(&m));
    }
    unsafe fn bind(&self, p: usize, a: u32, b: u32, c: u32) {
        let bp = if (OPAQUE..HZB).contains(&p) { vk::PipelineBindPoint::GRAPHICS } else { vk::PipelineBindPoint::COMPUTE }; self.g.dev.cmd_bind_pipeline(self.cb.get(), bp, self.pipes[p]);
        self.g.dev.cmd_push_constants(self.cb.get(), self.pl, Self::STAGES, 0, bytemuck::bytes_of(&Pc { g: self.bufs[self.globals].addr + self.group.get() as u64 * GLOBALS, a, b, c, d: 0 }));
    }
    /// Views [first, first + n) -> sorted list of visible clusters and the draw arguments.
    unsafe fn cull(&self, first: u32, n: u32) {
        let (d, cb) = (&self.g.dev, self.cb.get()); let args = self.bufs[self.args].raw; let dpw = self.cfg.actors as u32;
        let inst = |p| { for (c, k) in [(0, self.statics), (1, dpw)] { if k > 0 { self.bind(p, first, n, c); d.cmd_dispatch(cb, k.div_ceil(128), n, 1) } } self.sync() };
        d.cmd_fill_buffer(cb, self.bufs[self.draw].raw, 0, DRAW, 0); d.cmd_fill_buffer(cb, args, 0, 64, 0); self.sync(); // nothing visible must mean nothing drawn
        inst(CULL);
        let ng = n * self.groups_per_view;
        for s in 0..3 { self.bind(CULL + 1 + s, 0, ng, 0); d.cmd_dispatch(cb, if s == 1 { 1 } else { ng.div_ceil(256 * 64) }, 1, 1); self.sync() }
        inst(EMIT);
        self.bind(LOD, 0, 0, 0); d.cmd_dispatch_indirect(cb, args, 4); self.sync();
        for s in 0..3 { self.bind(CULL + 1 + s, 1, 0, 0); if s == 1 { d.cmd_dispatch(cb, 1, 1, 1) } else { d.cmd_dispatch_indirect(cb, args, 16) } self.sync() }
        self.bind(CLC, 0, 0, 0); d.cmd_dispatch_indirect(cb, args, 32 + 4); self.sync();
        for s in 0..3 { self.bind(CULL + 1 + s, 2, 0, 0); if s == 1 { d.cmd_dispatch(cb, 1, 1, 1) } else { d.cmd_dispatch_indirect(cb, args, 32 + 16) } self.sync() }
        self.bind(CLE, 0, 0, 0); d.cmd_dispatch_indirect(cb, args, 32 + 4); self.sync();
    }
    // Keep the projection and viewport independent of other camera sizes sharing the allocation.
    fn camera_extent(&self, group: usize) -> [u32; 2] {
        let q = &self.plan.groups[group];
        [q.cols * q.w * self.cfg.ss, q.rows() * q.h * self.cfg.ss]
    }
    unsafe fn viewport(&self, extent: [u32; 2]) {
        self.g.dev.cmd_set_viewport(self.cb.get(), 0, &[vk::Viewport {
            x: 0., y: 0., width: extent[0] as f32, height: extent[1] as f32,
            min_depth: 0., max_depth: 1.,
        }]);
    }
    /// Draws the solid bodies that views [first, first + n) see into the depth target and condenses it, for the tests in occlude.glsl.
    unsafe fn solids(&self, shadow: bool, first: u32, n: u32) {
        if self.nsolid == 0 || !self.occlude.get() { return }
        let (d, cb) = (&self.g.dev, self.cb.get()); let at = vk::ImageLayout::ATTACHMENT_OPTIMAL; let da = range(vk::ImageAspectFlags::DEPTH); let sun = self.sun(); let (z, ext) = if shadow { (&sun, self.shadow_atlas) } else { (&self.targets[1], self.camera_extent(self.group.get())) };
        self.sync(); self.image_barrier(z.0, da, vk::ImageLayout::UNDEFINED, at);
        let zz = vk::RenderingAttachmentInfo::default().image_view(z.2).image_layout(at).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE).clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
        self.viewport(ext);
        d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: ext[0], height: ext[1] } }).layer_count(1).depth_attachment(&zz));
        self.bind(if shadow { SSOLID } else { SOLID }, first, 0, 0); self.g.mesh.as_ref().unwrap().cmd_draw_mesh_tasks(cb, self.nsolid, n, 1); d.cmd_end_rendering(cb); self.image_barrier(z.0, da, at, vk::ImageLayout::READ_ONLY_OPTIMAL);
        let mut s = ext.map(|e| e.div_ceil(8)); for k in 0..HZB_LEVELS { self.bind(HZB, k, shadow as u32, 0); d.cmd_dispatch(cb, s[0].div_ceil(8), s[1].div_ceil(8), 1); self.sync(); s = s.map(|v| v.div_ceil(2)) }
    }
    /// `clear`: false adds to what is already in the target.
    unsafe fn draw(&self, shadow: bool, clear: bool) {
        let (d, cb) = (&self.g.dev, self.cb.get()); let ms = self.g.mesh.as_ref().unwrap(); let at = vk::ImageLayout::ATTACHMENT_OPTIMAL; let (ca, da) = (range(vk::ImageAspectFlags::COLOR), range(vk::ImageAspectFlags::DEPTH));
        let sun = self.sun(); let (z, ext) = if shadow { (&sun, self.shadow_atlas) } else { (&self.targets[1], self.camera_extent(self.group.get())) };
        self.image_barrier(z.0, da, if clear { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::READ_ONLY_OPTIMAL }, at); if !shadow { self.image_barrier(self.targets[0].0, ca, vk::ImageLayout::UNDEFINED, at) }
        let att = |v, c| vk::RenderingAttachmentInfo::default().image_view(v).image_layout(at).load_op(if clear { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD }).store_op(vk::AttachmentStoreOp::STORE).clear_value(c);
        let (c, zz) = ([att(self.targets[0].2, vk::ClearValue { color: vk::ClearColorValue { uint32: [u32::MAX; 4] } })], att(z.2, vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } }));
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: ext[0], height: ext[1] } };
        self.viewport(ext);
        d.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(if shadow { &[] } else { &c }).depth_attachment(&zz));
        for m in 0..2 { self.bind(if shadow { SOPAQUE } else { OPAQUE } + m, m as u32, 0, 0); ms.cmd_draw_mesh_tasks_indirect(cb, self.bufs[self.draw].raw, 16 + m as u64 * CHUNKS as u64 * 12, CHUNKS, 12) }
        d.cmd_end_rendering(cb);
        let ro = vk::ImageLayout::READ_ONLY_OPTIMAL; self.image_barrier(z.0, da, at, ro); if !shadow { self.image_barrier(self.targets[0].0, ca, at, ro) }
    }
    fn sun(&self) -> Img { self.sun_map.get().unwrap_or(self.targets[2]) }
    /// Makes or drops the shadow map. The GPU must be idle.
    unsafe fn set_sun(&self, on: bool) -> R<()> {
        let old = self.sun_map.take(); if let Some(i) = old { self.g.dev.destroy_image_view(i.2, None); self.g.dev.destroy_image(i.0, None); self.g.dev.free_memory(i.1, None) }
        if on { self.sun_map.set(Some(self.g.image(self.shadow_atlas[0], self.shadow_atlas[1], vk::Format::D32_SFLOAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageAspectFlags::DEPTH)?)) }
        let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: self.sun().2, image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL }]; for s in &self.sets { self.g.dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(*s).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&info)], &[]) } Ok(())
    }
    pub fn view_count(&self) -> usize { self.nviews as usize }
    pub fn dynamic(&self) -> &mut [Instance] { self.stage.slice(self.cfg.worlds as usize * self.cfg.actors) }
    pub fn views(&self) -> &mut [View] { let off = self.cfg.worlds as usize * self.cfg.actors * 64; bytemuck::cast_slice_mut(&mut self.stage.slice::<u8>(self.stage.size as usize)[off..off + (self.nviews + self.nshadow) as usize * 256]) }
    pub fn host(&self, i: usize) -> *const u8 { self.read[i].ptr }
    /// The bytes of any output as they were read back, see `Cfg::outputs`.
    pub fn raw(&self, i: usize) -> &[u8] { self.read[i].slice(self.read[i].size as usize) }
    pub fn rgb(&self) -> &[u8] { self.read[0].slice(self.read[0].size as usize) }
    pub fn depth(&self) -> &[f32] { self.read[1].slice(self.read[1].size as usize / 4) }
    pub fn semantic(&self) -> &[u8] { self.read[2].slice(self.read[2].size as usize) }
    /// Right, down and away from the camera; 127 is 1.
    pub fn normal(&self) -> &[i8] { self.read[4].slice(self.read[4].size as usize) }
    /// Pixels moved right and down.
    pub fn flow(&self) -> &[f32] { self.read[5].slice(self.read[5].size as usize / 4) }
    pub fn instance(&self) -> &[u32] { self.read[3].slice(self.read[3].size as usize / 4) }

    /// Headlights and other moving lights, MOVING per world.
    pub fn moving(&self) -> &mut [Light] { let off = self.cfg.worlds as usize * self.cfg.actors * 64 + (self.nviews + self.nshadow) as usize * 256; bytemuck::cast_slice_mut(&mut self.stage.slice::<u8>(self.stage.size as usize)[off..off + self.cfg.worlds as usize * MOVING * 48]) }
    fn eyes(&self) -> &mut [Eye] { let off = self.cfg.worlds as usize * self.cfg.actors * 64 + (self.nviews + self.nshadow) as usize * 256 + self.cfg.worlds as usize * MOVING * 48; bytemuck::cast_slice_mut(&mut self.stage.slice::<u8>(self.stage.size as usize)[off..off + self.nviews as usize * 272]) }
    /// Where the actors were one step ago, relative to the tile they are in now.
    pub fn before(&self) -> &mut [[[f32; 4]; 3]] { let n = if self.cfg.motion { self.cfg.worlds as usize * self.cfg.actors } else { 0 }; let off = self.stage.size as usize - n * 48; bytemuck::cast_slice_mut(&mut self.stage.slice::<u8>(self.stage.size as usize)[off..]) }
    /// Fills the camera views from the box benchmark's traffic state.
    pub fn set_views(&self, tr: &Traffic) {
        let c = &self.cfg; let mut v = vec![scene::View::default(); self.nviews as usize]; tr.views(c.cams as usize, c.w, c.h, self.cols, c.far, &mut v); self.set_cameras(&v, &vec![Weather::preset(0); c.worlds as usize], &vec![0.0; c.worlds as usize], &[]);
    }
    /// Camera views (in the order of `plan`), where each camera is (world by world, may be empty) and, around each world's first camera, one set of sun cascades shared by its cameras.
    pub fn set_cameras(&self, v: &[scene::View], weather: &[Weather], time: &[f32], poses: &[Pose]) { self.night.set(weather.iter().any(|w| w.night > 0.0));
        let c = &self.cfg; let out = self.views(); let sky = |w: usize| (weather[w].sky as usize).min(self.suns.len() - 1);
        for (i, v) in v.iter().enumerate() { let mut v = *v; let s = self.plan.slots[i]; let g = &self.plan.groups[s.group as usize]; let at = (i as u32 - g.first) % g.block; v.rect = [at % g.cols * g.w, at / g.cols * g.h, g.w, g.h].map(|r| (r * c.ss) as f32); let w = s.world as usize; let k = weather[w]; out[i] = View { v, ext: [0.0, k.worn, sky(w) as f32, k.wet], ext2: [k.fog, k.rain, k.night, time[w]] } }
        for ((i, s), e) in self.plan.slots.iter().enumerate().zip(self.eyes()) { *e = self.eye(s, i, v, poses) }
        self.sunny.set(self.nshadow > 0 && (0..c.worlds as usize).any(|w| self.suns[sky(w)].1)); if self.nshadow == 0 { return }
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; let res = c.shadow_res;
        for w in 0..c.worlds as usize { let ego = out[self.plan.front[w] as usize].v; let s = self.suns[sky(w)].0; let f = [-s[0], -s[1], -s[2]]; let l = (f[0] * f[0] + f[1] * f[1]).sqrt(); let r = [f[1] / l, -f[0] / l, 0.0]; let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]; let sc = self.shadow_atlas[0] / (2 * res);
          for k in 0..4 {
            let half = CASCADE[k] as f64; let texel = 2.0 * half / res as f64; // snap to whole texels in world space, so shadows do not crawl
            let p0 = [ego.cam_tile[0] as f64 * TILE + ego.cam[0] as f64, ego.cam_tile[1] as f64 * TILE + ego.cam[1] as f64, 0.0]; let (pr, pu) = (dot(p0, r), dot(p0, u)); let (dr, du) = ((pr / texel).round() * texel - pr, (pu / texel).round() * texel - pu);
            let p: [f64; 3] = std::array::from_fn(|i| p0[i] + r[i] * dr + u[i] * du); let t = [(p[0] / TILE).floor(), (p[1] / TILE).floor()];
            let col = |i: usize| [(r[i] / half) as f32, (-u[i] / half) as f32, (-f[i] / LIGHT_DEPTH) as f32, 0.0]; let pl = |a: [f64; 3], s: f64| [(a[0] * s) as f32, (a[1] * s) as f32, (a[2] * s) as f32, half as f32]; let i = w as u32 % sc * 2 + k as u32 % 2; let j = w as u32 / sc * 2 + k as u32 / 2;
            out[self.nviews as usize + w * 4 + k] = View { ext: [1.0, LIGHT_DEPTH as f32, 0.0, 0.0], ext2: [0.0; 4], v: scene::View { vp: [col(0), col(1), col(2), [0.0, 0.0, 0.5, 1.0]], cam: [(p[0] - t[0] * TILE) as f32, (p[1] - t[1] * TILE) as f32, p[2] as f32, (1.0 / texel) as f32], cam_tile: [t[0] as i32, t[1] as i32, ego.cam_tile[2], 0],
                rect: [(i * res) as f32, (j * res) as f32, res as f32, res as f32], planes: [pl(r, 1.0), pl(r, -1.0), pl(u, 1.0), pl(u, -1.0)], fwd: [f[0] as f32, f[1] as f32, f[2] as f32, 1e9], ..Default::default() } };
        } }
    }
    /// The film of a camera, without the effects that are switched off.
    fn film(&self, cam: u32) -> Film { let f = self.cfg.eyes[cam as usize].film; let on = self.optics.get(); let k = |i: usize, v: f32| if on[i] { v } else { 0.0 }; Film { blur: k(0, f.blur), roll: k(0, f.roll), flare: k(1, f.flare), drops: k(2, f.drops), soft: k(2, f.soft), fringe: k(2, f.fringe), sharpen: k(2, f.sharpen), jpeg: k(2, f.jpeg), bayer: k(2, f.bayer), ..f } }
    fn eye(&self, s: &eyes::Slot, i: usize, v: &[scene::View], poses: &[Pose]) -> Eye {
        let c = &self.cfg.eyes[s.cam as usize]; let f = &self.film(s.cam); let cam = s.world * self.cfg.cams + s.cam; let v3 = |a: [f64; 3], w: f64| [a[0] as f32, a[1] as f32, a[2] as f32, w as f32]; let l = self.plan.lenses[s.cam as usize].as_ref();
        let p = poses.get(cam as usize).copied().unwrap_or_else(|| { let q = &v[i]; let n = |a: [f32; 4]| { let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt(); [a[0] / l, a[1] / l, a[2] / l].map(|k| k as f64) }; let axes = [n(q.ray_x), n(q.ray_y), n(q.fwd)]; Pose { axes, old: axes, focal: [q.cam[3] as f64; 2], fresh: true, ..Default::default() } });
        let look = Film { auto: false, ev: 0.0, shot: 0.0, read: 0.0, event: [0.0; 3], blur: 0.0, flare: 0.0, drops: 0.0, soft: 0.0, fringe: 0.0, sharpen: 0.0, jpeg: 0.0, glare: 1.0, bayer: 0.0, roll: 0.0, ..*f }; let plain = Film { event: [0.0; 3], ..Film::default() };
        let (k, span) = match l { Some(l) => ([l.f[0], l.f[1], l.c[0], l.c[1]], [(lens::N - 1) as f64 / l.far, l.most, (lens::N - 1) as f64 / l.end, 0.0]), None => ([p.focal[0], p.focal[1], c.w as f64 * 0.5, c.h as f64 * 0.5], [0.0; 4]) };
        Eye { size: [c.w, c.h], first: (s.world as u64 * self.plan.px + self.plan.at[s.cam as usize]) as u32, cam, flags: (look != plain) as u32 * eyes::TONE | f.auto as u32 * eyes::AUTO | (f.shot > 0.0 || f.read > 0.0) as u32 * eyes::NOISE | p.fresh as u32 * eyes::FRESH | (f.optics() && self.cfg.outputs & 1 != 0) as u32 * eyes::OPTICS, face: s.face, faces: l.map_or(1, |l| l.faces.len()) as u32, seed: p.seed,
            axes: p.axes.map(|a| v3(a, 0.0)), old: std::array::from_fn(|a| v3(p.old[a], p.moved[a])), k: k.map(|x| x as f32), span: span.map(|x| x as f32), ev: f.ev.exp2(), shot: f.shot, read: f.read, vignette: f.vignette, contrast: f.contrast, saturation: f.saturation, curve: f.curve, blur: f.blur, white: [f.white[0], f.white[1], f.white[2], 1.0], event: [f.event[0], f.event[1], f.event[2], 0.0], lens: self.lens_at[s.cam as usize], flare: f.flare, drops: f.drops, soft: f.soft, fringe: f.fringe, sharpen: f.sharpen, jpeg: f.jpeg, glare: f.glare, bayer: f.bayer, roll: f.roll, pad: 0.0 }
    }
    /// For each camera and each thing with a label (the actors, then the marked static instances, then the traffic lights on arms): 65535 minus the smallest x and y, the largest x and y plus 1, pixels.
    pub fn found(&self) -> &[[u32; 5]] { self.read[7].slice(self.read[7].size as usize / 20) }
    /// Loads what this batch reads and is not there yet. The GPU is still busy with occlusion and LiDAR, which read no streamed texture.
    unsafe fn fetch(&self) -> R<()> {
        if self.complete.get() { return Ok(()) } let d = &self.g.dev; let s = &mut *self.stream.borrow_mut(); let mut need = self.read_need.slice::<u32>(self.textures).to_vec(); for v in &self.views()[..self.view_count()] { need[self.skies[v.ext[2] as usize]] = 0 } // skies are read by direction, not by pixel
        let flush = |w: Option<vk::Semaphore>| -> R<()> { self.send(w, self.seen)?; self.begin() };
        if let Err(e) = s.update(self.g, &need, self.cb.get(), &flush) { d.device_wait_idle()?; s.clear(self.g)?; return Err(e) } Ok(())
    }
    /// Ends the current command buffer, hands it to the GPU and starts the next one. `fence` tells the CPU when it is done.
    unsafe fn next(&self, k: usize, fence: vk::Fence) -> R<()> {
        let d = &self.g.dev; d.end_command_buffer(self.cb.get())?; let w: Vec<_> = self.stream.borrow_mut().pending().iter().map(|s| vk::SemaphoreSubmitInfo::default().semaphore(*s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        d.queue_submit2(self.g.q, &[vk::SubmitInfo2::default().command_buffer_infos(&[vk::CommandBufferSubmitInfo::default().command_buffer(self.cb.get())]).wait_semaphore_infos(&w)], fence)?; self.cb.set(self.cbs[k]); self.begin()?; self.bind_sets(); Ok(())
    }
    unsafe fn bind_sets(&self) { for bp in [vk::PipelineBindPoint::COMPUTE, vk::PipelineBindPoint::GRAPHICS] { self.g.dev.cmd_bind_descriptor_sets(self.cb.get(), bp, self.pl, 0, &[self.sets[self.complete.get() as usize]], &[]) } }
    /// The GPU time since the last mark belongs to this pass.
    unsafe fn mark(&self, pass: usize) { let mut m = self.marks.borrow_mut(); if m.len() < MARKS { self.g.dev.cmd_write_timestamp2(self.cb.get(), vk::PipelineStageFlags2::ALL_COMMANDS, self.qp, m.len() as u32); m.push(pass) } }
    unsafe fn copy(&self, a: vk::Buffer, b: vk::Buffer, from: u64, to: u64, n: u64) { self.g.dev.cmd_copy_buffer(self.cb.get(), a, b, &[vk::BufferCopy { src_offset: from, dst_offset: to, size: n }]) }
    unsafe fn to_host(&self) { let m = [vk::MemoryBarrier2 { src_stage_mask: vk::PipelineStageFlags2::ALL_TRANSFER, src_access_mask: vk::AccessFlags2::TRANSFER_WRITE, dst_stage_mask: vk::PipelineStageFlags2::HOST, dst_access_mask: vk::AccessFlags2::HOST_READ, ..Default::default() }]; self.g.dev.cmd_pipeline_barrier2(self.cb.get(), &vk::DependencyInfo::default().memory_barriers(&m)) }
    unsafe fn copy_args(&self, batch: usize) { let (r, at) = (self.read_args.raw, batch as u64 * ARGS); self.copy(self.bufs[self.args].raw, r, 0, at, 64); self.copy(self.bufs[self.draw].raw, r, 0, at + 64, 32) }
    /// Instances, clusters tested and clusters drawn by a batch.
    fn counts(&self, batch: usize) -> [u32; 3] { let a = &self.read_args.slice::<u32>(self.read_args.size as usize / 4)[batch * ARGS as usize / 4..]; [a[0], a[8], a[16] + a[17]] }
    /// If this batch did not fit, makes batches smaller, or the lists larger when it was a single view. The caller then starts the frame again.
    unsafe fn too_full(&self, batch: usize, kind: usize, views: u32) -> R<bool> {
        let n = self.counts(batch); let mut l = self.lists.borrow_mut(); let r = n.iter().zip(&l.caps).map(|(a, b)| *a as f64 / *b as f64).fold(0.0, f64::max); if r <= 1.0 { return Ok(false) }
        if views > 1 { self.batch[kind].set(((views as f64 / r * 0.9) as u32).clamp(1, views - 1)); return Ok(true) }
        let most = CHUNKS * 65536; let caps: [u32; 3] = std::array::from_fn(|i| if n[i] > l.caps[i] { (n[i] as f64 * 1.2) as u32 } else { l.caps[i] }); let why = if n[2] > most { format!("{} clusters, and {most} can be drawn", n[2]) } else {
            self.g.dev.device_wait_idle()?; let old = l.caps; l.free(self.g); let new = Lists::new(self.g, [caps[0], caps[1], caps[2].min(most)], self.groups); let over = self.cfg.vram_mib > 0 && self.g.vram().unwrap_or(0) > (self.cfg.vram_mib as u64) << 20;
            match new { Ok(new) if !over => { *l = new; return Ok(true) } r => { if let Ok(mut r) = r { r.free(self.g) } *l = Lists::new(self.g, old, self.groups)?; format!("{} objects and {} clusters, and there is no GPU memory left for such a list", n[0], n[2]) } } };
        Err(format!("one {} sees too much: {why}. Lower the resolution or the view distance", ["camera", "shadow map"][kind]).into())
    }
    pub fn render(&self, readback: bool) -> R<Stats> { unsafe {
        let sunny = self.sunny.get(); self.dark.set(if sunny { 0 } else { self.dark.get() + 1 }); if sunny != self.sun_map.get().is_some() && (sunny || self.dark.get() > 200) { self.g.dev.device_wait_idle()?; self.set_sun(sunny)? }
        self.stream.borrow_mut().begin_frame(); loop { if let Some(s) = self.attempt(readback)? { return Ok(s) } self.g.dev.device_wait_idle()? } } }
    /// Shadows first, then the cameras in batches that share one set of buffers. A batch is drawn and lists the texture levels it needs; while the CPU reads
    /// that and prepares uploads, the GPU carries on with occlusion (and LiDAR, once); then the batch is shaded and the next one drawn over it.
    /// Returns nothing if a list was too small: the batches are smaller by then, and the frame has to start again.
    unsafe fn attempt(&self, readback: bool) -> R<Option<Stats>> {
        let (d, c) = (&self.g.dev, &self.cfg); use vk::PipelineStageFlags2 as S; const N: usize = PASSES.len(); self.marks.borrow_mut().clear();
        self.cb.set(self.cbs[0]); self.begin()?; d.cmd_reset_query_pool(self.cb.get(), self.qp, 0, MARKS as u32); self.mark(0);
        let mut gl = self.shared; self.lists.borrow().point(&mut gl); if self.nsolid > 0 && self.occlude.get() { gl.features |= 1 << 16 } if self.no_sun.get() { gl.features |= 1 << 17 } if self.show_ego.get() { gl.features &= !(1 << 2) } for (i, q) in self.plan.groups.iter().enumerate() { gl.atlas = self.camera_extent(i).map(|v| v as f32); (gl.view_w, gl.view_h, gl.cols) = (q.w, q.h, q.cols); d.cmd_update_buffer(self.cb.get(), self.bufs[self.globals].raw, i as u64 * GLOBALS, bytemuck::bytes_of(&gl)) } self.group.set(0);
        let dynb = (c.worlds as usize * c.actors * 64) as u64; if dynb > 0 { self.copy(self.stage.raw, self.bufs[self.instances].raw, 0, self.statics as u64 * 64, dynb) }
        let vb = (self.nviews + self.nshadow) as u64 * 256; self.copy(self.stage.raw, self.bufs[self.views].raw, dynb, 0, vb); self.copy(self.stage.raw, self.bufs[self.moving].raw, dynb + vb, 0, c.worlds as u64 * MOVING as u64 * 48); self.copy(self.stage.raw, self.bufs[self.eyes].raw, dynb + vb + c.worlds as u64 * MOVING as u64 * 48, 0, self.nviews as u64 * 272); for b in [&self.bufs[self.extra[0]], &self.out[7]] { if b.size > 16 { d.cmd_fill_buffer(self.cb.get(), b.raw, 0, vk::WHOLE_SIZE, 0) } } if c.motion && dynb > 0 { self.copy(self.stage.raw, self.bufs[self.before].raw, self.stage.size - dynb / 64 * 48, 0, dynb / 64 * 48) } self.sync(); self.bind_sets();
        let split = |from: u32, to: u32, size: u32| (from..to).step_by(size.max(1) as usize).map(move |a| (a, size.min(to - a)));
        let shadows: Vec<_> = if self.sunny.get() { split(0, self.nshadow, self.batch[1].get()).collect() } else { vec![] };
        if !shadows.is_empty() { self.solids(true, self.nviews, self.nshadow) }
        for (i, (a, n)) in shadows.iter().enumerate() { self.cull(self.nviews + a, *n); self.copy_args(i); self.mark(0); self.draw(true, i == 0); self.sync(); self.mark(1) }
        if shadows.is_empty() { self.image_barrier(self.sun().0, range(vk::ImageAspectFlags::DEPTH), vk::ImageLayout::UNDEFINED, vk::ImageLayout::READ_ONLY_OPTIMAL) }
        let cams: Vec<(usize, u32, u32, u32)> = if c.outputs & 255 == 0 { vec![] } else { let most = self.batch[0].get(); self.plan.groups.iter().enumerate().flat_map(|(i, q)| split(q.first, q.first + q.n, q.block).flat_map(move |(b, n)| split(b, b + n, most).map(move |(a, n)| (i, b, a, n)))).collect() };
        let (mut wait_ms, mut stream_ms) = (0.0, 0.0); let need = self.bufs[self.need].raw;
        let lidar = || if let Some(l) = &self.lidar { let m = [vk::MemoryBarrier2 { src_stage_mask: S::ACCELERATION_STRUCTURE_BUILD_KHR, src_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR, dst_stage_mask: S::COMPUTE_SHADER, dst_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR, ..Default::default() }]; let cb = self.cb.get(); let bar = || d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&m)); l.record(self.g, cb, self.pl, Self::STAGES, self.bufs[self.globals].addr, &bar); self.sync(); self.mark(6) }; if cams.is_empty() { lidar() }
        for (k, &(gi, b, a, n)) in cams.iter().enumerate() {
            self.group.set(gi); let q: &Group = &self.plan.groups[gi]; let whole = [q.cols * q.w * c.ss, q.rows() * q.h * c.ss];
            let per_pixel = |p, step: u32| { self.bind(p, b, a, a + n); d.cmd_dispatch(self.cb.get(), whole[0].div_ceil(8 * step), whole[1].div_ceil(8 * step), 1); self.sync() }; let slot = shadows.len() + k;
            let per_block = |p, size: u32| { self.bind(p, b, a, a + n); if q.lens { d.cmd_dispatch(self.cb.get(), q.most[0].div_ceil(size), q.most[1].div_ceil(size), n) } else { d.cmd_dispatch(self.cb.get(), q.cols * q.w.div_ceil(size), q.rows() * q.h.div_ceil(size), 1) } self.sync() }; // blocks of 8 x 8 pixels that start afresh in each view, or in the picture of each lens
            d.cmd_fill_buffer(self.cb.get(), need, 0, vk::WHOLE_SIZE, u32::MAX); self.solids(false, a, n); self.cull(a, n); self.copy_args(slot); self.mark(2); self.draw(false, true); self.mark(3);
            per_block(if q.lens { NEED_LENS } else { NEED }, 8); self.copy(need, self.read_need.raw, 0, 0, self.textures as u64 * 4); self.to_host(); self.mark(4);

            self.next(2 + k % 2, self.seen)?; self.image_barrier(self.targets[3].0, range(vk::ImageAspectFlags::COLOR), vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL); if k == 0 { lidar() } if c.ao { per_pixel(AO, 2) } self.mark(5);

            let clock = std::time::Instant::now(); self.next((k + 1) % 2, vk::Fence::null())?; d.wait_for_fences(&[self.seen], true, 600_000_000_000)?; d.reset_fences(&[self.seen])?; wait_ms += clock.elapsed().as_secs_f64() * 1e3;
            let mut again = false; if k == 0 { for (i, s) in shadows.iter().enumerate() { if self.too_full(i, 1, s.1)? { again = true; break } } } if self.too_full(slot, 0, n)? || again { for (_, _, a, n) in &cams[..k] { for e in &mut self.eyes()[*a as usize..(a + n) as usize] { e.flags |= eyes::DONE } } return Ok(None) }
            let clock = std::time::Instant::now(); self.fetch()?; stream_ms += clock.elapsed().as_secs_f64() * 1e3; self.bind_sets(); self.mark(7); if self.plan.slots[a as usize].face == 0 && self.plan.slots[a as usize..(a + n) as usize].iter().any(|s| c.eyes[s.cam as usize].film.auto) { per_block(if q.lens { METER_LENS } else { METER }, 64); self.bind(EXPOSE, 0, a, 0); d.cmd_dispatch(self.cb.get(), n, 1, 1); self.sync() }
            // Each pass goes to the GPU on its own: Windows stops a program whose work takes seconds.
            let shade = |pass: u32| { self.bind(if q.lens { SHADE_LENS } else { SHADE }, b, a, a + n); d.cmd_push_constants(self.cb.get(), self.pl, Self::STAGES, 20, &pass.to_ne_bytes()); if q.lens { d.cmd_dispatch(self.cb.get(), q.most[0].div_ceil(8), q.most[1].div_ceil(8), n) } else { d.cmd_dispatch(self.cb.get(), q.cols * q.w.div_ceil(8), q.rows() * q.h.div_ceil(8), 1) } self.sync() };
            for i in 0..c.photo { shade(i); let w = self.stream.borrow_mut().pending(); self.send(w, self.fence)?; self.begin()?; self.bind_sets() }
            if c.photo > 0 { for round in 0..4 { self.bind(CALM, a, 0, round); d.cmd_push_constants(self.cb.get(), self.pl, Self::STAGES, 20, &(1 - round % 2).to_ne_bytes()); let most = if q.lens { q.most } else { [q.w, q.h] }; d.cmd_dispatch(self.cb.get(), most[0].div_ceil(8), most[1].div_ceil(8), n); self.sync() } }
            shade(c.photo); if self.night.get() && !q.lens && c.outputs & 1 != 0 { for s in 0..3 { self.bind(GLOW + s, b, a, a + n); d.cmd_dispatch(self.cb.get(), q.cols * q.w.div_ceil(8).div_ceil(8), q.rows() * q.h.div_ceil(8).div_ceil(8), 1); self.sync() } per_block(GLOW + 3, 8) } self.mark(8);
        }
        self.group.set(0); if c.outputs & 1 != 0 { for (i, s) in self.plan.slots.iter().enumerate().filter(|(_, s)| s.face == 0 && self.film(s.cam).optics()) { let e = &c.eyes[s.cam as usize]; let f = &self.film(s.cam); let wet = f.drops > 0.0 && self.views()[i].ext2[1] > 0.0;
            let (lens, one, last) = (f.lens(), f.bayer > 0.0, DEVELOP - OPTICS);
            for (step, on, size) in [(0, f.blur > 0.0, 8), (1, f.blur > 0.0, 256), (2, f.blur > 0.0, 8), (0, f.roll > 0.0, 8), (ROLL - OPTICS, f.roll > 0.0, 8), (0, wet, 8), (3, true, 8), (0, lens, 8), (last, lens, 8), (last + 1, one, 8), (last + 2, one, 8), (0, f.sharpen > 0.0, 8), (last + 3, f.sharpen > 0.0, 8), (JPEG - OPTICS, f.jpeg > 0.0, 16)] { if on { self.bind(OPTICS + step, i as u32, 0, 0); d.cmd_dispatch(self.cb.get(), e.w.div_ceil(size), e.h.div_ceil(size), 1); self.sync() } } } self.mark(8) }
        if c.outputs & 128 != 0 { self.copy(self.out[7].raw, self.read[7].raw, 0, 0, self.out[7].size) }
        if readback { let l = self.scan().into_iter().flat_map(|l| l.out.iter().zip(&l.read)); for (o, r) in self.out.iter().zip(&self.read).enumerate().filter(|(k, _)| *k < 7 && c.outputs >> k & 1 != 0).map(|x| x.1).chain(l) { self.copy(o.raw, r.raw, 0, 0, o.size) } }
        self.to_host(); self.mark(9); self.submit()?;
        let marks = self.marks.borrow(); let mut t = vec![0u64; marks.len()]; d.get_query_pool_results(self.qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?; let gap = |a: u64, b: u64| b.wrapping_sub(a) as f64 * self.g.period as f64 * 1e-6;
        let mut ms = [0f64; N]; for i in 1..t.len() { ms[marks[i]] += gap(t[i - 1], t[i]) } let (load, need_mib) = { let s = self.stream.borrow(); (s.load, s.asked() as f64 / MIB) };
        let all: Vec<[u32; 3]> = (0..shadows.len() + cams.len()).map(|i| self.counts(i)).collect(); let sum = |r: &[[u32; 3]], k: usize| r.iter().map(|c| c[k]).sum(); let (sh, cm) = all.split_at(shadows.len());
        Ok(Some(Stats { ms, gpu: gap(t[0], *t.last().unwrap()), need_mib, load, wait_ms, stream_ms, instances: sum(cm, 0), clusters: sum(cm, 2), shadow_clusters: sum(sh, 2), batches: [cams.len() as u32, shadows.len() as u32], fullest: std::array::from_fn(|k| all.iter().map(|c| c[k]).max().unwrap_or(0)) }))
    }
}
impl Drop for Renderer<'_> { fn drop(&mut self) { unsafe {
    let d = &self.g.dev; let _ = d.device_wait_idle(); if let Some(l) = &self.lidar { l.destroy(self.g) } for b in self.bufs.iter().chain([&self.stage, &self.read_args, &self.read_need]).chain(&self.out).chain(&self.read) { self.g.free(b) }
    let _ = self.set_sun(false); self.lists.borrow_mut().free(self.g); self.stream.borrow_mut().destroy(self.g); if let Some(w) = &self.whole { w.borrow_mut().destroy(self.g) } for i in &self.targets { d.destroy_image_view(i.2, None); d.destroy_image(i.0, None); d.free_memory(i.1, None) }
    for p in &self.pipes { d.destroy_pipeline(*p, None) }
    d.destroy_sampler(self.sampler, None); d.destroy_pipeline_layout(self.pl, None); d.destroy_descriptor_pool(self.dpool, None); d.destroy_descriptor_set_layout(self.dsl, None); d.destroy_query_pool(self.qp, None); d.destroy_fence(self.fence, None); d.destroy_fence(self.seen, None); d.free_command_buffers(self.g.pool, &self.cbs);
} } }

fn bufs_addr(b: &[Buf], i: usize) -> u64 { b[i].addr }
/// Bytes of the condensed depth of an atlas.
fn hzb_size(atlas: [u32; 2]) -> u64 { let mut s = atlas.map(|e| e.div_ceil(8) as u64); let mut n = 0; for _ in 0..HZB_LEVELS { n += s[0] * s[1] * 4; s = s.map(|v| v.div_ceil(2)) } n }
/// What the GPU holds of every cluster: the texture coordinates of its corners, then its triangles. Clusters where both are the same share them, as the many poses of a person do.
fn clusters(pack: &Pack) -> (Vec<Meshlet>, Vec<u32>) {
    let (vs, ts): (&[Vertex], &[u32]) = (bytemuck::cast_slice(pack.section(2)), bytemuck::cast_slice(pack.section(3))); let mut lets: Vec<Meshlet> = bytemuck::cast_slice(pack.section(1)).to_vec();
    let mut words: Vec<u32> = Vec::with_capacity(ts.len() * 2); let mut seen: std::collections::HashMap<Vec<u32>, u32> = Default::default();
    for l in &mut lets { let n = l.counts & 255; let all: Vec<u32> = vs[l.verts as usize..][..n as usize].iter().map(|v| v.uv[0] as u32 | (v.uv[1] as u32) << 16).chain(ts[l.tris as usize..][..(l.counts >> 8) as usize].iter().copied()).collect();
        l.tris = n + *seen.entry(all).or_insert_with_key(|all| { let at = words.len() as u32; words.extend(all); at }) }
    (lets, words)
}
/// Instances that are plain opaque closed boxes and big enough to hide things: the bodies of buildings.
pub(crate) fn solid_boxes(pack: &Pack, city: &Scene) -> Vec<u32> {
    let ms: &[crate::pack::Meshlet] = bytemuck::cast_slice(pack.section(1)); let vs: &[crate::pack::Vertex] = bytemuck::cast_slice(pack.section(2)); let ts: &[u32] = bytemuck::cast_slice(pack.section(3)); let mt: &[crate::pack::Material] = bytemuck::cast_slice(pack.section(4));
    let boxy: Vec<bool> = pack.meshes.iter().map(|m| { let l = m.lods[0]; if m.lo[3] != 1.0 || l.tris != 12 { return false } let mut faces = 0u32;
        for c in &ms[l.first as usize..][..l.count as usize] { if mt[c.material as usize].flags & 1 != 0 { return false } for t in &ts[c.tris as usize..][..(c.counts >> 8) as usize] {
            let p = [t & 255, t >> 8 & 255, t >> 16 & 255].map(|i| vs[(c.verts + i) as usize].p); if p.iter().flatten().any(|v| *v != 0 && *v != u16::MAX) || p[0] == p[1] || p[1] == p[2] || p[0] == p[2] { return false }
            match (0..3).find(|a| p[0][*a] == p[1][*a] && p[1][*a] == p[2][*a]) { Some(a) => faces += 1 << (4 * (a * 2 + (p[0][a] != 0) as usize)), None => return false } } }
        faces == 0x222222 }).collect();
    city.instances.iter().enumerate().filter(|(_, o)| boxy[o.mesh as usize] && { let e = pack.meshes[o.mesh as usize].ext; (0..3).all(|a| (0..3).map(|r| o.rows[r][a].powi(2)).sum::<f32>().sqrt() * e[a] >= 2.5) }).map(|(i, _)| i as u32).collect()
}
/// Sorts decals and lights into 8 m cells: (first decal, count, first light, count) into one item list.
fn grid(s: &Scene) -> (Vec<[u32; 4]>, Vec<u32>) {
    if !s.wrap { return (vec![[0; 4]], vec![0]) }
    let n = s.side * 16; let mut lists: Vec<[Vec<u32>; 2]> = vec![Default::default(); n * n]; let mut put = |k: usize, i: u32, tile: u32, x: f64, y: f64, rx: f64, ry: f64| {
        let (x, y) = (x + (tile & 0xffff) as f64 * TILE, y + (tile >> 16) as f64 * TILE); let c = |a: f64| (a / 8.0).floor() as i32;
        for cy in c(y - ry)..=c(y + ry) { for cx in c(x - rx)..=c(x + rx) { if k == 1 { let near = |p: f64, c: i32| (p - (c as f64 * 8.0)).clamp(0.0, 8.0) - (p - (c as f64 * 8.0)); if near(x, cx).hypot(near(y, cy)) > rx { continue } } lists[cy.rem_euclid(n as i32) as usize * n + cx.rem_euclid(n as i32) as usize][k].push(i) } } };
    for (i, d) in s.decals.iter().enumerate() { // the rows are orthogonal: invert them to get the box
        let ax: [[f64; 3]; 3] = std::array::from_fn(|k| { let r = d.rows[k]; let l2 = (0..3).map(|a| (r[a] as f64).powi(2)).sum::<f64>(); std::array::from_fn(|a| r[a] as f64 / l2) });
        let c: [f64; 3] = std::array::from_fn(|a| -(0..3).map(|k| ax[k][a] * d.rows[k][3] as f64).sum::<f64>()); let e = |a: usize| (0..3).map(|k| ax[k][a].abs() * 0.5).sum::<f64>(); put(0, i as u32, d.tile, c[0], c[1], e(0), e(1)) }
    for (i, l) in s.lights.iter().enumerate() { put(1, i as u32, l.tile, l.pos[0] as f64, l.pos[1] as f64, l.radius as f64, l.radius as f64) }
    let (mut cells, mut items) = (vec![[0u32; 4]; n * n], vec![]);
    for (i, l) in lists.iter().enumerate() { let at = (i / n / 16 * s.side + i % n / 16) * 256 + i / n % 16 * 16 + i % n % 16; let a = items.len() as u32; items.extend(&l[0]); let b = items.len() as u32; items.extend(&l[1]); cells[at] = [a, l[0].len() as u32, b, l[1].len() as u32] }
    if items.is_empty() { items.push(0) } (cells, items)
}
