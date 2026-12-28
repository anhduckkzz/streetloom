//! The whole simulator behind one handle: city, traffic, cameras and LiDAR for N worlds.
use crate::{city::{self, Light, Scene}, eyes::{self, EyeCfg, Film, Pose, Solid}, gpu::*, lens::LensCfg, lidar::{Place, Ranger, AIR, SWEEP}, net::Net, pack::Pack, roadside, scene::{self, Rng, NEAR, TILE}, sim::{frame, tyres, Cast, Kind, Sim, POSES}, street::{Cfg, Renderer, Stats, Weather, MOVING}, xodr};
use std::path::PathBuf;

/// A camera on the ego: position (x forward, y left, z up, metres from the ground under the car's centre) and angles in degrees. `size` 0 x 0: that of the `Config`.
#[derive(Clone, Copy, Debug, Default)] pub struct Camera { pub pos: [f64; 3], pub yaw: f64, pub pitch: f64, pub roll: f64, pub fov: f64, pub size: [u32; 2], pub lens: Option<LensCfg>, pub film: Film }
/// Numbers per box, see `Engine::boxes`.
pub const BOX: usize = 20;
#[derive(Clone)] pub struct Config { pub pack: PathBuf, pub worlds: u32, pub cameras: Vec<Camera>, pub w: u32, pub h: u32, pub ss: u32, pub cars: usize, pub people: usize, pub side: usize, /** An OpenDRIVE file to drive on instead of the repeating city. */ pub map: Option<PathBuf>, pub map_seed: u64, pub shadows: bool, /** Sun shadows: 0 whichever suits, 1 shadow maps, 2 ray tracing. */ pub sun: u32, pub shadow_res: u32, pub ao: bool, pub lod_px: f32, pub small_px: f32, pub far: f32, pub rangers: Vec<Ranger>, pub export: bool, pub validate: bool, /** Limit for all GPU memory in MiB, 0 for none. */ pub vram_mib: u32, pub pool_mib: u32, pub full_textures: bool, /** See `street::Cfg`. */ pub list: u32, pub outputs: u32, pub occlusion: bool, /** For tests, see `street::Cfg`. */ pub reference: bool, pub dt: f64, /** The ego slides when it asks too much of its tyres; without, it always follows its wheels. */ pub tyres: bool }
impl Default for Config { fn default() -> Self { Config { pack: "assets/city.lsp".into(), worlds: 1, cameras: surround(), w: 1280, h: 720, ss: 2, cars: 60, people: 60, side: 8, map: None, map_seed: 1, shadows: true, sun: 0, shadow_res: 2048, ao: true, lod_px: 0.7, small_px: 1.5, far: 480.0, rangers: vec![], export: false, validate: false, vram_mib: 0, pool_mib: 128, full_textures: false, list: 0, outputs: 15, occlusion: true, reference: false, dt: 0.05, tyres: false } } }
/// Six cameras around the car, like common driving datasets.
pub fn surround() -> Vec<Camera> { [(1.2, 0.0, 0.0, 70.0), (0.9, 0.5, 55.0, 70.0), (0.9, -0.5, -55.0, 70.0), (-1.2, 0.0, 180.0, 110.0), (0.2, 0.55, 110.0, 70.0), (0.2, -0.55, -110.0, 70.0)].map(|(x, y, yaw, fov)| Camera { pos: [x, y, 1.75], yaw, fov, ..Default::default() }).to_vec() }

struct Eyes { gpu: *mut Gpu, r: Option<Renderer<'static>> }
impl Drop for Eyes { fn drop(&mut self) { self.r = None; unsafe { drop(Box::from_raw(self.gpu)) } } }
pub struct Engine { pub cfg: Config, pub sim: Sim, pub scene: Scene, pub weather: Vec<Weather>, eyes: Option<Eyes>, pub stats: Stats, pub pack: Option<Pack>, /** Everybody at the start of the last step, and which worlds have not moved since they started. */ last: Vec<scene::Instance>, fresh: Vec<bool>, /** Worlds whose last picture was before their start. */ unseen: Vec<bool>, solids: Vec<Option<Solid>>, poses: Vec<Pose>, /** Where the first camera of the first world is, if not on the ego: position, then yaw and pitch in radians. For watching. */ pub watch: Option<([f64; 3], f64, f64)> }
unsafe impl Send for Engine {}

pub fn cast(p: &Pack) -> R<Cast> {
    let car = |n: &str, heavy| -> R<Kind> { let m = p.mesh(&format!("car_{n}"))?; let e = p.meshes[m as usize].ext; Ok(Kind { mesh: m, l: e[0] as f64, w: e[1] as f64 - 0.35, h: e[2] as f64, heavy, wheels: p.wheels(m) }) };
    let mut cars = vec![]; for n in ["sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus"] { cars.push(car(n, false)?) } cars.push(car("truck", true)?); cars.push(car("bus", true)?);
    let mut people = vec![]; for i in 0.. { let v: Vec<u32> = (0..=POSES).map_while(|k| p.mesh(&format!("ped_{i}_{k}")).ok()).collect(); if v.len() <= POSES { break } people.push(v) } if people.is_empty() { return Err("the pack has no pedestrians".into()) }
    let size = people.iter().map(|v| { let e = p.meshes[v[0] as usize].ext; [e[0], e[1], e[2]] }).collect(); Ok(Cast { cars, people, size, signal: [p.mesh("tl_r")?, p.mesh("tl_y")?, p.mesh("tl_g")?] })
}

impl Engine {
    pub fn new(mut cfg: Config) -> R<Engine> {
        if cfg.worlds == 0 || cfg.side < 4 || cfg.side > 64 || !(1..=2).contains(&cfg.ss) || !(cfg.dt > 0.0 && cfg.dt <= 0.2) { return Err("need worlds >= 1, 4 <= side <= 64, ss 1 or 2, 0 < dt <= 0.2".into()) }
        let mut pack = Pack::open(&cfg.pack)?; pack.new_cars()?; let (scene, net) = match &cfg.map { None => (city::build(&pack, cfg.side, cfg.map_seed)?, Net::grid(cfg.side)), Some(f) => { let bad = |e: Box<dyn std::error::Error>| format!("{}: {e}", f.display()); let m = std::fs::read_to_string(f).map_err(|e| bad(e.into())).and_then(|t| xodr::read(&t).map_err(bad))?; for w in &m.warnings { eprintln!("{}: skipped {w}", f.display()) } let net = Net::from_map(&m).map_err(bad)?; let s = roadside::build(&mut pack, &m, &net, cfg.map_seed)?; cfg.side = net.side; (s, net) } }; let mut sim = Sim::new(net, cast(&pack)?, &scene.obstacles, cfg.worlds as usize, cfg.cars, cfg.people, cfg.dt); sim.tyres = cfg.tyres; let weather = vec![Weather::preset(0); cfg.worlds as usize];
        let mut eyes = None; let mut solids: Vec<Option<Solid>> = vec![];
        if !cfg.cameras.is_empty() || !cfg.rangers.is_empty() {
            if cfg.cameras.is_empty() { cfg.cameras.push(Camera { pos: [0.0, 0.0, 1.8], fov: 60.0, ..Default::default() }); (cfg.w, cfg.h, cfg.ss, cfg.outputs) = (16, 16, 1, 0) } // LiDAR or radar only
            let mut marked = vec![]; if cfg.outputs & 128 != 0 { solids = pack.meshes.iter().map(|m| eyes::solid(&pack, m)).collect(); for p in &sim.town.cast.people { for m in p { solids[*m as usize] = solids[p[0] as usize] } } marked = (0..scene.instances.len() as u32).filter(|i| solids[scene.instances[*i as usize].mesh as usize].is_some()).collect() }
            let motion = cfg.outputs & 32 != 0 || cfg.rangers.iter().any(|r| r.radar || r.traits & SWEEP != 0);
            let gpu = Box::into_raw(Box::new(Gpu::new(cfg.validate, true)?)); let mut e = Eyes { gpu, r: None }; let g: &'static Gpu = unsafe { &*gpu };
            let wanted = cfg.shadows && cfg.outputs & 65 != 0; let sun_rays = wanted && match cfg.sun { 1 => false, 2 => { if g.ray.is_none() { return Err("ray-traced shadows need a GPU with ray tracing (VK_KHR_ray_query)".into()) } true } _ => g.ray.is_some() && (!cfg.rangers.is_empty() || cfg.worlds > 1) };
            let c = Cfg { worlds: cfg.worlds, cams: cfg.cameras.len() as u32, w: cfg.w, h: cfg.h, ss: cfg.ss, actors: sim.slots(), far: cfg.far.min(cfg.side as f32 * 64.0 - 30.0), small_px: cfg.small_px, lod_px: cfg.lod_px, shadows: cfg.shadows, shadow_res: cfg.shadow_res, ao: cfg.ao, hide_ego: true, export: cfg.export, pool_mib: cfg.pool_mib, vram_mib: cfg.vram_mib, full_textures: cfg.full_textures, list: cfg.list, outputs: cfg.outputs, eyes: cfg.cameras.iter().map(|c| EyeCfg { w: if c.size[0] == 0 { cfg.w } else { c.size[0] }, h: if c.size[1] == 0 { cfg.h } else { c.size[1] }, lens: c.lens, film: c.film }).collect(), marked, occlusion: cfg.occlusion, sun_rays, motion, reference: cfg.reference };
            let mut r = Renderer::new(g, c, &pack, &scene)?; if !cfg.rangers.is_empty() || sun_rays { r.add_lidar(&cfg.rangers, cfg.dt, &pack, &scene)? } e.r = Some(r); eyes = Some(e);
        }
        let motion = eyes.as_ref().and_then(|e| e.r.as_ref()).is_some_and(|r| r.cfg.motion); let last = vec![scene::Instance::default(); if motion { sim.slots() * sim.worlds.len() } else { 0 }]; let fresh = vec![true; sim.worlds.len()];
        Ok(Engine { cfg, sim, scene, weather, eyes, stats: Stats::default(), pack: Some(pack), last, unseen: fresh.clone(), fresh, solids, poses: vec![], watch: None })
    }
    pub fn gpu(&self) -> Option<&Gpu> { self.eyes.as_ref().map(|e| unsafe { &*e.gpu }) }
    pub fn renderer(&self) -> Option<&Renderer<'static>> { self.eyes.as_ref().and_then(|e| e.r.as_ref()) }
    /// Drops the CPU copy of the asset pack once nothing needs it.
    pub fn forget_pack(&mut self) { self.pack = None }
    pub fn reset(&mut self, world: usize, seed: u64, weather: Option<usize>) { self.sim.reset(world, seed); self.fresh[world] = true; self.unseen[world] = true; self.weather[world] = Weather::preset(weather.unwrap_or_else(|| Rng::new(seed ^ 0xC10D).below(Weather::NAMES.len()))) }
    pub fn step(&mut self, actions: Option<&[f32]>) { for (w, k) in self.sim.worlds.iter_mut().zip(&self.weather) { w.grip = tyres::road_grip(k.wet as f64, k.rain as f64) } if !self.last.is_empty() { self.sim.write(self.scene.objects, &mut self.last); self.fresh.fill(false) } self.sim.step(actions) }
    /// Where everybody in `now` was one step ago, relative to the tile they are in now. Who has just appeared or was moved by hand has not moved.
    fn before(&self, now: &[scene::Instance], out: &mut [[[f32; 4]; 3]]) {
        let (side, n, most) = (self.sim.town.side as i32, self.sim.slots(), 100.0 * self.cfg.dt as f32 + 0.5); let wrap = |d: i32| { let d = d.rem_euclid(side); if d > side / 2 { d - side } else { d } };
        for (i, ((o, a), b)) in out.iter_mut().zip(now).zip(&self.last).enumerate() { *o = a.rows; if self.fresh[i / n] || a.rows[2][2] == 0.0 || b.rows[2][2] == 0.0 || i % n >= n - self.sim.posts() { continue }
            let mut r = b.rows; for k in 0..2 { r[k][3] += wrap((b.tile >> (16 * k) & 0xffff) as i32 - (a.tile >> (16 * k) & 0xffff) as i32) as f32 * TILE as f32 } if (0..3).map(|k| (r[k][3] - a.rows[k][3]).powi(2)).sum::<f32>().sqrt() < most { *o = r } }
    }
    pub fn observe(&mut self, readback: bool) -> R<()> {
        let Some(r) = self.eyes.as_ref().and_then(|e| e.r.as_ref()) else { return Ok(()) }; let c = &r.cfg; let dynamic = r.dynamic(); self.sim.write(self.scene.objects, dynamic); let before = r.before(); if r.cfg.motion { self.before(dynamic, before) } let size = self.sim.town.size; let turn = |a: f64| a.rem_euclid(size).min(size - 1e-6);
        let lights = r.moving(); let cams = c.cams as usize; let mut poses = Vec::with_capacity(cams * self.weather.len());
        let round = !self.sim.town.net.grid; // to 0.06 mm: then positions relative to the camera are exact, and the pieces of a map's ground meet without holes
        for (wi, w) in self.sim.worlds.iter().enumerate() { let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1); let on = |p: [f64; 3]| [turn(e.x + f[0][0] * p[0] + f[1][0] * p[1] + f[2][0] * p[2]), turn(e.y + f[0][1] * p[0] + f[1][1] * p[1] + f[2][1] * p[2]), e.z + f[0][2] * p[0] + f[1][2] * p[1] + f[2][2] * p[2]].map(|v| if round { (v * 16384.0).round() / 16384.0 } else { v });
            let slot = wi * self.sim.slots(); let still = !r.cfg.motion || self.fresh[wi]; let old: [[f64; 3]; 3] = if still { f } else { std::array::from_fn(|k| std::array::from_fn(|a| before[slot][a][k] as f64)) }; let went: [f64; 3] = if still { [0.0; 3] } else { std::array::from_fn(|a| (dynamic[slot].rows[a][3] - before[slot][a][3]) as f64) }; let by = |f: &[[f64; 3]; 3], p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| f[0][a] * p[0] + f[1][a] * p[1] + f[2][a] * p[2]) };
            for (ci, m) in self.cfg.cameras.iter().enumerate() { let a = [m.yaw, m.pitch, m.roll].map(f64::to_radians); let e = &c.eyes[ci]; let tx = (m.fov.to_radians() * 0.5).tan(); let (p, q) = (by(&f, m.pos), by(&old, m.pos));
                poses.push(Pose { pos: on(m.pos), axes: axes_from(&f, a[0], a[1], a[2]), old: axes_from(&old, a[0], a[1], a[2]), moved: std::array::from_fn(|k| p[k] - q[k] + went[k]), focal: [e.w as f64 * 0.5 / tx; 2], seed: Rng::new(w.seed ^ (w.steps as u64) << 40 ^ (ci as u64 + 1) << 32).next() as u32, fresh: self.unseen[wi] }) }
            if let (0, Some((p, yaw, pitch)), Some(q)) = (wi, self.watch, poses.first_mut()) { let a = axes_from(&frame(0.0, 0.0, 0.0), yaw, pitch, 0.0); (q.pos, q.axes, q.old) = ([turn(p[0]), turn(p[1]), p[2]].map(|v| if round { (v * 16384.0).round() / 16384.0 } else { v }), a, a) }
            let l = &mut lights[wi * MOVING..][..MOVING]; l.fill(Light { radius: 0.01, ..Default::default() }); if self.weather[wi].night > 0.0 { for (l, h) in l.iter_mut().zip(self.sim.headlights(wi, MOVING)) { let (x, y) = (turn(h.x), turn(h.y)); let (t, u) = ((x / TILE).floor(), (y / TILE).floor()); *l = Light { pos: [(x - t * TILE) as f32, (y - u * TILE) as f32, (h.z + 0.7) as f32], radius: 42.0, dir: [h.yaw.cos() as f32 * 0.995, h.yaw.sin() as f32 * 0.995, h.slope as f32 - 0.1], cone: 0.84, color: [190.0, 178.0, 150.0], tile: t as u32 | (u as u32) << 16 } } }
        }
        let time: Vec<f32> = self.sim.worlds.iter().map(|w| (w.time % 1000.0) as f32).collect(); let v: Vec<scene::View> = r.plan.slots.iter().map(|s| { let p = &poses[s.world as usize * cams + s.cam as usize]; let e = &c.eyes[s.cam as usize]; let [x, y, z] = p.axes; match r.plan.face(s) {
            None => { let tx = (self.cfg.cameras[s.cam as usize].fov.to_radians() * 0.5).tan(); view_along(p.pos, x, y, z, [tx, tx * e.h as f64 / e.w as f64], [e.w, e.h], [0; 2], c.far, s.world as i32) }
            Some(q) => { let on = |d: [f64; 3], s: f64| -> [f64; 3] { std::array::from_fn(|k| (x[k] * d[0] - y[k] * d[1] + z[k] * d[2]) * s) }; view_along(p.pos, on(q.right, 1.0), on(q.down, -1.0), on(q.fwd, 1.0), q.tan, q.px, [0; 2], c.far, s.world as i32) } } }).collect();
        r.set_cameras(&v, &self.weather, &time, &poses);
        if let Some(l) = &r.lidar {
            let ego: Vec<[f64; 3]> = self.sim.worlds.iter().map(|w| [turn(w.ego.x), turn(w.ego.y), w.ego.z]).collect(); let mut places = vec![];
            for s in &self.cfg.rangers { let axes = turned(s.yaw.to_radians(), s.pitch.to_radians(), s.roll.to_radians()); for (wi, w) in self.sim.worlds.iter().enumerate() {
                let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1); let slot = wi * self.sim.slots(); let old: [[f64; 3]; 3] = if r.cfg.motion { std::array::from_fn(|k| std::array::from_fn(|a| before[slot][a][k] as f64)) } else { f };
                let on = |f: &[[f64; 3]; 3], p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| f[0][a] * p[0] + f[1][a] * p[1] + f[2][a] * p[2]) }; let rows = |f: &[[f64; 3]; 3]| -> [[f32; 3]; 3] { let c = axes.map(|a| on(f, a)); std::array::from_fn(|a| std::array::from_fn(|k| c[k][a] as f32)) };
                let (from, was) = (on(&f, s.pos), on(&old, s.pos)); let k = &self.weather[wi]; let rain = if s.traits & AIR != 0 { k.rain as f64 } else { 0.0 };
                places.push(Place { at: std::array::from_fn(|a| { let q = [e.x, e.y, e.z][a] + from[a]; if a < 2 { turn(q) } else { q } }), from, rows: rows(&f), moved: std::array::from_fn(|a| (from[a] - was[a]) as f32 + if r.cfg.motion { dynamic[slot].rows[a][3] - before[slot][a][3] } else { 0.0 }), old: rows(&old),
                    air: [k.fog + (1.45 * (50.0 * rain).powf(0.64) / 4343.0) as f32, k.rain, k.wet], seed: Rng::new(w.seed ^ (w.steps as u64) << 40).next() as u32 }) } } // 1.45 R^0.64 dB per km, 50 mm per hour at most
            l.update(dynamic, before, &ego, &places);
        }
        self.stats = r.render(readback)?; self.poses = poses; if c.outputs & 255 != 0 { self.unseen.fill(false) } Ok(())
    }
    /// What each camera sees, nearest first, `rows` boxes for each camera, world by world; unused rows are 0. A box: object id, class, the rectangle around its visible pixels (left, top, right,
    /// bottom), number of visible pixels, the rectangle the whole box would fill, then in the car's frame its centre (forward, left, up), length, width, height, heading, then speed and distance to the camera.
    pub fn boxes(&self, rows: usize, out: &mut [f32]) -> R<()> {
        out.fill(0.0); let r = self.renderer().filter(|r| r.cfg.outputs & 128 != 0).ok_or("boxes were not asked for")?; if self.poses.is_empty() { return Err("no picture yet".into()) }
        let (cams, slots, found, now) = (r.cfg.cams as usize, self.sim.slots(), r.found(), r.dynamic().to_vec()); let mut actors = vec![0f64; slots * crate::sim::ACTOR]; let side = self.sim.town.side as i32; let wrap = |d: i32| { let d = d.rem_euclid(side); if d > side / 2 { d - side } else { d } };
        for (wi, w) in self.sim.worlds.iter().enumerate() { self.sim.actors(wi, 0, &mut actors); let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1);
            for ci in 0..cams { let p = &self.poses[wi * cams + ci]; let tile = [p.pos[0], p.pos[1]].map(|v| (v / TILE).floor()); let cam = [p.pos[0] - tile[0] * TILE, p.pos[1] - tile[1] * TILE, p.pos[2]]; let mount = self.cfg.cameras[ci].pos; let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; let mut all: Vec<[f32; BOX]> = vec![];
                for (k, c) in found[(wi * cams + ci) * r.labels..][..r.labels].iter().enumerate().filter(|(_, c)| c[4] > 0) {
                    let o = if k < slots { &now[wi * slots + k] } else { &self.scene.instances[r.cfg.marked[k - slots] as usize] }; let Some(s) = self.solids[o.mesh as usize] else { continue }; let to = [0, 1].map(|a| wrap((o.tile >> (16 * a) & 0xffff) as i32 - tile[a] as i32) as f64 * TILE);
                    let at = |l: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| (0..3).map(|q| o.rows[a][q] as f64 * l[q]).sum::<f64>() + o.rows[a][3] as f64 + if a < 2 { to[a] } else { 0.0 } - cam[a]) }; let pick = |i: usize, a: usize| if i >> a & 1 == 0 { s.lo[a] as f64 } else { s.hi[a] as f64 };
                    let corners: [[f64; 3]; 8] = std::array::from_fn(|i| { let q = at([pick(i, 0), pick(i, 1), pick(i, 2)]); [dot(q, p.axes[0]), -dot(q, p.axes[1]), dot(q, p.axes[2])] }); let mid = at(std::array::from_fn(|a| (s.lo[a] + s.hi[a]) as f64 * 0.5)); let size: [f64; 3] = std::array::from_fn(|q| (0..3).map(|a| (o.rows[a][q] as f64).powi(2)).sum::<f64>().sqrt() * (s.hi[q] - s.lo[q]) as f64);
                    let see = [(65535 - c[0]) as f64, (65535 - c[1]) as f64, c[2] as f64, c[3] as f64]; let full = eyes::outline(&corners, &r.cfg.eyes[ci], r.plan.lenses[ci].as_ref(), p.focal).unwrap_or(see); let full = [full[0].min(see[0]), full[1].min(see[1]), full[2].max(see[2]), full[3].max(see[3])];
                    let far = dot(mid, mid).sqrt(); let x: [f64; 3] = std::array::from_fn(|a| o.rows[a][0] as f64); let yaw = dot(x, f[1]).atan2(dot(x, f[0])); let speed = if k < slots { actors[k * crate::sim::ACTOR + 8] } else { 0.0 };
                    all.push([o.object_id as f64, s.class as f64, see[0], see[1], see[2], see[3], c[4] as f64, full[0], full[1], full[2], full[3], dot(mid, f[0]) + mount[0], dot(mid, f[1]) + mount[1], dot(mid, f[2]) + mount[2], size[0], size[1], size[2], yaw, speed, far].map(|v| v as f32)) }
                all.sort_by(|a, b| a[19].total_cmp(&b[19]).then(a[0].total_cmp(&b[0]))); for (o, b) in out[(wi * cams + ci) * rows * BOX..][..rows * BOX].chunks_exact_mut(BOX).zip(&all) { o.copy_from_slice(b) } } } Ok(())
    }
}
/// Forward, left and up of something turned by these angles, in radians: yaw to the left, pitch up, roll clockwise.
pub fn turned(yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] { let ((sy, cy), (sp, cp), (sr, cr)) = (yaw.sin_cos(), pitch.sin_cos(), roll.sin_cos()); let (l, u) = ([-sy, cy, 0.0], [-cy * sp, -sy * sp, cp]); [[cy * cp, sy * cp, sp], std::array::from_fn(|k| l[k] * cr + u[k] * sr), std::array::from_fn(|k| u[k] * cr - l[k] * sr)] }
/// Pinhole view. Angles in radians: yaw to the left, pitch up, roll clockwise.
pub fn view(pos: [f64; 3], yaw: f64, pitch: f64, roll: f64, fov: f64, w: u32, h: u32, at: [u32; 2], far: f32, world: i32) -> scene::View { view_from(pos, &frame(0.0, 0.0, 0.0), yaw, pitch, roll, fov, w, h, at, far, world) }
/// The same with angles relative to a body whose forward, left and up are `body`.
pub fn view_from(pos: [f64; 3], body: &[[f64; 3]; 3], yaw: f64, pitch: f64, roll: f64, fov: f64, w: u32, h: u32, at: [u32; 2], far: f32, world: i32) -> scene::View {
    let [r, u, f] = axes_from(body, yaw, pitch, roll); let tx = (fov.to_radians() * 0.5).tan(); view_along(pos, r, u, f, [tx, tx * h as f64 / w as f64], [w, h], at, far, world)
}
/// Right, up and forward of a camera on a body whose forward, left and up are `body`.
pub fn axes_from(body: &[[f64; 3]; 3], yaw: f64, pitch: f64, roll: f64) -> [[f64; 3]; 3] {
    let turn = |a: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| body[0][k] * a[0] + body[1][k] * a[1] + body[2][k] * a[2]) }; let ((sy, cy), (sp, cp), (sr, cr)) = (yaw.sin_cos(), pitch.sin_cos(), roll.sin_cos()); let f = [cy * cp, sy * cp, sp]; let r0 = [sy, -cy, 0.0]; let u0 = [-cy * sp, -sy * sp, cp]; let f = turn(f); let (r0, u0) = (turn(r0), turn(u0)); let r: [f64; 3] = std::array::from_fn(|k| r0[k] * cr - u0[k] * sr); let u: [f64; 3] = std::array::from_fn(|k| u0[k] * cr + r0[k] * sr); [r, u, f]
}
/// A view along `f` with half its size as slopes.
pub fn view_along(pos: [f64; 3], r: [f64; 3], u: [f64; 3], f: [f64; 3], [tx, ty]: [f64; 2], [w, h]: [u32; 2], at: [u32; 2], far: f32, world: i32) -> scene::View {
    let t = [(pos[0] / TILE).floor(), (pos[1] / TILE).floor()]; let col = |k: usize| [(r[k] / tx) as f32, (-u[k] / ty) as f32, 0.0, f[k] as f32];
    let plane = |a: [f64; 3], s: f64, t: f64| { let l = (1.0 + t * t).sqrt(); [((t * f[0] - s * a[0]) / l) as f32, ((t * f[1] - s * a[1]) / l) as f32, ((t * f[2] - s * a[2]) / l) as f32, 0.0] }; let v3 = |a: [f64; 3], k: f64, w: f32| [(a[0] * k) as f32, (a[1] * k) as f32, (a[2] * k) as f32, w];
    scene::View { vp: [col(0), col(1), col(2), [0.0, 0.0, NEAR, 0.0]], cam: [(pos[0] - t[0] * TILE) as f32, (pos[1] - t[1] * TILE) as f32, pos[2] as f32, (w as f64 * 0.5 / tx) as f32], cam_tile: [t[0] as i32, t[1] as i32, world, 0], rect: [at[0] as f32, at[1] as f32, w as f32, h as f32], planes: [plane(r, 1.0, tx), plane(r, -1.0, tx), plane(u, 1.0, ty), plane(u, -1.0, ty)], fwd: v3(f, 1.0, far), ray_x: v3(r, tx, 0.0), ray_y: v3(u, ty, 0.0) }
}
