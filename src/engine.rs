//! The whole simulator behind one handle: city, traffic, cameras and LiDAR for N worlds.
use crate::{city::{self, Light, Scene}, eyes::{self, EyeCfg, Film, Pose, Solid}, gpu::*, lens::LensCfg, lidar::{Place, Ranger, Voxels, AIR, SWEEP}, net::{wrap, Net, Obb}, trees, figures::{self, figures, spill::{frames, Frame}, RIDERS, STROKES}, pack::Pack, roadside, scene::{self, Rng, NEAR, TILE}, sim::{falls::Rider, frame, tyres, Cast, Kind, Sim, World, POSES}, street::{Cfg, Renderer, Stats, Weather, MOVING}, xodr};
use std::{collections::HashMap, path::PathBuf};

/// A camera on the ego: position (x forward, y left, z up, metres from the ground under the car's centre) and angles in degrees. `size` 0 x 0: that of the `Config`.
#[derive(Clone, Copy, Debug, Default)] pub struct Camera { pub pos: [f64; 3], pub yaw: f64, pub pitch: f64, pub roll: f64, pub fov: f64, pub size: [u32; 2], pub lens: Option<LensCfg>, pub film: Film, /** Seconds the shutter stays open; 0 for a picture without blur. */ pub shutter: f64 }
impl Camera { fn eye(&self, w: u32, h: u32, dt: f64) -> EyeCfg { let or = |a: u32, b: u32| if a == 0 { b } else { a }; EyeCfg { w: or(self.size[0], w), h: or(self.size[1], h), lens: self.lens, film: Film { blur: (self.shutter / dt) as f32, ..self.film } } } }
/// Numbers per box, see `Engine::boxes`.
pub const BOX: usize = 20;
#[derive(Clone)] pub struct Config { pub pack: PathBuf, pub worlds: u32, pub cameras: Vec<Camera>, pub w: u32, pub h: u32, pub ss: u32, pub cars: usize, pub people: usize, pub side: usize, /** An OpenDRIVE file to drive on instead of the repeating city. */ pub map: Option<PathBuf>, pub map_seed: u64, pub shadows: bool, /** Sun shadows: 0 whichever suits, 1 shadow maps, 2 ray tracing. */ pub sun: u32, pub shadow_res: u32, pub ao: bool, /** Indirect light, see `street::Cfg`. */ pub bounce: bool, pub lod_px: f32, pub small_px: f32, pub far: f32, pub rangers: Vec<Ranger>, /** What fills the space round the ego. */ pub voxels: Option<Voxels>, pub export: bool, pub validate: bool, /** Limit for all GPU memory in MiB, 0 for none. */ pub vram_mib: u32, pub pool_mib: u32, pub full_textures: bool, /** See `street::Cfg`. */ pub list: u32, pub outputs: u32, pub occlusion: bool, /** For tests, see `street::Cfg`. */ pub reference: bool, pub dt: f64, /** The ego slides when it asks too much of its tyres; without, it always follows its wheels. */ pub tyres: bool }
impl Default for Config { fn default() -> Self { Config { pack: "assets/city.lsp".into(), worlds: 1, cameras: surround(), w: 1280, h: 720, ss: 2, cars: 60, people: 60, side: 8, map: None, map_seed: 1, shadows: true, sun: 0, shadow_res: 2048, ao: true, bounce: true, lod_px: 0.7, small_px: 1.5, far: 480.0, rangers: vec![], voxels: None, export: false, validate: false, vram_mib: 0, pool_mib: 128, full_textures: false, list: 0, outputs: 15, occlusion: true, reference: false, dt: 0.05, tyres: false } } }
/// Six cameras around the car, like common driving datasets.
pub fn surround() -> Vec<Camera> { [(1.2, 0.0, 0.0, 70.0), (0.9, 0.5, 55.0, 70.0), (0.9, -0.5, -55.0, 70.0), (-1.2, 0.0, 180.0, 110.0), (0.2, 0.55, 110.0, 70.0), (0.2, -0.55, -110.0, 70.0)].map(|(x, y, yaw, fov)| Camera { pos: [x, y, 1.75], yaw, fov, ..Default::default() }).to_vec() }

struct Eyes { gpu: *mut Gpu, r: Option<Renderer<'static>> }
impl Drop for Eyes { fn drop(&mut self) { self.r = None; unsafe { drop(Box::from_raw(self.gpu)) } } }
/// A moment of one world: everything that decides what happens next, and where everybody was one step before.
pub struct Moment { world: World, weather: Weather, last: Vec<scene::Instance>, fresh: bool, /** Its last picture: whether that was before its start, of which world, and when. */ seen: (bool, usize, u64) }
pub struct Engine { moments: std::collections::HashMap<u32, Moment>, named: u32, /** Pictures taken so far, of all worlds at once. */ looks: u64, /** `watch` in the last picture, and the step it was taken. */ watched: Option<([f64; 3], f64, f64, u32)>, lines: std::sync::OnceLock<Vec<crate::net::Line>>, pub cfg: Config, pub sim: Sim, pub scene: Scene, pub weather: Vec<Weather>, eyes: Option<Eyes>, pub stats: Stats, pub pack: Option<Pack>, /** Everybody at the start of the last step, and which worlds have not moved since they started. */ last: Vec<scene::Instance>, fresh: Vec<bool>, /** Worlds whose last picture was before their start. */ unseen: Vec<bool>, /** The traffic lights on the arms of posts, by mesh. */ on_arm: HashMap<u32, Solid>, solids: Vec<Option<Solid>>, poses: Vec<Pose>, /** Where the first camera of the first world is, if not on the ego: position, then yaw and pitch in radians. For watching. */ pub watch: Option<([f64; 3], f64, f64)> }
unsafe impl Send for Engine {}

/// What a car cannot drive through, besides parked cars: buildings with their shop fronts, lamp posts, trunks, street furniture and the posts of traffic lights.
fn solids(p: &Pack, city: &Scene, net: &Net) -> Vec<Obb> {
    let mut body = vec![false; city.instances.len()]; for i in crate::street::solid_boxes(p, city) { body[i as usize] = true }
    let mut v: Vec<Obb> = city.instances.iter().zip(body).filter_map(|(i, body)| {
        let m = &p.meshes[i.mesh as usize]; let is = |s: &str| m.name.starts_with(s.as_bytes()); let post = if is("lamp_") { 0.14 } else if is("tree_") { 0.18 } else { 0.0 }; if !body && post == 0.0 && !((is("k_") || is("w_")) && !is("k_wet") || is("shop_") || m.name.windows(3).any(|w| w == b"_g_")) { return None }
        let size = |a: usize| (0..3).map(|r| (i.rows[r][a] as f64).powi(2)).sum::<f64>().sqrt(); let mid: [f64; 3] = std::array::from_fn(|a| if post > 0.0 { 0.0 } else { m.lo[a] as f64 + 0.5 * m.ext[a] as f64 }); let at = |r: usize, l: [f64; 3]| (0..3).map(|a| i.rows[r][a] as f64 * l[a]).sum::<f64>() + i.rows[r][3] as f64;
        let (x, y) = (at(0, mid) + (i.tile & 0xffff) as f64 * TILE, at(1, mid) + (i.tile >> 16) as f64 * TILE); let low = at(2, [mid[0], mid[1], m.lo[2] as f64]); if low > net.stand(x, y, low)? + 0.6 || net.ground(x, y).is_some_and(|g| g.1) { return None }
        let half = |a: usize| if post > 0.0 { post * size(0) } else { 0.5 * m.ext[a] as f64 * size(a) + if body { 0.1 } else { 0.0 } }; Some(Obb { x, y, z: low, yaw: (i.rows[1][0] as f64).atan2(i.rows[0][0] as f64), hx: half(0), hy: half(1) }) }).collect();
    v.extend(net.posts.iter().map(|q| Obb { x: q.x, y: q.y, z: q.z, yaw: q.yaw, hx: 0.12, hy: 0.12 })); v
}
pub fn cast(p: &Pack) -> R<Cast> {
    let car = |n: &str, share: f64| -> R<Kind> { let m = p.mesh(&format!("car_{n}"))?; let e = p.meshes[m as usize].ext; Ok(Kind { mesh: m, l: e[0] as f64, w: e[1] as f64 - crate::sim::MIRRORS, h: e[2] as f64, heavy: share > 0.0, share, wheels: p.wheels(m), bike: None }) };
    let mut cars = vec![]; for n in ["sedan", "coupe", "hatch", "wagon", "suv", "mini", "taxi", "pickup", "van", "minibus"] { cars.push(car(n, 0.0)?) } cars.push(car("truck", 0.03)?); cars.push(car("bus", 0.03)?);
    for n in ["crossover", "esuv", "bigsuv", "offroad", "compact", "hothatch", "fastback", "saloon", "classic", "boxy", "mpv", "panel", "kei", "minitruck"] { cars.push(car(n, 0.0)?) } cars.push(car("school", 0.015)?); cars.push(car("box", 0.025)?); let heavy = cars.len();   // new ones go at the end: the numbers are used from outside
    let mut people = vec![]; for i in 0.. { let v: Vec<u32> = (0..=POSES).map_while(|k| p.mesh(&format!("ped_{i}_{k}")).ok()).collect(); if v.len() <= POSES { break } let half: Option<Vec<_>> = (0..POSES).map(|k| p.mesh(&format!("half_{i}_{k}")).ok()).collect();
        people.push(if let Some(half) = half {
            v[..POSES].iter().zip(half).flat_map(|(&frame, next)| [frame, next]).chain([v[POSES]]).collect()
        } else { v }) } if people.is_empty() { return Err("the pack has no pedestrians".into()) }
    let adults = people.iter().zip(0..).take_while(|(_, i)| *i < 8 || p.mesh("ride_0_0").is_err()).count(); let mut riders = vec![];
    let run = |name: String, frames: Vec<Frame>| frames.into_iter().enumerate().map_while(|(k, f)| Some((p.mesh(&format!("{name}_{k}")).ok()?, f))).collect::<Vec<_>>();
    let falls = people.iter().enumerate().map(|(i, v)| { let m = &p.meshes[*v.last().unwrap() as usize]; run(format!("fall_{i}"), frames(i >= adults, figures::grown(i, m.lo[2] + m.ext[2]), false)) }).collect();
    for (i, (who, size)) in RIDERS.iter().enumerate() { let strokes: Vec<u32> = (0..STROKES).map_while(|k| p.mesh(&format!("ride_{i}_{k}")).ok()).collect(); let Some(m) = strokes.first().copied() else { break }; let e = p.meshes[m as usize].ext; let size = *size as f64; cars.push(Kind { mesh: m, l: e[0] as f64, w: e[1] as f64, h: e[2] as f64, heavy: false, share: 0.0, wheels: [0.34 * size, 1.06 * size, 0.03 * size, 0.25], bike: Some(i as u8) }); let spill = run(format!("spill_{i}"), frames(*who >= adults, size as f32, true)); riders.push(Rider { strokes, alone: [p.mesh(&format!("bike_{i}_0"))?, p.mesh(&format!("bike_{i}_1"))?], who: *who as u8, spill}) }
    let size = people.iter().map(|v| { let e = p.meshes[v[0] as usize].ext; [e[0], e[1], e[2]] }).collect(); let shapes = cars.iter().enumerate().map(|(i, k)| if i >= heavy { crate::sim::body::boxed(0.5 * k.l, 0.5 * k.w) } else { crate::sim::body::outline(&p.at_height(k.mesh, 0.25, if k.heavy { 1.2 } else { 0.85 })) }).collect(); Ok(Cast { cars, shapes, people, adults, falls, riders, size, boat: p.mesh("boat_0").ok(), signal: [p.mesh("tl_r")?, p.mesh("tl_y")?, p.mesh("tl_g")?] })
}

impl Engine {
    pub fn new(mut cfg: Config) -> R<Engine> {
        if cfg.worlds == 0 || cfg.side < 4 || cfg.side > 64 || !(1..=2).contains(&cfg.ss) || !(cfg.dt > 0.0 && cfg.dt <= 0.2) { return Err("need worlds >= 1, 4 <= side <= 64, ss 1 or 2, 0 < dt <= 0.2".into()) }
        let mut pack = Pack::open(&cfg.pack)?; pack.new_cars()?; city::facade_parts(&mut pack)?; trees::fuller(&mut pack)?; figures(&mut pack)?; let (mut scene, mut net) = match &cfg.map { None => (city::build(&pack, cfg.side, cfg.map_seed)?, Net::grid(cfg.side)), Some(f) => { let bad = |e: Box<dyn std::error::Error>| format!("{}: {e}", f.display()); let m = std::fs::read_to_string(f).map_err(|e| bad(e.into())).and_then(|t| xodr::read(&t).map_err(bad))?; for w in &m.warnings { eprintln!("{}: skipped {w}", f.display()) } let net = Net::from_map(&m).map_err(bad)?; let s = roadside::build(&mut pack, &m, &net, cfg.map_seed)?; cfg.side = net.side; (s, net) } }; net.land = scene.land.take(); net.ferries = std::mem::take(&mut scene.ferries); let more = solids(&pack, &scene, &net); scene.obstacles.extend(more); let mut sim = Sim::new(net, cast(&pack)?, &scene.obstacles, cfg.worlds as usize, cfg.cars, cfg.people, cfg.dt); sim.tyres = cfg.tyres; let weather = vec![Weather::preset(0); cfg.worlds as usize];
        let mut eyes = None; let mut solids: Vec<Option<Solid>> = vec![]; let mut on_arm: HashMap<u32, Solid> = HashMap::new();
        let scans = !cfg.rangers.is_empty() || cfg.voxels.is_some(); if !cfg.cameras.is_empty() || scans {
            if cfg.cameras.is_empty() { cfg.cameras.push(Camera { pos: [0.0, 0.0, 1.8], fov: 60.0, ..Default::default() }); (cfg.w, cfg.h, cfg.ss, cfg.outputs) = (16, 16, 1, 0) } // LiDAR or radar only
            let mut marked = vec![]; if cfg.outputs & 128 != 0 { solids = pack.meshes.iter().map(|m| eyes::solid(&pack, m)).collect(); for p in &sim.town.cast.people { for m in p { solids[*m as usize] = solids[p[0] as usize] } } for r in &sim.town.cast.riders { for m in &r.strokes { solids[*m as usize] = solids[r.strokes[0] as usize] } } for m in sim.town.cast.signal { let [low, high] = eyes::lights(&pack, &pack.meshes[m as usize]); solids[m as usize] = low; on_arm.extend(high.map(|h| (m, h))) } marked = (0..scene.instances.len() as u32).filter(|i| solids[scene.instances[*i as usize].mesh as usize].is_some()).collect() }
            let motion = cfg.outputs & 32 != 0 || cfg.rangers.iter().any(|r| r.radar || r.traits & SWEEP != 0);
            let gpu = Box::into_raw(Box::new(Gpu::new(cfg.validate, true)?)); let mut e = Eyes { gpu, r: None }; let g: &'static Gpu = unsafe { &*gpu };
            let wanted = cfg.shadows && cfg.outputs & 65 != 0; let sun_rays = wanted && match cfg.sun { 1 => false, 2 => { if g.ray.is_none() { return Err("ray-traced shadows need a GPU with ray tracing (VK_KHR_ray_query)".into()) } true } _ => g.ray.is_some() && (scans || cfg.worlds > 1) };
            let c = Cfg { worlds: cfg.worlds, cams: cfg.cameras.len() as u32, w: cfg.w, h: cfg.h, ss: cfg.ss, actors: sim.slots(), posts: [sim.posts() as u32, sim.all_posts() as u32], far: cfg.far.min(cfg.side as f32 * 64.0 - 30.0), small_px: cfg.small_px, lod_px: cfg.lod_px, shadows: cfg.shadows, shadow_res: cfg.shadow_res, ao: cfg.ao, bounce: cfg.bounce, hide_ego: true, export: cfg.export, pool_mib: cfg.pool_mib, vram_mib: cfg.vram_mib, full_textures: cfg.full_textures, list: cfg.list, outputs: cfg.outputs, eyes: cfg.cameras.iter().map(|c| c.eye(cfg.w, cfg.h, cfg.dt)).collect(), marked, occlusion: cfg.occlusion, sun_rays, motion, reference: cfg.reference };
            let mut r = Renderer::new(g, c, &pack, &scene)?; if scans || sun_rays { r.add_lidar(&cfg.rangers, cfg.voxels, cfg.dt, &pack, &scene)? } e.r = Some(r); eyes = Some(e);
        }
        let motion = eyes.as_ref().and_then(|e| e.r.as_ref()).is_some_and(|r| r.cfg.motion); let last = vec![scene::Instance::default(); if motion { sim.slots() * sim.worlds.len() } else { 0 }]; let fresh = vec![true; sim.worlds.len()];
        Ok(Engine { moments: Default::default(), named: 0, looks: 0, lines: Default::default(), cfg, sim, scene, weather, eyes, stats: Stats::default(), pack: Some(pack), last, unseen: fresh.clone(), fresh, solids, on_arm, poses: vec![], watch: None, watched: None })
    }
    pub fn gpu(&self) -> Option<&Gpu> { self.eyes.as_ref().map(|e| unsafe { &*e.gpu }) }
    pub fn renderer(&self) -> Option<&Renderer<'static>> { self.eyes.as_ref().and_then(|e| e.r.as_ref()) }
    /// Other cameras for all worlds, from the next picture on. The world goes on as it was. Needs the pack, see `forget_pack`.
    pub fn set_cameras(&mut self, cameras: Vec<Camera>, w: u32, h: u32) -> R<()> {
        let pack = self.pack.as_ref().ok_or("the asset pack is gone")?; let eyes = self.eyes.as_mut().ok_or("this engine draws nothing")?; let old = eyes.r.take().ok_or("this engine draws nothing")?; let mut c = old.cfg.clone(); drop(old);
        (c.w, c.h, c.cams) = (w, h, cameras.len() as u32); c.eyes = cameras.iter().map(|k| k.eye(w, h, self.cfg.dt)).collect(); (c.outputs, c.motion) = (self.cfg.outputs, self.cfg.outputs & 32 != 0 || self.cfg.rangers.iter().any(|r| r.radar || r.traits & SWEEP != 0)); let rays = c.sun_rays;
        let g: &'static Gpu = unsafe { &*eyes.gpu }; let mut r = Renderer::new(g, c, pack, &self.scene)?; if !self.cfg.rangers.is_empty() || self.cfg.voxels.is_some() || rays { r.add_lidar(&self.cfg.rangers, self.cfg.voxels, self.cfg.dt, pack, &self.scene)? }
        let n = if r.cfg.motion { self.sim.slots() * self.sim.worlds.len() } else { 0 }; if self.last.len() != n { self.last = vec![scene::Instance::default(); n]; self.fresh.fill(true) } eyes.r = Some(r); (self.cfg.cameras, self.cfg.w, self.cfg.h) = (cameras, w, h); self.unseen.fill(true); self.watch = None; self.watched = None; Ok(())
    }
    /// Drops the CPU copy of the asset pack once nothing needs it.
    pub fn forget_pack(&mut self) { self.pack = None }
    pub fn reset(&mut self, world: usize, seed: u64, weather: Option<usize>) { self.sim.reset(world, seed); self.fresh[world] = true; self.unseen[world] = true; self.weather[world] = Weather::preset(weather.unwrap_or_else(|| Rng::new(seed ^ 0xC10D).below(Weather::NAMES.len()))) }
    pub fn step(&mut self, actions: Option<&[f32]>) { for (w, k) in self.sim.worlds.iter_mut().zip(&self.weather) { w.grip = tyres::road_grip(k.wet as f64, k.rain as f64) } if !self.last.is_empty() { self.sim.write(self.scene.objects, &mut self.last); self.fresh.fill(false) } self.sim.step(actions) }
    /// Keeps the present of a world under a number, for `put_back`.
    pub fn keep(&mut self, world: usize) -> R<u32> {
        let w = self.sim.worlds.get(world).ok_or("no such world")?.clone(); let n = self.sim.slots(); let last = if self.last.is_empty() { vec![] } else { self.last[world * n..][..n].to_vec() };
        self.named = self.named % 0x7fff_ffff + 1; self.moments.insert(self.named, Moment { world: w, weather: self.weather[world], last, fresh: self.fresh[world], seen: (self.unseen[world], world, self.looks) }); Ok(self.named)
    }
    /// Makes a kept moment the present of a world, the one it came from or another.
    pub fn put_back(&mut self, moment: u32, world: usize) -> R<()> {
        if world >= self.sim.worlds.len() { return Err("no such world".into()) } let n = self.sim.slots(); let m = self.moments.get(&moment).ok_or("this moment is gone")?;
        self.sim.worlds[world].clone_from(&m.world); self.weather[world] = m.weather; if !m.last.is_empty() { self.last[world * n..][..n].copy_from_slice(&m.last) } self.fresh[world] = m.fresh; self.unseen[world] = m.seen.0 || (m.seen.1, m.seen.2) != (world, self.looks); Ok(())
    }
    pub fn forget(&mut self, moment: u32) { self.moments.remove(&moment); }
    /// Where everybody in `now` was one step ago, relative to the tile they are in now. Who has just appeared or was moved by hand has not moved.
    fn before(&self, now: &[scene::Instance], out: &mut [[[f32; 4]; 3]]) {
        let (side, n, most) = (self.sim.town.side as i32, self.sim.slots(), 100.0 * self.cfg.dt as f32 + 0.5); let wrap = |d: i32| { let d = d.rem_euclid(side); if d > side / 2 { d - side } else { d } };
        for (i, ((o, a), b)) in out.iter_mut().zip(now).zip(&self.last).enumerate() { *o = a.rows; if self.fresh[i / n] || a.rows[2][2] == 0.0 || b.rows[2][2] == 0.0 || i % n >= n - self.sim.posts() { continue }
            // Who begins to fall is drawn from the trunk from now on, and who is up again from the feet.
            let mut r = b.rows; match (self.sim.town.first(a.mesh & 0xfff), self.sim.town.first(b.mesh & 0xfff)) { (Some(g), None) => { let flip = if crate::sim::falls::left(&a.rows) { 1.0 } else { -1.0 }; let on = |v: [f32; 3], w: f32| -> [f32; 3] { std::array::from_fn(|k| (0..3).map(|j| b.rows[k][j] * if j == 1 { flip * v[j] } else { v[j] }).sum::<f32>() + w * b.rows[k][3]) }; let c: [[f32; 3]; 4] = std::array::from_fn(|j| if j < 3 { on([g.r[0][j], g.r[1][j], g.r[2][j]], 0.0) } else { on(g.at, 1.0) }); r = std::array::from_fn(|k| std::array::from_fn(|j| c[j][k])) } (None, Some(_)) => continue, _ => {} }
            for k in 0..2 { r[k][3] += wrap((b.tile >> (16 * k) & 0xffff) as i32 - (a.tile >> (16 * k) & 0xffff) as i32) as f32 * TILE as f32 } if (0..3).map(|k| (r[k][3] - a.rows[k][3]).powi(2)).sum::<f32>().sqrt() < most { *o = r } }
    }
    /// The part of the lane map within `radius` metres of the own car of a world: kind, lane or crossing, and points forward, left and up from the car. Lines that leave the circle and come back are cut.
    pub fn lanes(&self, world: usize, radius: f64) -> R<Vec<(u32, u32, Vec<[f32; 3]>)>> {
        let g = &self.sim.worlds.get(world).ok_or("no such world")?.ego; let size = self.sim.town.size; let lines = self.lines.get_or_init(|| self.sim.town.net.lines()); let f = frame(g.yaw, g.tilt().0, g.tilt().1); let mut out = vec![];
        for l in lines { let a = l.at[0]; let far = 2.05 * l.at.len() as f64 + radius + 40.0; if wrap(a[0] - g.x, size).hypot(wrap(a[1] - g.y, size)) > far { continue } let mut run: Vec<[f32; 3]> = vec![]; let mut last = [f64::NAN; 2];
            for p in &l.at { let d = [wrap(p[0] - g.x, size), wrap(p[1] - g.y, size), p[2] - g.z]; if d[0].hypot(d[1]) > radius || !last[0].is_nan() && (d[0] - last[0]).hypot(d[1] - last[1]) > 60.0 { if run.len() > 1 { out.push((l.kind as u32, l.id, std::mem::take(&mut run))) } run.clear(); last = [f64::NAN; 2]; if d[0].hypot(d[1]) > radius { continue } }
                last = [d[0], d[1]]; run.push(std::array::from_fn(|k| (f[k][0] * d[0] + f[k][1] * d[1] + f[k][2] * d[2]) as f32)) }
            if run.len() > 1 { out.push((l.kind as u32, l.id, run)) } }
        Ok(out)
    }
    pub fn observe(&mut self, readback: bool) -> R<()> {
        let Some(r) = self.eyes.as_ref().and_then(|e| e.r.as_ref()) else { return Ok(()) }; self.looks += 1; let c = &r.cfg; let dynamic = r.dynamic(); self.sim.write(self.scene.objects, dynamic); let before = r.before(); if r.cfg.motion { self.before(dynamic, before) } let size = self.sim.town.size; let turn = |a: f64| a.rem_euclid(size).min(size - 1e-6);
        let lights = r.moving(); let cams = c.cams as usize; let mut poses = Vec::with_capacity(cams * self.weather.len());
        let round = !self.sim.town.net.grid; // to 0.06 mm: then positions relative to the camera are exact, and the pieces of a map's ground meet without holes
        for (wi, w) in self.sim.worlds.iter().enumerate() { let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1); let on = |p: [f64; 3]| [turn(e.x + f[0][0] * p[0] + f[1][0] * p[1] + f[2][0] * p[2]), turn(e.y + f[0][1] * p[0] + f[1][1] * p[1] + f[2][1] * p[2]), e.z + e.sway.lift + f[0][2] * p[0] + f[1][2] * p[1] + f[2][2] * p[2]].map(|v| if round { (v * 16384.0).round() / 16384.0 } else { v });
            let slot = wi * self.sim.slots(); let still = !r.cfg.motion || self.fresh[wi]; let old: [[f64; 3]; 3] = if still { f } else { std::array::from_fn(|k| std::array::from_fn(|a| before[slot][a][k] as f64)) }; let went: [f64; 3] = if still { [0.0; 3] } else { std::array::from_fn(|a| (dynamic[slot].rows[a][3] - before[slot][a][3]) as f64) }; let by = |f: &[[f64; 3]; 3], p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| f[0][a] * p[0] + f[1][a] * p[1] + f[2][a] * p[2]) };
            for (ci, m) in self.cfg.cameras.iter().enumerate() { let a = [m.yaw, m.pitch, m.roll].map(f64::to_radians); let e = &c.eyes[ci]; let tx = (m.fov.to_radians() * 0.5).tan(); let (p, q) = (by(&f, m.pos), by(&old, m.pos));
                poses.push(Pose { pos: on(m.pos), axes: axes_from(&f, a[0], a[1], a[2]), old: axes_from(&old, a[0], a[1], a[2]), moved: std::array::from_fn(|k| p[k] - q[k] + went[k]), focal: [e.w as f64 * 0.5 / tx; 2], seed: Rng::new(w.seed ^ (w.steps as u64) << 40 ^ (ci as u64 + 1) << 32).next() as u32, fresh: self.unseen[wi] }) }
            if let (0, Some((p, yaw, pitch)), Some(q)) = (wi, self.watch, poses.first_mut()) { let a = axes_from(&frame(0.0, 0.0, 0.0), yaw, pitch, 0.0); (q.pos, q.axes, q.old, q.moved) = ([turn(p[0]), turn(p[1]), p[2]].map(|v| if round { (v * 16384.0).round() / 16384.0 } else { v }), a, a, [0.0; 3]);
                if let Some((b, y, t, at)) = self.watched { let n = w.steps.wrapping_sub(at) as f64; let d = [wrap(p[0] - b[0], size), wrap(p[1] - b[1], size), p[2] - b[2]]; let r = wrap(yaw - y, std::f64::consts::TAU); if (1.0..=8.0).contains(&n) && d.iter().all(|d| d.abs() < 2.0 * n) && r.abs() < 0.2 * n { q.moved = d.map(|d| d / n); q.old = axes_from(&frame(0.0, 0.0, 0.0), yaw - r / n, pitch - (pitch - t) / n, 0.0) } } }
            let l = &mut lights[wi * MOVING..][..MOVING]; l.fill(Light { radius: 0.01, ..Default::default() }); if self.weather[wi].night > 0.0 { for (l, h) in l.iter_mut().zip(self.sim.headlights(wi, MOVING)) { let (x, y) = (turn(h.x), turn(h.y)); let (t, u) = ((x / TILE).floor(), (y / TILE).floor()); *l = Light { pos: [(x - t * TILE) as f32, (y - u * TILE) as f32, (h.z + 0.7) as f32], radius: 42.0, dir: [h.yaw.cos() as f32 * 0.995, h.yaw.sin() as f32 * 0.995, h.slope as f32 - 0.1], cone: 0.84, color: [190.0, 178.0, 150.0], tile: t as u32 | (u as u32) << 16 } } }
        }
        let time: Vec<f32> = self.sim.worlds.iter().map(|w| (w.time % 1000.0) as f32).collect(); let v: Vec<scene::View> = r.plan.slots.iter().map(|s| { let p = &poses[s.world as usize * cams + s.cam as usize]; let e = &c.eyes[s.cam as usize]; let [x, y, z] = p.axes; match r.plan.face(s) {
            None => { let tx = (self.cfg.cameras[s.cam as usize].fov.to_radians() * 0.5).tan(); view_along(p.pos, x, y, z, [tx, tx * e.h as f64 / e.w as f64], [e.w, e.h], [0; 2], c.far, s.world as i32) }
            Some(q) => { let on = |d: [f64; 3], s: f64| -> [f64; 3] { std::array::from_fn(|k| (x[k] * d[0] - y[k] * d[1] + z[k] * d[2]) * s) }; view_along(p.pos, on(q.right, 1.0), on(q.down, -1.0), on(q.fwd, 1.0), q.tan, q.px, [0; 2], c.far, s.world as i32) } } }).collect();
        r.set_cameras(&v, &self.weather, &time, &poses);
        if r.lidar.is_some() {
            let ego: Vec<[f64; 3]> = self.sim.worlds.iter().map(|w| [turn(w.ego.x), turn(w.ego.y), w.ego.z]).collect(); let mut places = vec![];
            let middle = Ranger { pos: [0.0; 3], ..Ranger::lidar(1, 1, 0.0, 0.0) };
            for s in self.cfg.rangers.iter().chain(self.cfg.voxels.iter().map(|_| &middle)) { let axes = turned(s.yaw.to_radians(), s.pitch.to_radians(), s.roll.to_radians()); for (wi, w) in self.sim.worlds.iter().enumerate() {
                let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1); let slot = wi * self.sim.slots(); let old: [[f64; 3]; 3] = if r.cfg.motion { std::array::from_fn(|k| std::array::from_fn(|a| before[slot][a][k] as f64)) } else { f };
                let on = |f: &[[f64; 3]; 3], p: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| f[0][a] * p[0] + f[1][a] * p[1] + f[2][a] * p[2]) }; let rows = |f: &[[f64; 3]; 3]| -> [[f32; 3]; 3] { let c = axes.map(|a| on(f, a)); std::array::from_fn(|a| std::array::from_fn(|k| c[k][a] as f32)) };
                let (from, was) = (on(&f, s.pos), on(&old, s.pos)); let k = &self.weather[wi]; let rain = if s.traits & AIR != 0 { k.rain as f64 } else { 0.0 };
                places.push(Place { at: std::array::from_fn(|a| { let q = [e.x, e.y, e.z][a] + from[a]; if a < 2 { turn(q) } else { q } }), from, rows: rows(&f), moved: std::array::from_fn(|a| (from[a] - was[a]) as f32 + if r.cfg.motion { dynamic[slot].rows[a][3] - before[slot][a][3] } else { 0.0 }), old: rows(&old),
                    air: [k.fog + (1.45 * (50.0 * rain).powf(0.64) / 4343.0) as f32, k.rain, k.wet], seed: Rng::new(w.seed ^ (w.steps as u64) << 40).next() as u32 }) } } // 1.45 R^0.64 dB per km, 50 mm per hour at most
            r.trace(dynamic, before, &ego, &places)?;
        }
        self.stats = r.render(readback)?; self.poses = poses; self.watched = self.watch.map(|(p, yaw, pitch)| (p, yaw, pitch, self.sim.worlds[0].steps)); if c.outputs & 255 != 0 { self.unseen.fill(false) } Ok(())
    }
    /// What each camera sees, nearest first, `rows` boxes for each camera, world by world; unused rows are 0. A box: object id, class, the rectangle around its visible pixels (left, top, right,
    /// bottom), number of visible pixels, the rectangle the whole box would fill, then in the car's frame its centre (forward, left, up), length, width, height, heading, then speed and distance to the camera.
    pub fn boxes(&self, rows: usize, out: &mut [f32]) -> R<()> {
        out.fill(0.0); let r = self.renderer().filter(|r| r.cfg.outputs & 128 != 0).ok_or("boxes were not asked for")?; if self.poses.is_empty() { return Err("no picture yet".into()) }
        let (cams, slots, found, now) = (r.cfg.cams as usize, self.sim.slots(), r.found(), r.dynamic().to_vec()); let mut actors = vec![0f64; slots * crate::sim::ACTOR]; let side = self.sim.town.side as i32; let wrap = |d: i32| { let d = d.rem_euclid(side); if d > side / 2 { d - side } else { d } };
        for (wi, w) in self.sim.worlds.iter().enumerate() { self.sim.actors(wi, 0, &mut actors); let e = &w.ego; let f = frame(e.yaw, e.tilt().0, e.tilt().1);
            for ci in 0..cams { let p = &self.poses[wi * cams + ci]; let tile = [p.pos[0], p.pos[1]].map(|v| (v / TILE).floor()); let cam = [p.pos[0] - tile[0] * TILE, p.pos[1] - tile[1] * TILE, p.pos[2]]; let mount = self.cfg.cameras[ci].pos; let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; let mut all: Vec<[f32; BOX]> = vec![];
                for (k, c) in found[(wi * cams + ci) * r.labels..][..r.labels].iter().enumerate().filter(|(_, c)| c[4] > 0) {
                    let still = slots + r.cfg.marked.len(); let arm = k >= still; let k = if arm { k - still + slots - self.sim.posts() } else { k };      // a light on an arm belongs to one of the last slots
                    let o = if k < slots { &now[wi * slots + k] } else { &self.scene.instances[r.cfg.marked[k - slots] as usize] }; let m = if k < slots { o.mesh & 0xfff } else { o.mesh }; let Some(s) = (if arm { self.on_arm.get(&m).copied() } else { self.solids[m as usize] }) else { continue }; let to = [0, 1].map(|a| wrap((o.tile >> (16 * a) & 0xffff) as i32 - tile[a] as i32) as f64 * TILE);
                    let at = |l: [f64; 3]| -> [f64; 3] { std::array::from_fn(|a| (0..3).map(|q| o.rows[a][q] as f64 * l[q]).sum::<f64>() + o.rows[a][3] as f64 + if a < 2 { to[a] } else { 0.0 } - cam[a]) }; let pick = |i: usize, a: usize| if i >> a & 1 == 0 { s.lo[a] as f64 } else { s.hi[a] as f64 };
                    let corners: [[f64; 3]; 8] = std::array::from_fn(|i| { let q = at([pick(i, 0), pick(i, 1), pick(i, 2)]); [dot(q, p.axes[0]), -dot(q, p.axes[1]), dot(q, p.axes[2])] }); let mid = at(std::array::from_fn(|a| (s.lo[a] + s.hi[a]) as f64 * 0.5)); let size: [f64; 3] = std::array::from_fn(|q| (0..3).map(|a| (o.rows[a][q] as f64).powi(2)).sum::<f64>().sqrt() * (s.hi[q] - s.lo[q]) as f64);
                    let see = [(65535 - c[0]) as f64, (65535 - c[1]) as f64, c[2] as f64, c[3] as f64]; let full = eyes::outline(&corners, &r.cfg.eyes[ci], r.plan.lenses[ci].as_ref(), p.focal).unwrap_or(see); let full = [full[0].min(see[0]), full[1].min(see[1]), full[2].max(see[2]), full[3].max(see[3])];
                    let far = dot(mid, mid).sqrt(); let x: [f64; 3] = std::array::from_fn(|a| o.rows[a][0] as f64); let up = o.rows[2][2] as f64 / (0..3).map(|a| (o.rows[a][2] as f64).powi(2)).sum::<f64>().sqrt();
                    // Who lies on the ground gets an upright box round the lying body, as in the usual datasets.
                    let size = if up > 0.8 { size } else { let l = x[0].hypot(x[1]).max(1e-9); let (f, s) = ([x[0] / l, x[1] / l, 0.0], [-x[1] / l, x[0] / l, 0.0]); [f, s, [0.0, 0.0, 1.0]].map(|d| { let v: [f64; 8] = std::array::from_fn(|i| dot(at([pick(i, 0), pick(i, 1), pick(i, 2)]), d)); v.iter().fold(f64::MIN, |a, b| a.max(*b)) - v.iter().fold(f64::MAX, |a, b| a.min(*b)) }) }; let yaw = dot(x, f[1]).atan2(dot(x, f[0])); let speed = if k < slots { actors[k * crate::sim::ACTOR + 8] } else { 0.0 };
                    all.push([o.object_id as f64 + if arm { self.sim.all_posts() as f64 } else { 0.0 }, s.class as f64, see[0], see[1], see[2], see[3], c[4] as f64, full[0], full[1], full[2], full[3], dot(mid, f[0]) + mount[0], dot(mid, f[1]) + mount[1], dot(mid, f[2]) + mount[2], size[0], size[1], size[2], yaw, speed, far].map(|v| v as f32)) }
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
