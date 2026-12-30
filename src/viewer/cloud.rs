//! What a LiDAR sees, one turn at a time or gathered along the way, a box round everything that moves, and the lane map. On the CPU, like the voxels.
use std::{collections::HashSet, sync::atomic::{AtomicU64, Ordering::Relaxed}};
use streetloom::{engine::{Engine, Thing}, lidar::{Ranger, AIR, BOUNCE, MATERIAL, OWN, WAVE}, net::wrap, sim::frame};

/// Gathers a map: every beam of its own height, and nothing of the car itself.
pub fn sensor() -> Ranger { Ranger { range: 90.0, reach: 90.0, ..Ranger::lidar(96, 1024, -24.0, 14.0) } }
/// The 64 beams of the LiDAR that most recordings on the road were made with, with all that a real one adds: circles on the ground, the car in the middle, shadows, lost and stray points.
pub fn live() -> Ranger { Ranger { beams: (0..32).map(|i| 2.0 - i as f32 / 3.0).chain((0..32).map(|i| -8.83 - i as f32 / 2.0)).collect(), steps: 2048, range: 120.0, reach: 70.0, noise: 0.02, drop: 0.03, traits: MATERIAL | AIR | OWN | BOUNCE | WAVE, near: 0.3, cone: [3.0, 1.5], stray: 1e-4, grain: 0.004, jitter: 0.01, ..Ranger::lidar(64, 2048, 0.0, 0.0) } }
const NIGHT: u32 = 0x10141b;
/// Points further than this from the car are forgotten; a cell keeps one of them.
const KEEP: f64 = 160.0; const CELL: f64 = 0.11; const MOST: usize = 2_600_000;

/// Something to look at from: a place, and right, up and forward; `lens`: pixels per unit of slope.
#[derive(Clone, Copy)] pub struct Eye { pub at: [f64; 3], pub axes: [[f64; 3]; 3], pub lens: f64, pub mid: [f64; 2] }
impl Eye {
    fn see(&self, p: [f64; 3]) -> [f64; 3] { let d = [p[0] - self.at[0], p[1] - self.at[1], p[2] - self.at[2]]; self.axes.map(|a| a[0] * d[0] + a[1] * d[1] + a[2] * d[2]) }
}
#[derive(Clone, Copy)] struct Point { at: [f32; 3], light: f32, class: u8, id: u32 }
#[derive(Default)] pub struct Cloud { still: Vec<Point>, cells: HashSet<[i32; 3]>, now: Vec<Point>, last: Option<[f64; 3]>, /** Where the car is, counted from the start: the city repeats, this does not. */ here: [f64; 3], turn: [[f64; 3]; 3], since: usize }

/// A colour of its own for every object.
pub fn own(id: u32) -> u32 { let h = id.wrapping_mul(0x9E37_79B1); let h = h ^ h >> 15; let hue = (h & 1023) as f32 / 1024.0 * 6.0; let v = 0.72 + (h >> 10 & 255) as f32 / 255.0 * 0.28; let s = 0.5 + (h >> 18 & 255) as f32 / 255.0 * 0.4;
    [5.0, 3.0, 1.0].iter().fold(0, |c, n| { let k = (n + hue) % 6.0; c << 8 | (v * (1.0 - s * k.min(4.0 - k).clamp(0.0, 1.0)) * 255.0) as u32 }) }
/// Things that can be counted have a shade of their own of the colour of their class, everything else the colour of its class.
pub fn panoptic(class: u8, id: u32, colour: fn(u8) -> u32) -> u32 { let c = colour(class); if !(matches!(class, 7 | 8 | 12..=19)) { return c } let h = id.wrapping_mul(0x9E37_79B1) ^ id.wrapping_mul(0x85EB_CA6B) >> 13; [16, 8, 0].iter().fold(0, |o, s| { let v = (c >> s & 255) as i32 + (h >> s & 127) as i32 - 24; o << 8 | v.clamp(0, 255) as u32 }) }
/// The colours of the light that came back: dark surfaces blue, light ones green to yellow, paint and signs red.
fn glow(v: f32) -> u32 { const C: [[f32; 3]; 6] = [[52.0, 78.0, 200.0], [40.0, 140.0, 235.0], [45.0, 205.0, 190.0], [120.0, 220.0, 90.0], [245.0, 205.0, 60.0], [240.0, 80.0, 50.0]]; let t = v.clamp(0.0, 1.0).sqrt() * 5.0; let i = (t as usize).min(4); let k = t - i as f32; (0..3).fold(0, |o, a| o << 8 | (C[i][a] + (C[i + 1][a] - C[i][a]) * k) as u32) }
/// The colours of a height, from blue on the ground to yellow above.
fn tall(z: f32) -> u32 { let t = (z / 12.0).clamp(0.0, 1.0); let m = |a: f32, b: f32, c: f32| { let v = if t < 0.4 { a + (b - a) * t / 0.4 } else { b + (c - b) * (t - 0.4) / 0.6 }; v as u32 }; m(60.0, 40.0, 255.0) << 16 | m(90.0, 190.0, 225.0) << 8 | m(190.0, 180.0, 90.0) }

impl Cloud {
    /// Takes in the sweep that was just measured. `keep`: what stands still stays for the map, else only this one sweep is shown.
    pub fn add(&mut self, e: &Engine, keep: bool) {
        let Some(l) = e.renderer().and_then(|r| r.scan()) else { return }; if l.sensors.is_empty() { return } let g = &e.sim.worlds[0].ego; let size = e.sim.town.size; let p = [g.x, g.y, g.z];
        if let Some(q) = self.last { let d = [wrap(p[0] - q[0], size), wrap(p[1] - q[1], size), p[2] - q[2]]; if d[0].hypot(d[1]) > 6.0 { *self = Cloud::default() } else { for a in 0..3 { self.here[a] += d[a] } } }
        self.last = Some(p); self.turn = frame(g.yaw, g.tilt().0, g.tilt().1); self.now.clear(); let f = self.turn; let m = l.sensors[0].pos; // points count from the sensor, everything else from the car
        for (q, t) in l.points().chunks_exact(4).zip(l.tags().chunks_exact(2)) {
            if q[3] <= 0.0 { continue } let class = t[0] as u8; let w: [f64; 3] = std::array::from_fn(|a| self.here[a] + (0..3).map(|k| f[k][a] * (q[k] as f64 + m[k])).sum::<f64>()); let v = Point { at: w.map(|v| v as f32), light: q[3], class, id: t[1] };
            // What can drive or walk away is shown where it is now.
            if !keep || matches!(class, 12..=19) { self.now.push(v); continue } if self.still.len() < MOST && self.cells.insert(w.map(|v| (v / CELL).floor() as i32)) { self.still.push(v) } }
        self.since += 1; if self.since % 240 == 0 { let h = self.here; let near = |p: &Point| (p.at[0] as f64 - h[0]).hypot(p.at[1] as f64 - h[1]) < KEEP; let n = self.still.len(); self.still.retain(near); if self.still.len() < n { self.cells = self.still.iter().map(|p| p.at.map(|v| (v as f64 / CELL).floor() as i32)).collect() } }
    }
    /// An eye `away` metres from the car that looks at it; `yaw` and `pitch` in the car's frame.
    pub fn eye(&self, wide: usize, high: usize, yaw: f64, pitch: f64, away: f64) -> Eye { let ((s, c), (z, l)) = (yaw.sin_cos(), pitch.sin_cos()); let axes = [[s, -c, 0.0], [-c * z, -s * z, l], [c * l, s * l, z]]; let at = std::array::from_fn(|a| -axes[2][a] * away + if a == 2 { 1.0 } else { 0.0 }); Eye { at, axes, lens: wide as f64 * 0.8, mid: [wide as f64 * 0.5, high as f64 * 0.5] } }
    /// `image`: 1 height, 2 class, 3 object, 4 class and object, else the light that came back. `eye` is in the car's frame.
    pub fn draw(&self, px: &mut [u32], wide: usize, eye: &Eye, image: usize, colour: fn(u8) -> u32) {
        let high = px.len() / wide; let deep: Vec<AtomicU64> = (0..px.len()).map(|_| AtomicU64::new(u64::MAX)).collect(); let f = self.turn; let (h, floor) = (self.here, self.here[2] as f32);
        let to = |a: [f64; 3]| -> [f64; 3] { std::array::from_fn(|k| (0..3).map(|i| f[i][k] * a[i]).sum()) }; let ax = eye.axes.map(to); let at = to(eye.at); let at: [f64; 3] = std::array::from_fn(|k| at[k] + h[k]);
        let base: [[f32; 4]; 3] = std::array::from_fn(|i| { let a = ax[i]; [a[0] as f32, a[1] as f32, a[2] as f32, -(a[0] * at[0] + a[1] * at[1] + a[2] * at[2]) as f32] }); let (lens, mx, my) = (eye.lens as f32, eye.mid[0] as f32, eye.mid[1] as f32);
        let paint = |v: &[Point]| for p in v {
            let q = base.map(|b| b[0] * p.at[0] + b[1] * p.at[1] + b[2] * p.at[2] + b[3]); if q[2] < 0.5 { continue } let (x, y) = (mx + q[0] / q[2] * lens, my - q[1] / q[2] * lens); if x < 0.0 || y < 0.0 || x >= wide as f32 || y >= high as f32 { continue }
            let c = match image { 1 => tall(p.at[2] - floor), 2 => colour(p.class), 3 => own(p.id), 4 => panoptic(p.class, p.id, colour), _ => glow(p.light) };
            let c = [16, 8, 0].iter().fold(0u32, |o, s| o << 8 | ((c >> s & 255) * 4 / 5 + 50).min(255)); let key = (q[2] * 256.0) as u64; let v = key << 32 | c as u64; let (x, y) = (x as usize, y as usize); let r = if q[2] < 14.0 { 3 } else if q[2] < 60.0 { 2 } else { 1 };
            for y in y..(y + r).min(high) { for x in x..(x + r).min(wide) { deep[y * wide + x].fetch_min(v, Relaxed); } } };
        let lanes = std::thread::available_parallelism().map_or(4, |n| n.get()); std::thread::scope(|job| { for part in self.still.chunks(self.still.len().div_ceil(lanes).max(1)) { job.spawn(|| paint(part)); } for part in self.now.chunks(self.now.len().div_ceil(lanes).max(1)) { job.spawn(|| paint(part)); } });
        // A darker edge where something further away begins behind a point: without it a cloud has no depth.
        let rows = high.div_ceil(lanes).max(1); let deep = &deep; std::thread::scope(|job| for (k, part) in px.chunks_mut(rows * wide).enumerate() { job.spawn(move || for (i, o) in part.iter_mut().enumerate() {
            let i = k * rows * wide + i; let v = deep[i].load(Relaxed); if v == u64::MAX { *o = NIGHT; continue } let z = (v >> 32) as f32; let mut s = 0.0; for j in [i.wrapping_sub(2), i + 2, i.wrapping_sub(2 * wide), i + 2 * wide] { if let Some(n) = deep.get(j) { let n = n.load(Relaxed); if n != u64::MAX { s += (z / ((n >> 32) as f32).max(1.0) - 1.0).clamp(0.0, 0.12) } } }
            let k = (256.0 * (-s * 4.5).exp()) as u32; let c = v as u32; *o = (c >> 16 & 255) * k >> 8 << 16 | (c >> 8 & 255) * k >> 8 << 8 | (c & 255) * k >> 8 }); });
    }
}

/// What lies over a picture. `depth`: metres along the view for every pixel, to hide what is behind something.
pub struct Over<'a> { pub px: &'a mut [u32], pub wide: usize, pub depth: Option<&'a [f32]>, pub eye: Eye }
impl Over<'_> {
    /// A line between two places in the car's frame.
    pub fn line(&mut self, a: [f64; 3], b: [f64; 3], rgb: u32, thick: i32) {
        let (mut p, mut q) = (self.eye.see(a), self.eye.see(b)); let near = 0.3; if p[2] < near && q[2] < near { return } if p[2] < near { let t = (near - p[2]) / (q[2] - p[2]); p = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t) } else if q[2] < near { let t = (near - q[2]) / (p[2] - q[2]); q = std::array::from_fn(|k| q[k] + (p[k] - q[k]) * t) }
        let high = (self.px.len() / self.wide) as i32; let on = |p: [f64; 3]| [self.eye.mid[0] + p[0] / p[2] * self.eye.lens, self.eye.mid[1] - p[1] / p[2] * self.eye.lens]; let (u, v) = (on(p), on(q)); let d = [v[0] - u[0], v[1] - u[1]]; let n = d[0].abs().max(d[1].abs()).ceil().max(1.0);
        // Only the part inside the picture.
        let (mut from, mut to) = (0f64, 1f64); for (k, most) in [(0, self.wide as f64), (1, high as f64)] { if d[k].abs() < 1e-9 { if u[k] < 0.0 || u[k] > most { return } continue } let (s, t) = ((0.0 - u[k]) / d[k], (most - u[k]) / d[k]); from = from.max(s.min(t)); to = to.min(s.max(t)) } if from >= to { return }
        for i in (from * n) as i64..=(to * n) as i64 { let t = i as f64 / n; let z = 1.0 / ((1.0 - t) / p[2] + t / q[2]); let (x, y) = ((u[0] + d[0] * t) as i32, (u[1] + d[1] * t) as i32); let (dx, dy) = if d[0].abs() > d[1].abs() { (0, 1) } else { (1, 0) };
            for w in 0..thick { let (x, y) = (x + dx * (w - thick / 2), y + dy * (w - thick / 2)); if x < 0 || y < 0 || x >= self.wide as i32 || y >= high { continue } let i = y as usize * self.wide + x as usize; let behind = self.depth.is_some_and(|m| m[i] > 0.0 && (m[i] as f64) < z * 0.985 - 0.12);
                let k = if behind { 48 } else { 256 }; let o = &mut self.px[i]; *o = [16, 8, 0].iter().fold(0, |c, s| c << 8 | ((*o >> s & 255) * (256 - k) + (rgb >> s & 255) * k) >> 8) } }
    }
    pub fn thing(&mut self, t: &Thing, rgb: u32) {
        let (s, c) = (t.yaw as f64).sin_cos(); let h = t.size.map(|v| v as f64 * 0.5); let m = t.mid.map(f64::from); let p: [[f64; 3]; 8] = std::array::from_fn(|i| { let g = |a: usize| if i >> a & 1 == 0 { -h[a] } else { h[a] }; [m[0] + c * g(0) - s * g(1), m[1] + s * g(0) + c * g(1), m[2] + g(2)] });
        for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] { self.line(p[a], p[b], rgb, 2) }
        // Which way it faces.
        if t.size[0] > 1.2 { self.line([m[0], m[1], m[2] - h[2]], [m[0] + c * (h[0] + 1.0), m[1] + s * (h[0] + 1.0), m[2] - h[2]], rgb, 2) }
    }
    /// The lane map: 0 middle of a lane, 1 line between lanes, 2 between directions, 3 edge, 4 way through a junction, 5 crossing, 6 stop line.
    pub fn lanes(&mut self, lines: &[(u32, u32, Vec<[f32; 3]>)]) { for (kind, _, at) in lines { let (rgb, thick) = [(0x3f8cff, 1), (0xf4f6f8, 2), (0xffc21a, 2), (0xff5a5a, 2), (0x35c8b4, 1), (0xd48cff, 2), (0xff3df2, 3)][*kind as usize % 7]; for w in at.windows(2) { let up = |p: [f32; 3]| [p[0] as f64, p[1] as f64, p[2] as f64 + 0.05]; self.line(up(w[0]), up(w[1]), rgb, thick) } } }
}

#[cfg(test)] mod tests {
    use super::*;
    use streetloom::engine::Config;
    /// Points, boxes and picture come from different places: they must agree. Needs a GPU and the city data.
    #[test] fn points_lie_in_their_boxes() {
        let Some(pack) = std::env::var_os("STREETLOOM_PACK") else { return }; let mut e = Engine::new(Config { pack: pack.into(), rangers: vec![sensor()], outputs: 143, ..Config::default() }).unwrap(); e.reset(0, 3, Some(0)); let mut c = Cloud::default();
        for _ in 0..60 { e.step(None); e.observe(true).unwrap(); c.add(&e, true) } let things = e.things(0, 40.0).unwrap(); let f = c.turn; let (mut inside, mut all) = (0, 0);
        for p in &c.now { let Some(t) = things.iter().find(|t| t.id == p.id) else { continue }; let d: [f64; 3] = std::array::from_fn(|a| p.at[a] as f64 - c.here[a]); let q = f.map(|a| a[0] * d[0] + a[1] * d[1] + a[2] * d[2]); let g = [q[0] - t.mid[0] as f64, q[1] - t.mid[1] as f64, q[2] - t.mid[2] as f64]; let (s, k) = (t.yaw as f64).sin_cos();
            let g = [g[0] * k + g[1] * s, g[1] * k - g[0] * s, g[2]]; all += 1; if (0..3).all(|a| g[a].abs() < t.size[a] as f64 * 0.5 + 0.12) { inside += 1 } }
        assert!(all > 500 && inside * 100 > all * 97, "{inside} of {all}")
    }
}
