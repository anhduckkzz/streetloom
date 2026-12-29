//! World state: one shared static city plus per-world dynamic actors and cameras.
//! Every position is stored relative to a 128 m tile, so precision does not depend on map size.
use bytemuck::{Pod, Zeroable};

pub const TILE: f64 = 128.0;
pub const NEAR: f32 = 0.1;

#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Instance { pub rows: [[f32; 4]; 3], pub tile: u32, pub mesh: u32, pub material: u32, pub object_id: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Material { pub class: u32, pub flags: u32, pub graph: u32, pub seed: u32, pub params: [f32; 4], pub tex: [u32; 4] }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct View {
    pub vp: [[f32; 4]; 4], pub cam: [f32; 4], pub cam_tile: [i32; 4], pub rect: [f32; 4],
    pub planes: [[f32; 4]; 4], pub fwd: [f32; 4], pub ray_x: [f32; 4], pub ray_y: [f32; 4],
}
const _: () = assert!(size_of::<Instance>() == 64 && size_of::<Material>() == 48 && size_of::<View>() == 224);

#[derive(Clone)] pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed) }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn range(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.f() }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

// Class ids of the semantic image; the full list is in python/streetloom/__init__.py.
#[derive(Clone, Copy)] #[repr(u32)]
pub enum Mat { Terrain, Road, Line, Sidewalk, BuildA, BuildB, BuildC, Roof, Trunk, Leaf, Pole, Lamp, CarA, CarB, CarC, Glass, Person }
pub fn materials() -> Vec<Material> {
    let m = |class, flags, c: [f32; 3]| Material { class, flags, params: [c[0], c[1], c[2], 0.0], ..Default::default() };
    vec![
        m(10, 0, [0.30, 0.36, 0.20]), m(1, 0, [0.17, 0.17, 0.18]), m(24, 0, [0.75, 0.75, 0.70]), m(2, 0, [0.45, 0.44, 0.42]),
        m(3, 1, [0.52, 0.40, 0.32]), m(3, 1, [0.55, 0.54, 0.50]), m(3, 1, [0.38, 0.42, 0.48]), m(3, 0, [0.35, 0.33, 0.32]),
        m(9, 0, [0.22, 0.15, 0.10]), m(9, 0, [0.13, 0.28, 0.09]), m(6, 0, [0.28, 0.28, 0.30]), m(6, 0, [0.70, 0.68, 0.55]),
        m(14, 0, [0.55, 0.08, 0.07]), m(14, 0, [0.08, 0.16, 0.42]), m(14, 0, [0.62, 0.62, 0.62]), m(14, 0, [0.06, 0.07, 0.09]),
        m(12, 0, [0.55, 0.30, 0.18]),
    ]
}

/// A box: world centre, size and yaw, split into tile + local offset.
pub fn make_box(c: [f64; 3], s: [f64; 3], yaw: f64, mat: Mat, object_id: u32) -> Instance {
    let (tx, ty) = ((c[0] / TILE).floor(), (c[1] / TILE).floor());
    let (sn, cs) = yaw.sin_cos();
    Instance {
        rows: [
            [(cs * s[0]) as f32, (-sn * s[1]) as f32, 0.0, (c[0] - tx * TILE) as f32],
            [(sn * s[0]) as f32, (cs * s[1]) as f32, 0.0, (c[1] - ty * TILE) as f32],
            [0.0, 0.0, s[2] as f32, c[2] as f32],
        ],
        tile: tx as u32 | (ty as u32) << 16, mesh: 0, material: mat as u32, object_id,
    }
}

/// A mesh at a world position with uniform scale and yaw. `material` holds the colour seed.
pub fn place(p: [f64; 3], scale: f64, yaw: f64, mesh: u32, object_id: u32) -> Instance {
    let mut i = make_box(p, [scale; 3], yaw, Mat::Road, object_id);
    (i.mesh, i.material) = (mesh, object_id);
    i
}

pub const LANES: [f64; 4] = [3.75, 7.25, 10.75, 14.25]; // two lanes each way, parking on both edges
pub const ROAD: f64 = 18.0;

pub struct City { pub instances: Vec<Instance>, pub side: usize, pub objects: u32 }

impl City {
    /// Adds whole tiles until the city holds at least `target` instances.
    pub fn new(target: usize, seed: u64) -> City {
        let avg = { let mut v = vec![]; let mut o = 0; for i in 0..4 { tile(&mut v, &mut o, i, 0, seed) } v.len() / 4 };
        let side = ((target as f64 / avg as f64).sqrt().ceil() as usize).max(3);
        let (mut v, mut o) = (Vec::with_capacity(target + target / 8), 1u32);
        for y in 0..side { for x in 0..side { tile(&mut v, &mut o, x, y, seed) } }
        City { instances: v, side, objects: o }
    }
}

fn tile(v: &mut Vec<Instance>, obj: &mut u32, tx: usize, ty: usize, seed: u64) {
    let mut r = Rng::new(seed ^ ((tx as u64) << 32 | ty as u64).wrapping_mul(0xD6E8FEB86659FD93));
    let (ox, oy) = (tx as f64 * TILE, ty as f64 * TILE);
    let mut put = |x: f64, y: f64, z0: f64, s: [f64; 3], yaw: f64, m: Mat, o: u32| v.push(make_box([ox + x, oy + y, z0 + s[2] * 0.5], s, yaw, m, o));
    let mut id = || { let o = *obj; *obj += 1; o };
    put(64.0, 64.0, -0.35, [TILE, TILE, 0.3], 0.0, Mat::Terrain, id());
    put(64.0, ROAD / 2.0, -0.2, [TILE, ROAD, 0.2], 0.0, Mat::Road, id());
    put(ROAD / 2.0, (TILE + ROAD) / 2.0, -0.2, [ROAD, TILE - ROAD, 0.2], 0.0, Mat::Road, id());
    for k in 0..14 {
        let a = ROAD + 4.0 + k as f64 * 8.0;
        if a > TILE - 3.0 { break }
        for l in [2.0, 5.5, 9.0, 12.5, 16.0] {
            let len = if l == 9.0 { 7.9 } else { 3.0 };
            put(a, l, -0.01, [len, 0.14, 0.02], 0.0, Mat::Line, id());
            put(l, a, -0.01, [0.14, len, 0.02], 0.0, Mat::Line, id());
        }
    }
    let (b0, b1) = (ROAD, TILE); // block interior
    let mid = (b0 + b1) * 0.5;
    put(mid, b0 + 1.75, -0.1, [b1 - b0, 3.5, 0.25], 0.0, Mat::Sidewalk, id());
    put(mid, b1 - 1.75, -0.1, [b1 - b0, 3.5, 0.25], 0.0, Mat::Sidewalk, id());
    put(b0 + 1.75, mid, -0.1, [3.5, b1 - b0 - 7.0, 0.25], 0.0, Mat::Sidewalk, id());
    put(b1 - 1.75, mid, -0.1, [3.5, b1 - b0 - 7.0, 0.25], 0.0, Mat::Sidewalk, id());
    let (n, lot) = (5, (b1 - b0 - 9.0) / 5.0);
    for i in 0..n { for j in 0..n {
        let (x, y) = (b0 + 4.5 + (i as f64 + 0.5) * lot, b0 + 4.5 + (j as f64 + 0.5) * lot);
        let (w, d) = (r.range(0.72, 0.94) * lot, r.range(0.72, 0.94) * lot);
        let h = if r.f() < 0.2 { r.range(24.0, 60.0) } else { r.range(6.0, 22.0) };
        let (o, m) = (id(), [Mat::BuildA, Mat::BuildB, Mat::BuildC][r.below(3)]);
        put(x, y, -0.05, [w, d, h], 0.0, m, o);
        put(x + r.range(-2.0, 2.0), y + r.range(-2.0, 2.0), h - 0.05, [w * 0.35, d * 0.3, r.range(1.0, 3.0)], 0.0, Mat::Roof, o);
    } }
    for k in 0..10 {
        let a = b0 + 6.0 + k as f64 * 10.5;
        for (x, y) in [(a, b0 + 1.0), (a, b1 - 1.0), (b0 + 1.0, a), (b1 - 1.0, a)] {
            let (o, h, w, yaw) = (id(), r.range(2.2, 3.2), r.range(2.0, 3.4), r.range(0.0, 1.5));
            put(x, y, 0.1, [0.28, 0.28, h + 0.3], yaw, Mat::Trunk, o);
            put(x, y, 0.1 + h, [w, w, w * 0.8], yaw, Mat::Leaf, o);
            put(x, y, 0.1 + h + w * 0.7, [w * 0.6, w * 0.6, w * 0.6], yaw + 0.6, Mat::Leaf, o);
        }
    }
    for k in 0..5 {
        let a = b0 + 11.0 + k as f64 * 21.0;
        for (x, y, dx, dy) in [(a, b0 + 0.4, 0.0, -1.0), (a, b1 - 0.4, 0.0, 1.0), (b0 + 0.4, a, -1.0, 0.0), (b1 - 0.4, a, 1.0, 0.0)] {
            let o = id();
            put(x, y, 0.1, [0.16, 0.16, 7.0], 0.0, Mat::Pole, o);
            put(x + dx, y + dy, 7.0, [0.12 + 2.0 * f64::abs(dx), 0.12 + 2.0 * f64::abs(dy), 0.1], 0.0, Mat::Pole, o);
            put(x + 2.0 * dx, y + 2.0 * dy, 6.85, [0.5, 0.5, 0.14], 0.0, Mat::Lamp, o);
        }
    }
    for k in 0..15 {
        let a = b0 + 5.0 + k as f64 * 7.0;
        for (x, y, yaw) in [(a, 1.0, 0.0), (a, 17.0, 0.0), (1.0, a, 1.5707963), (17.0, a, 1.5707963)] {
            if r.f() > 0.6 || a > b1 - 4.0 { continue }
            let (o, m) = (id(), [Mat::CarA, Mat::CarB, Mat::CarC][r.below(3)]);
            put(x, y, 0.25, [4.4, 1.75, 0.75], yaw, m, o);
            put(x, y, 1.0, [2.3, 1.5, 0.55], yaw, Mat::Glass, o);
        }
    }
}

struct Actor { x: f64, y: f64, vx: f64, vy: f64, scale: f64, person: bool, mat: Mat }
pub struct Traffic { actors: Vec<Actor>, egos: Vec<[f64; 4]>, id_base: u32, per_world: usize }

impl Traffic {
    /// Placeholder traffic: constant-speed actors on lanes, no interaction. Boxes per actor: 2.
    pub fn new(side: usize, id_base: u32, worlds: usize, actors: usize, people: f64, seed: u64) -> Traffic {
        let mut out = Vec::with_capacity(worlds * actors);
        let mut egos = vec![];
        for w in 0..worlds {
            let mut r = Rng::new(seed.wrapping_add(w as u64 * 7919)); // each world has its own seed
            let (ti, tj) = (1 + r.below(side - 2), 1 + r.below(side - 2));
            let ego = [ti as f64 * TILE + r.range(30.0, 60.0), tj as f64 * TILE + LANES[0], 8.0, 0.0];
            egos.push(ego);
            // Actors sharing a lane share its speed and start in different slots, so they never overlap there.
            // Cars on crossing roads still pass through each other.
            let mut taken = std::collections::HashSet::new();
            let mut tries = 0;
            while taken.len() < actors {
                tries += 1;
                assert!(tries < actors * 200, "too many actors for this city");
                let person = r.f() < people;
                let along_x = r.f() < 0.5;
                let span = 1 + 2 * (side / 2).min(2);
                let pick = |t: usize, r: &mut Rng| (t + r.below(span)).saturating_sub(span / 2).min(side - 1);
                let s = (if along_x { ego[0] } else { ego[1] }) + r.range(-220.0, 220.0);
                let slot = if person { 1.5 } else { 7.0 };
                let s = (s.clamp(8.0, side as f64 * TILE - 8.0) / slot).floor() * slot;
                let lane = r.below(4);
                let (mut row, mut offs, mut sp) = (pick(if along_x { tj } else { ti }, &mut r), LANES[lane], 0.0);
                if person { offs = ROAD + 2.2 + 0.4 * (lane & 1) as f64 }
                // keep the ego lane free
                if along_x && !person && lane == 0 && row == tj { row = (tj + 1) % side }
                let key = (along_x, person, row, if person { lane & 1 } else { lane });
                if !taken.insert((key, (s / slot) as i64)) { continue }
                let mut lr = Rng::new(seed ^ (w as u64) << 32 ^ ((key.0 as u64) << 20 | (key.1 as u64) << 19 | (row as u64) << 4 | key.3 as u64));
                sp += if person { lr.range(0.6, 1.6) } else { lr.range(5.0, 12.0) };
                let fwd = if person { key.3 == 0 } else if along_x { lane < 2 } else { lane >= 2 };
                let sp = if fwd { sp } else { -sp };
                let scale = r.range(0.93, 1.07);
                let c = row as f64 * TILE + offs;
                let mat = if person { Mat::Person } else { [Mat::CarA, Mat::CarB, Mat::CarC][r.below(3)] };
                out.push(if along_x { Actor { x: s, y: c, vx: sp, vy: 0.0, scale, person, mat } } else { Actor { x: c, y: s, vx: 0.0, vy: sp, scale, person, mat } });
            }
        }
        Traffic { actors: out, egos, id_base, per_world: actors }
    }
    pub fn step(&mut self, dt: f64, limit: f64) {
        for a in &mut self.actors {
            a.x = (a.x + a.vx * dt).rem_euclid(limit);
            a.y = (a.y + a.vy * dt).rem_euclid(limit);
        }
        for e in &mut self.egos { e[0] = (e[0] + e[2] * dt).rem_euclid(limit) }
    }
    pub fn boxes_per_world(&self) -> usize { self.per_world * 2 }
    pub fn write(&self, out: &mut [Instance]) {
        for (i, (a, o)) in self.actors.iter().zip(out.chunks_exact_mut(2)).enumerate() {
            let yaw = a.vy.atan2(a.vx);
            let id = self.id_base + (i % self.per_world.max(1)) as u32;
            let k = a.scale;
            let mut put = |j: usize, z: f64, s: [f64; 3], m| o[j] = make_box([a.x, a.y, z * k], s.map(|v| v * k), yaw, m, id);
            if a.person {
                put(0, 0.85, [0.35, 0.5, 1.4], a.mat);
                put(1, 1.68, [0.24, 0.22, 0.26], a.mat);
            } else {
                put(0, 0.625, [4.4, 1.75, 0.75], a.mat);
                put(1, 1.275, [2.3, 1.5, 0.55], Mat::Glass);
            }
        }
    }
    /// One mesh instance per actor, for the street renderer. The car model points along +x and stands on z = 0.
    pub fn write_meshes(&self, out: &mut [Instance], car: u32) {
        for (i, (a, o)) in self.actors.iter().zip(out).enumerate() {
            let id = self.id_base + (i % self.per_world.max(1)) as u32;
            *o = place([a.x, a.y, 0.0], 1.0, a.vy.atan2(a.vx), car, id);
        }
    }
    /// Camera rig: yaw (deg) and horizontal FOV, laid out like a six-camera surround rig.
    pub fn views(&self, cams: usize, w: u32, h: u32, cols: u32, far: f32, out: &mut [View]) {
        const RIG: [(f64, f64); 6] = [(0.0, 70.0), (-55.0, 70.0), (55.0, 70.0), (180.0, 110.0), (110.0, 70.0), (-110.0, 70.0)];
        for (wi, e) in self.egos.iter().enumerate() { for c in 0..cams {
            let i = wi * cams + c;
            let (yaw, fov) = RIG[c % 6];
            let (sn, cs) = yaw.to_radians().sin_cos();
            let (f, r) = ([cs, sn, 0.0], [sn, -cs, 0.0]);
            let u = [0.0, 0.0, 1.0];
            let pos = [e[0] + 0.6 * f[0], e[1] + 0.6 * f[1], 1.6];
            let t = [(pos[0] / TILE).floor(), (pos[1] / TILE).floor()];
            let (tx, ty) = ((fov.to_radians() * 0.5).tan(), (fov.to_radians() * 0.5).tan() * h as f64 / w as f64);
            let col = |k: usize| [(r[k] / tx) as f32, (-u[k] / ty) as f32, 0.0, f[k] as f32];
            let plane = |a: [f64; 3], s: f64, t: f64| { // points with s*a.p <= t*f.p
                let l = (1.0 + t * t).sqrt();
                [((t * f[0] - s * a[0]) / l) as f32, ((t * f[1] - s * a[1]) / l) as f32, ((t * f[2] - s * a[2]) / l) as f32, 0.0]
            };
            let v3 = |a: [f64; 3], k: f64, w: f32| [(a[0] * k) as f32, (a[1] * k) as f32, (a[2] * k) as f32, w];
            out[i] = View {
                vp: [col(0), col(1), col(2), [0.0, 0.0, NEAR, 0.0]],
                cam: [(pos[0] - t[0] * TILE) as f32, (pos[1] - t[1] * TILE) as f32, pos[2] as f32, (w as f64 * 0.5 / tx) as f32],
                cam_tile: [t[0] as i32, t[1] as i32, wi as i32, 0],
                rect: [(i as u32 % cols * w) as f32, (i as u32 / cols * h) as f32, w as f32, h as f32],
                planes: [plane(r, 1.0, tx), plane(r, -1.0, tx), plane(u, 1.0, ty), plane(u, -1.0, ty)],
                fwd: v3(f, 1.0, far), ray_x: v3(r, tx, 0.0), ray_y: v3(u, ty, 0.0),
            };
        } }
    }
}

/// Independent CPU ray cast against the same boxes. Returns (object id, z-depth, class) for a pixel centre.
pub fn raycast(v: &View, boxes: &[&[Instance]], mats: &[Material], ndc: [f32; 2]) -> (u32, f32, u32) {
    let ray: [f64; 3] = std::array::from_fn(|k| (v.fwd[k] + ndc[0] * v.ray_x[k] - ndc[1] * v.ray_y[k]) as f64);
    let (mut best, mut hit) = (f64::MAX, (0u32, 0.0f32, 11u32));
    for o in boxes.iter().flat_map(|b| b.iter()) {
        let off = [((o.tile & 0xffff) as i32 - v.cam_tile[0]) as f64 * TILE, ((o.tile >> 16) as i32 - v.cam_tile[1]) as f64 * TILE, 0.0];
        let c: [f64; 3] = std::array::from_fn(|k| off[k] + o.rows[k][3] as f64 - v.cam[k] as f64);
        let r2: f64 = o.rows.iter().map(|r| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) as f64).sum::<f64>() * 0.25;
        let cc = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if cc.sqrt() - r2.sqrt() >= v.fwd[3] as f64 { continue }
        let (rr, rc) = (ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2], ray[0] * c[0] + ray[1] * c[1] + ray[2] * c[2]);
        if cc - rc * rc / rr > r2 * 1.0001 { continue }
        let (mut t0, mut t1) = (f64::MIN, f64::MAX);
        for a in 0..3 { // slabs along the box axes; columns are orthogonal
            let ax: [f64; 3] = std::array::from_fn(|k| o.rows[k][a] as f64);
            let l2 = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2];
            let (d, e) = ((ax[0] * ray[0] + ax[1] * ray[1] + ax[2] * ray[2]) / l2, (ax[0] * c[0] + ax[1] * c[1] + ax[2] * c[2]) / l2);
            if d.abs() < 1e-12 { if e.abs() > 0.5 { t0 = f64::MAX } continue }
            let (a0, a1) = ((e - 0.5) / d, (e + 0.5) / d);
            t0 = t0.max(a0.min(a1)); t1 = t1.min(a0.max(a1));
        }
        if t0 <= t1 && t0 > NEAR as f64 && t0 < best { best = t0; hit = (o.object_id, t0 as f32, mats[o.material as usize].class) }
    }
    hit
}
