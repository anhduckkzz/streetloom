//! People the pack does not have, made from those it has when it is opened: children, people who fall, and riders on the bicycle, the motorbike and the scooter of `tools/two_wheels.py`.
//! A character of the pack is a stack of walking poses. Its standing pose gets a skeleton here, and is bent from there.
use crate::{gpu::R, pack::{Lod, Material, Mesh, Meshlet, Pack, Vertex}, sim::POSES};

pub mod spill;

type V3 = [f32; 3]; type M3 = [V3; 3];
fn sub(a: V3, b: V3) -> V3 { std::array::from_fn(|i| a[i] - b[i]) } fn add(a: V3, b: V3) -> V3 { std::array::from_fn(|i| a[i] + b[i]) } fn mul(a: V3, k: f32) -> V3 { a.map(|v| v * k) }
fn dot(a: V3, b: V3) -> f32 { (0..3).map(|i| a[i] * b[i]).sum() } fn len(a: V3) -> f32 { dot(a, a).sqrt() } fn unit(a: V3) -> V3 { mul(a, 1.0 / len(a).max(1e-9)) }
fn cross(a: V3, b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn turn(m: &M3, v: V3) -> V3 { m.map(|r| dot(r, v)) }
/// Nose down by `a` radians: what stands leans forward.
fn lean(a: f32) -> M3 { let (s, c) = a.sin_cos(); [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]] }
fn smooth(t: f32) -> f32 { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) } fn over(x: f32, from: f32, to: f32) -> f32 { smooth((x - from) / (to - from)) }
/// Turns and moves a bone: `p` goes to `r (p - from) + to`.
#[derive(Clone, Copy)] struct Bone { r: M3, from: V3, to: V3 }
impl Bone {
    fn at(&self, p: V3) -> V3 { add(turn(&self.r, sub(p, self.from)), self.to) }
    /// The bone from `a` to `b`, whose joint bends towards `pole`, now from `c` to `d` and bending towards `other`.
    fn between(a: V3, b: V3, pole: V3, c: V3, d: V3, other: V3) -> Bone {
        let axes = |d: V3, p: V3| { let d = unit(d); let p = unit(sub(p, mul(d, dot(p, d)))); [d, p, cross(d, p)] }; let (o, n) = (axes(sub(b, a), pole), axes(sub(d, c), other));
        Bone { r: std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| n[k][i] * o[k][j]).sum())), from: a, to: c }
    }
}
/// Where the joint between two bones is when the first starts at `a` and the second should reach `c`, and what it reaches.
fn joint(a: V3, c: V3, l: f32, m: f32, pole: V3) -> (V3, V3) {
    let d = sub(c, a); let far = len(d).clamp((l - m).abs() + 1e-3, 0.998 * (l + m)); let u = unit(d); let x = (far * far + l * l - m * m) / (2.0 * far); let p = unit(sub(pole, mul(u, dot(pole, u)))); (add(a, add(mul(u, x), mul(p, (l * l - x * x).max(0.0).sqrt()))), add(a, mul(u, far)))
}

/// Joints of the standing pose of somebody 1.76 m tall; those of the left side.
const HIP: V3 = [0.02, 0.10, 0.92]; const KNEE: V3 = [0.11, 0.12, 0.50]; const ANKLE: V3 = [-0.05, 0.124, 0.12]; const SHOULDER: V3 = [0.01, 0.19, 1.39]; const ELBOW: V3 = [-0.07, 0.235, 1.09]; const WRIST: V3 = [0.10, 0.26, 0.87]; const NECK: V3 = [0.01, 0.0, 1.49];
/// Parts of a character, in the order of its clusters; what follows are shoes and socks, then what belongs to the head.
const SKIN: usize = 0; const HAIR: usize = 1; const LEGS: usize = 2; const SHIRT: usize = 3; const EYES: usize = 4;
/// How somebody holds themselves. `hips`: where the middle between the hip joints is; legs and arms (left, right): where ankle and wrist are and where knee and elbow point.
struct Pose { hips: V3, lean: f32, head: f32, ankle: [V3; 2], foot: [f32; 2], knee: V3, wrist: [V3; 2], elbow: [V3; 2] }

/// The bones a pose moves; legs: thigh, shin, foot; arms: upper and lower.
#[derive(Clone, Copy)] struct Bones { trunk: Bone, skull: Bone, legs: [(Bone, Bone, Bone); 2], arms: [(Bone, Bone); 2] }

/// `sleeve`: how much a garment belongs to an arm here. Its uv says so (tools/folk.py adds 64 to the first number for sleeves); around the seam it goes over from one to the other, so that nothing tears.
#[derive(Clone)] struct Point { p: V3, n: V3, uv: [u16; 2], sleeve: Option<f32> }
#[derive(Clone)] struct Part { let_: Meshlet, part: usize, v: Vec<Point> }
#[derive(Clone)] struct Figure { levels: Vec<(f32, Vec<Part>)> }
/// Lets the arm's share of a shirt fall off over a few centimetres on both sides of the seam of the sleeve, where both sides have their own points in the same places.
fn sewn(mut levels: Vec<(f32, Vec<Part>)>) -> Vec<(f32, Vec<Part>)> {
    for (_, l) in &mut levels {
        let mut sides = std::collections::HashMap::new(); let key = |p: V3| p.map(|x| x.to_bits()); for v in l.iter().filter(|q| q.part == SHIRT).flat_map(|q| &q.v) { *sides.entry(key(v.p)).or_insert(0u8) |= match v.sleeve { Some(s) if s > 0.5 => 1, Some(_) => 2, None => 0 } }
        let mut seam: Vec<V3> = sides.iter().filter(|s| *s.1 == 3).map(|s| s.0.map(f32::from_bits)).collect(); if seam.is_empty() { continue } seam.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for v in l.iter_mut().filter(|q| q.part == SHIRT).flat_map(|q| &mut q.v) { if let Some(s) = &mut v.sleeve { let d = seam.iter().map(|p| len(sub(*p, v.p))).fold(f32::MAX, f32::min); let k = 0.5 * over(d, 0.0, 0.06); *s = if *s > 0.5 { 0.5 + k } else { 0.5 - k } } }
    }
    levels
}
fn open(n: [i8; 2]) -> V3 { let o = n.map(|v| (v as f32 / 127.0).max(-1.0)); let z = 1.0 - o[0].abs() - o[1].abs(); let t = (-z).max(0.0); unit([o[0] - t.copysign(o[0]), o[1] - t.copysign(o[1]), z]) }
fn packed(n: V3) -> [i8; 2] { let s = n[0].abs() + n[1].abs() + n[2].abs(); let (x, y) = (n[0] / s, n[1] / s); let o = if n[2] < 0.0 { [(1.0 - y.abs()) * 1f32.copysign(x), (1.0 - x.abs()) * 1f32.copysign(y)] } else { [x, y] }; o.map(|v| (v * 127.0).round() as i8) }

fn bones(q: &Pose, grown: &dyn Fn(V3) -> V3) -> Bones {
    let j = |v: V3, s: usize| grown(if s == 0 { v } else { [v[0], -v[1], v[2]] }); let body = lean(q.lean); let hips = [HIP[0], 0.0, grown(HIP)[2]]; let trunk = Bone { r: body, from: hips, to: q.hips }; let neck = grown(NECK); let skull = Bone { r: lean(q.head), from: neck, to: trunk.at(neck) };
    let limb = |a: V3, b: V3, c: V3, start: V3, end: V3, old: V3, new: V3| { let (l, m) = (len(sub(b, a)), len(sub(c, b))); let (k, e) = joint(start, end, l, m, new); let bend = sub(k, mul(add(start, e), 0.5)); let bend = if len(bend) < 0.02 { new } else { bend }; (Bone::between(a, b, old, start, k, bend), Bone::between(b, c, old, k, e, bend), e) };
    let legs: [_; 2] = std::array::from_fn(|s| { let (a, b, c) = (j(HIP, s), j(KNEE, s), j(ANKLE, s)); let (up, low, e) = limb(a, b, c, trunk.at(a), q.ankle[s], [1.0, 0.0, 0.0], q.knee); (up, low, Bone { r: lean(q.foot[s]), from: c, to: e }) });
    let arms: [_; 2] = std::array::from_fn(|s| { let (a, b, c) = (j(SHOULDER, s), j(ELBOW, s), j(WRIST, s)); let (up, low, _) = limb(a, b, c, trunk.at(a), q.wrist[s], [-1.0, 0.0, 0.0], q.elbow[s]); (up, low) });
    Bones { trunk, skull, legs, arms }
}
impl Figure {
    /// A mesh of the pack from level `first` on.
    fn read(p: &Pack, mesh: u32, first: usize) -> Figure {
        let (all, vs): (&[Meshlet], &[Vertex]) = (bytemuck::cast_slice(p.section(1)), bytemuck::cast_slice(p.section(2))); let m = &p.meshes[mesh as usize]; let mut kinds: Vec<u32> = vec![];
        let mut kind = |k: u32| kinds.iter().position(|x| *x == k).unwrap_or_else(|| { kinds.push(k); kinds.len() - 1 });
        for l in m.lods.iter().filter(|l| l.tris > 0) { for c in &all[l.first as usize..][..l.count as usize] { kind(c.material); } }
        let told = all[m.lods[0].first as usize..][..m.lods[0].count as usize].iter().any(|c| c.uv[0] >= 32.0); let e0 = m.lods[first].err; Figure { levels: sewn(m.lods[first..].iter().filter(|l| l.tris > 0).enumerate().map(|(i, l)| (if i == 0 { 0.0 } else { l.err.max(e0) }, all[l.first as usize..][..l.count as usize].iter().map(|c| Part { let_: *c, part: kind(c.material), v: vs[c.verts as usize..][..(c.counts & 255) as usize].iter().map(|v| Point { p: m.at(v.p), n: open(v.n), uv: v.uv, sleeve: told.then(|| (c.uv[0] + v.uv[0] as f32 / 65535.0 * c.uv[2] >= 32.0) as u32 as f32) }).collect() }).collect())).collect()) }
    }
    fn each(&mut self, mut f: impl FnMut(usize, &mut Point)) { for (_, l) in &mut self.levels { for q in l { for v in &mut q.v { f(q.part, v) } } } }
    fn scaled(mut self, k: f32) -> Figure { self.each(|_, v| v.p = mul(v.p, k)); for l in &mut self.levels { l.0 *= k } self }
    /// Bent into a pose. All joints and the pose are for somebody 1.76 m tall, so the figure has to be too. `grown`: how a joint of an adult moves in this body.
    fn bent(self, q: &Pose, grown: &dyn Fn(V3) -> V3) -> Figure { self.skinned(&bones(q, grown), grown) }
    fn skinned(mut self, b: &Bones, grown: &dyn Fn(V3) -> V3) -> Figure {
        let Bones { trunk, skull, legs, arms } = *b; let neck = grown(NECK);
        let (hip, knee, ankle, elbow) = (grown(HIP)[2], grown(KNEE)[2], grown(ANKLE)[2], grown(ELBOW)[2]);
        self.each(|part, v| {
            if part == LEGS && v.sleeve.is_some() { v.p = sub(v.p, mul(v.n, 0.014 * over(v.p[2], hip - 0.08, hip + 0.02))) } // what the shirt covers stays under it
            let p = v.p; let (s, y, z) = (if p[1] >= 0.0 { 0 } else { 1 }, p[1].abs(), p[2]); let mut w: Vec<(Bone, f32)> = vec![];
            let head = if part == HAIR || part == EYES { 1.0 } else if part == LEGS { 0.0 } else { over(z, neck[2] - 0.03, neck[2] + 0.05) };
            if head >= 1.0 { w.push((skull, 1.0)) } else {
                let leg = match part { LEGS => 1.0 - over(z, hip - 0.10, hip + 0.06), SHIRT if v.sleeve.is_some() => (1.0 - over(z, hip - 0.10, hip + 0.06)) * (1.0 - v.sleeve.unwrap()), SHIRT => 0.0, SKIN => (z < hip - 0.25) as u32 as f32, _ => 1.0 };
                let arm = if part == SKIN && z < elbow + 0.1 && leg == 0.0 { 1.0 } else if part == SHIRT || part == SKIN && leg == 0.0 { let top = over(z, 1.30, 1.42); let near = over(y, 0.165 - 0.06 * top, 0.20 + 0.04 * top); match v.sleeve { Some(s) if part == SHIRT => { let t = over(z, 1.24, 1.34); near * t + s * (1.0 - t) } _ => near } } else { 0.0 };
                let leg = leg.min(1.0 - arm);
                if leg > 0.0 { let left = over(p[1], -0.02, 0.02); let low = 1.0 - over(z, knee - 0.08, knee + 0.08); let foot = 1.0 - over(z, ankle - 0.02, ankle + 0.04); for (k, side) in [(0, left), (1, 1.0 - left)] { let l = &legs[k]; let a = leg * side; w.extend([(l.0, a * (1.0 - low)), (l.1, a * low * (1.0 - foot)), (l.2, a * low * foot)]) } }
                if arm > 0.0 { let low = 1.0 - over(z, elbow - 0.06, elbow + 0.06); w.extend([(arms[s].0, arm * (1.0 - low)), (arms[s].1, arm * low)]) }
                w.push((trunk, (1.0 - leg - arm).max(0.0) * (1.0 - head))); w.push((skull, head * (1.0 - arm)));
            }
            let sum: f32 = w.iter().map(|b| b.1).sum(); let (mut to, mut n) = ([0.0; 3], [0.0; 3]); for (b, k) in w.iter().filter(|b| b.1 > 0.0) { to = add(to, mul(b.at(p), k / sum)); n = add(n, mul(turn(&b.r, v.n), *k)) } (v.p, v.n) = (to, unit(n));
        }); self
    }
    /// A tapered bar between two places as one more cluster of every level but the last. `kind`: material.
    fn bar(&mut self, tris: u32, kind: u32, a: V3, b: V3, half: [f32; 2], side: V3) {
        let d = unit(sub(b, a)); let s = unit(sub(side, mul(d, dot(side, d)))); let u = cross(d, s); let mut v = vec![];
        for (n, o, p, q) in [(d, b, s, u), (mul(d, -1.0), a, u, s)] { let (hp, hq) = if n == d { (half[0], half[1]) } else { (half[1], half[0]) }; for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { v.push(Point { p: add(o, add(mul(p, x * hp), mul(q, y * hq))), n, uv: [0; 2], sleeve: None }) } }
        for (n, h, t, w) in [(s, half[0], u, half[1]), (mul(s, -1.0), half[0], mul(u, -1.0), half[1]), (u, half[1], mul(s, -1.0), half[0]), (mul(u, -1.0), half[1], s, half[0])] { for (e, y) in [(a, -1.0), (a, 1.0), (b, 1.0), (b, -1.0)] { v.push(Point { p: add(e, add(mul(n, h), mul(t, -y * w))), n, uv: [0; 2], sleeve: None }) } }
        let n = self.levels.len(); for l in &mut self.levels[..n - 1] { l.1.push(Part { let_: Meshlet { sphere: [0.0; 4], cone: [0.0, 0.0, 1.0, 1.0], uv: [0.0, 0.0, 1.0, 1.0], verts: 0, tris, counts: 24 | 12 << 8, material: kind }, part: 99, v: v.clone() }) }
    }
}

/// Collects new meshes and puts them into the pack at once.
struct Maker { lets: Vec<Meshlet>, verts: Vec<Vertex>, meshes: Vec<Mesh> }
impl Maker {
    /// `beside`: clusters that come first in every level, from a mesh with the same number of levels or more.
    fn put(&mut self, name: &str, f: &Figure, beside: Option<&Figure>) {
        let n = f.levels.len(); let level = |i: usize| beside.iter().flat_map(move |b| b.levels[i.min(b.levels.len() - 1)].1.iter()).chain(&f.levels[i].1);
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]); for i in 0..n { for q in level(i) { for v in &q.v { for a in 0..3 { lo[a] = lo[a].min(v.p[a]); hi[a] = hi[a].max(v.p[a]) } } } } let ext = sub(hi, lo).map(|e| e.max(1e-4)); let mid = mul(add(lo, hi), 0.5);
        let mut m = Mesh { name: [0; 32], sphere: [mid[0], mid[1], mid[2], len(ext) * 0.5], lo: [lo[0], lo[1], lo[2], n as f32], ext: [ext[0], ext[1], ext[2], 0.0], lods: [Lod::default(); 6] }; m.name[..name.len()].copy_from_slice(name.as_bytes());
        for i in 0..n { let first = self.lets.len() as u32; let mut tris = 0;
            for q in level(i) {
                let (mut a, mut z) = ([f32::MAX; 3], [f32::MIN; 3]); for v in &q.v { for k in 0..3 { a[k] = a[k].min(v.p[k]); z[k] = z[k].max(v.p[k]) } } let c = mul(add(a, z), 0.5); let r = q.v.iter().map(|v| len(sub(v.p, c))).fold(0.0, f32::max) * 1.0001 + 1e-4; let mut l = q.let_; l.verts = self.verts.len() as u32; tris += l.counts >> 8;
                if l.uv[3] >= 0.0 { l.sphere = [c[0], c[1], c[2], r]; l.cone = [0.0, 0.0, 1.0, 1.0] } self.lets.push(l);
                self.verts.extend(q.v.iter().map(|v| Vertex { p: std::array::from_fn(|k| ((v.p[k] - lo[k]) / ext[k] * 65535.0).round().clamp(0.0, 65535.0) as u16), n: packed(v.n), uv: v.uv, pad: 0 }))
            }
            m.lods[i] = Lod { first, count: self.lets.len() as u32 - first, err: f.levels[i].0, tris } }
        self.meshes.push(m)
    }
}

/// An adult's body as a child of the same height: shorter legs, a larger head.
fn young(p: V3) -> V3 { let z = p[2]; let up = if z < 0.92 { 0.92 * z } else if z < 1.48 { 0.8464 + 0.97 * (z - 0.92) } else { 1.3896 + 1.30 * (z - 1.48) }; let wide = 1.0 + 0.30 * over(z, 1.46, 1.56); [NECK[0] + (p[0] - NECK[0]) * wide, p[1] * wide, up] }
/// The adults that children are made of, and how tall each is.
const CHILDREN: [(usize, f32); 4] = [(2, 1.22), (5, 1.16), (4, 1.38), (1, 1.05)];
/// What people ride: motorbike, scooter, bicycle.
pub const MOTORBIKE: usize = 0; pub const SCOOTER: usize = 1; pub const BICYCLE: usize = 2;
/// The people who ride, how large what they ride is, and what it is. From 8 on: children. Those with an engine come first.
pub const RIDERS: [(usize, f32, usize); 7] = [(2, 1.0, MOTORBIKE), (5, 1.0, MOTORBIKE), (0, 1.0, SCOOTER), (1, 1.0, SCOOTER), (4, 1.0, BICYCLE), (1, 0.97, BICYCLE), (10, 0.78, BICYCLE)];
/// How many times as large as the body its joints are for somebody is who stands `tall`; `i`: the number of the character.
pub fn grown(i: usize, tall: f32) -> f32 { if i < 8 { tall / FULL } else { tall / young([0.0, 0.0, FULL])[2] } }
const FULL: f32 = 1.7636;
/// Turns of the cranks.
pub const STROKES: usize = 8;
/// Places on the bicycle, see tools/two_wheels.py.
const CRANK: V3 = [-0.06, 0.0, 0.29]; const SEAT: V3 = [-0.23, 0.0, 0.93]; const GRIP: V3 = [0.27, 0.285, 1.04];

/// How somebody sits on what they ride, and where the balls of their feet are.
fn riding(mount: usize, stroke: usize) -> (Pose, [V3; 2]) {
    // On the motorbike: bent a little forward, feet on the rests below the seat. On the scooter: upright, feet side by side on the floor.
    let sits = |hips: V3, tilt: f32, head: f32, foot: V3, tip: f32, grip: V3, elbow: V3| { let feet = [1.0, -1.0].map(|s| [foot[0], s * foot[1], foot[2]]); (Pose { hips, lean: tilt, head, ankle: feet.map(|p| add(p, turn(&lean(tip), [-0.13, 0.0, 0.135]))), foot: [tip; 2], knee: [0.7, 0.0, 0.7], wrist: [1.0, -1.0].map(|s| [grip[0], s * grip[1], grip[2]]), elbow: [1.0, -1.0].map(|s| [elbow[0], s * elbow[1], elbow[2]]) }, feet) };
    if mount == MOTORBIKE { return sits([-0.225, 0.0, 0.875], 0.36, 0.10, [-0.135, 0.205, 0.352], 0.12, [0.268, 0.315, 1.018], [-0.35, 0.75, -0.55]) } if mount == SCOOTER { return sits([-0.215, 0.0, 0.845], 0.10, 0.03, [0.20, 0.10, 0.305], 0.0, [0.20, 0.31, 0.997], [-0.45, 0.55, -0.70]) }
    let a = -(stroke as f32) * std::f32::consts::TAU / STROKES as f32; let pedal: [V3; 2] = [(1.0, 0.125), (-1.0, -0.125)].map(|(s, y)| [CRANK[0] + 0.17 * s * a.cos(), y, CRANK[2] + 0.17 * s * a.sin()]); let tip = pedal.map(|p| 0.10 + 0.9 * (p[2] - CRANK[2]).max(0.0)); let grip = |s: f32| [GRIP[0] - 0.05, GRIP[1] * s, GRIP[2] + 0.04];
    (Pose { hips: [SEAT[0] + 0.03, 0.0, SEAT[2] + 0.075], lean: 0.30, head: 0.10, ankle: std::array::from_fn(|i| { let r = lean(tip[i]); add(pedal[i], turn(&r, [-0.13, 0.0, 0.135])) }), foot: tip, knee: [1.0, 0.0, 0.5], wrist: [grip(1.0), grip(-1.0)], elbow: [[-0.5, 0.6, -0.7], [-0.5, -0.6, -0.7]] }, pedal)
}

/// Adds `ped_8`.. (children, with all poses of the others), `fall_i_k` for everybody, and for the riders `ride_i_k`, `spill_i_k` and the bicycle alone, `bike_i_0` and, with the other pedal ahead, `bike_i_1`.
pub fn figures(pack: &mut Pack) -> R<()> {
    let mut adults = 0; while pack.mesh(&format!("ped_{adults}_0")).is_ok() { adults += 1 } if adults < 8 { return Ok(()) } pack.add_models(include_bytes!("two_wheels.bin"))?;
    // Clothes of riders, who are a class of their own and remember which clothes these were, so that whoever comes off keeps their colours; and one box for cranks and pedals.
    let bike = pack.mesh("car_bike")?; let olds: Vec<u32> = { let mut v = vec![]; for (who, ..) in RIDERS { let who = if who < adults { who } else { CHILDREN[who - adults].0 }; v.extend(pack.materials_of(pack.mesh(&format!("ped_{who}_{POSES}"))?)) } v.sort(); v.dedup(); v };
    let copies: Vec<Material> = olds.iter().map(|m| { let o = pack.materials()[*m as usize]; Material { class: 13, pad: [o.pad[0], 64 + *m], ..o } }).collect(); let first = pack.add_materials(&copies); let steel = { let m = pack.materials_of(bike); *m.iter().find(|m| pack.materials()[**m as usize].rmnu[1] > 0.9).unwrap_or(&m[0]) };
    let cube: Vec<u32> = (0..6u32).flat_map(|f| [[0, 1, 2], [0, 2, 3]].map(|t| t.map(|k| 4 * f + k)).map(|t| t[0] | t[1] << 8 | t[2] << 16)).collect(); let tris = (pack.section(3).len() / 4) as u32;
    let mut made = Maker { lets: bytemuck::cast_slice(pack.section(1)).to_vec(), verts: bytemuck::cast_slice(pack.section(2)).to_vec(), meshes: vec![] }; let tall = |p: &Pack, m: u32| { let m = &p.meshes[m as usize]; m.lo[2] + m.ext[2] }; 
    let same = |p: V3| p; let mut people: Vec<(Figure, f32, bool)> = vec![];
    for i in 0..adults { let m = pack.mesh(&format!("ped_{i}_{POSES}"))?; let k = tall(pack, m) / FULL; people.push((Figure::read(pack, m, 1).scaled(1.0 / k), k, false)) }
    for (c, (who, height)) in CHILDREN.into_iter().enumerate() {
        let stand = pack.mesh(&format!("ped_{who}_{POSES}"))?; let k = tall(pack, stand) / FULL; let i = adults + c;
        let grow = |mesh: u32| { let mut f = Figure::read(pack, mesh, 1).scaled(1.0 / k); f.each(|_, v| { v.p = young(v.p) }); f }; let end = height / young([0.0, 0.0, FULL])[2];
        for (from, to) in [("ped", "ped"), ("half", "half")] { for q in 0..=POSES { let Ok(m) = pack.mesh(&format!("{from}_{who}_{q}")) else { continue }; made.put(&format!("{to}_{i}_{q}"), &grow(m).scaled(end), None) } }
        people.push((grow(stand), end, true))
    }
    for (i, (f, k, child)) in people.iter().enumerate() { let base: &dyn Fn(V3) -> V3 = if *child { &young } else { &same }; for (q, g) in f.spilt(base, None).into_iter().enumerate() { made.put(&format!("fall_{i}_{q}"), &g.scaled(*k), None) } }
    let mounts = [pack.mesh("car_motorbike")?, pack.mesh("car_scooter")?, bike];
    for (i, (who, size, mount)) in RIDERS.into_iter().enumerate() {
        let (f, _, child) = &people[who]; let base: &dyn Fn(V3) -> V3 = if *child { &young } else { &same }; let machine = Figure::read(pack, mounts[mount], 0); let empty = Figure { levels: machine.levels.iter().map(|l| (l.0, vec![])).collect() };
        let frame = { let mut b = machine.scaled(size); for l in &mut b.levels { for q in &mut l.1 { for a in 0..3 { q.let_.sphere[a] *= size; q.let_.uv[a] *= if q.let_.uv[3] < 0.0 { size } else { 1.0 } } q.let_.sphere[3] *= size } } b };
        let cranks = |f: &mut Figure, pedal: [V3; 2]| { if mount != BICYCLE { return } for (s, p) in [(1.0, pedal[0]), (-1.0, pedal[1])] { let y = 0.066 * s; f.bar(tris, steel, [CRANK[0], y, CRANK[2]], [p[0], y, p[2]], [0.006, 0.012], [0.0, 1.0, 0.0]); f.bar(tris, steel, [p[0] - 0.045, p[1], p[2]], [p[0] + 0.045, p[1], p[2]], [0.045, 0.011], [0.0, 1.0, 0.0]) } };
        // Who rides something with an engine wears a helmet in place of their hair; below an open one the rest of it is seen.
        let mut f = f.clone(); if mount != BICYCLE { let hat = Figure::read(pack, pack.mesh(&format!("car_helmet_{i}"))?, 0); for (k, (_, l)) in f.levels.iter_mut().enumerate() { l.retain(|q| q.part != HAIR || mount == SCOOTER && q.let_.sphere[2] + 0.6 * q.let_.sphere[3] < 1.66); l.extend(hat.levels[k.min(hat.levels.len() - 1)].1.iter().map(|q| Part { part: HAIR, ..q.clone() })) } }
        f.each(|_, v| v.p = mul(v.p, 0.985)); let strokes = if mount == BICYCLE { STROKES } else { 1 };
        for q in 0..strokes { let (pose, pedal) = riding(mount, q); let mut g = f.clone().bent(&pose, base); for (_, l) in &mut g.levels { for c in l { if let Some(k) = olds.iter().position(|m| *m == c.let_.material) { c.let_.material = first + k as u32 } } } cranks(&mut g, pedal); made.put(&format!("ride_{i}_{q}"), &g.scaled(size), Some(&frame)) }
        for (k, g) in f.spilt(base, Some(mount)).into_iter().enumerate() { made.put(&format!("spill_{i}_{k}"), &g.scaled(size), None) }
        for (s, q) in [(0, 1), (1, 1 + STROKES / 2)] { let mut alone = empty.clone(); cranks(&mut alone, riding(mount, q).1); made.put(&format!("bike_{i}_{s}"), &alone.scaled(size), Some(&frame)) }
    }
    let mut all: Vec<u32> = bytemuck::cast_slice(pack.section(3)).to_vec(); all.extend(cube); let mut meshes = pack.meshes.clone(); meshes.extend(made.meshes); pack.replace(1, bytemuck::cast_slice(&made.lets)); pack.replace(2, bytemuck::cast_slice(&made.verts)); pack.replace(3, bytemuck::cast_slice(&all)); pack.replace(0, bytemuck::cast_slice(&meshes)); pack.meshes = meshes; Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn joints_reach() { let (k, e) = joint([0.0, 0.0, 1.0], [0.2, 0.0, 0.4], 0.45, 0.42, [1.0, 0.0, 0.0]); assert!((len(sub(k, [0.0, 0.0, 1.0])) - 0.45).abs() < 1e-4 && (len(sub(e, k)) - 0.42).abs() < 1e-4 && len(sub(e, [0.2, 0.0, 0.4])) < 1e-4 && k[0] > 0.1); let b = Bone::between([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [1.0; 3], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]); assert!(len(sub(b.at([0.0, 0.0, -2f32.sqrt()]), [1.0, 1.0, 0.0])) > 0.0); let r = b.at([0.0, 0.0, -1.0]); assert!((len(sub(r, [1.0; 3])) - 1.0).abs() < 1e-5) }
    #[test] fn new_people() {
        let path = std::path::Path::new("assets/city_hd.lsp"); let Ok(mut p) = Pack::open(path) else { return }; p.new_cars().unwrap(); let before = p.section(2).len() + p.section(1).len(); figures(&mut p).unwrap(); println!("{} KiB more", (p.section(2).len() + p.section(1).len() - before) / 1024);
        let spilt: usize = p.meshes.iter().filter(|m| m.name.starts_with(b"spill_") || m.name.starts_with(b"fall_")).flat_map(|m| m.lods).map(|l| { let c: &[Meshlet] = &bytemuck::cast_slice(p.section(1))[l.first as usize..][..l.count as usize]; c.iter().map(|c| (c.counts & 255) as usize * 12 + std::mem::size_of::<Meshlet>()).sum::<usize>() }).sum(); assert!(p.meshes.len() < 4096); println!("{} meshes; {} KiB of them for falls", p.meshes.len(), spilt / 1024); let ext = |n: String| { let m = &p.meshes[p.mesh(&n).unwrap() as usize]; (m.lo, m.ext) };
        for (c, (_, h)) in CHILDREN.iter().enumerate() { let e = ext(format!("ped_{}_8", 8 + c)); assert!((e.1[2] - h).abs() < 0.03 && e.0[2].abs() < 0.01, "{e:?}") }
        for i in 0..12 { let e = ext(format!("fall_{i}_20")); assert!(e.1[..3].iter().all(|v| (0.15..2.1).contains(v)), "{i} {e:?}") }
        for i in 0..RIDERS.len() { for q in 0..if RIDERS[i].2 == BICYCLE { STROKES } else { 1 } { let e = ext(format!("ride_{i}_{q}")); assert!(e.0[2] > -0.01 && e.0[2] < 0.02 && (1.2..1.95).contains(&e.1[2]) && (1.3..2.05).contains(&e.1[0]) && e.1[1] < 0.85, "{i} {q} {e:?}"); let w = p.wheels(p.mesh(&format!("ride_{i}_{q}")).unwrap()); assert!(w[0] > 0.2 && w[1] > 0.8, "{w:?}") } }
    }
}
