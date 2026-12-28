//! Surfaces of an OpenDRIVE map as meshes: lanes, pavements with kerbs, markings, crosswalks, and the land between the roads.
//! They join the asset pack in memory, so cameras, shadows and LiDAR treat them like any other mesh.
use crate::{city::Scene, gpu::R, net::{lift, paved, stations, Net, Rule}, pack::{Lod, Mesh, Meshlet, Pack, Vertex}, scene::{Instance, TILE}, xodr::{Map, Mark, Road}};
use std::collections::{BTreeMap, HashMap};

pub type P = [f64; 3];
/// Vertices lie on a grid of 1/1024 m, the same for every mesh, so neighbours meet without cracks.
const STEP: f64 = 1024.0; const CELL: f64 = 48.0;
/// How far markings float above the road.
const PAINT: f64 = 0.006; const KERB_W: f64 = 0.2;
fn sub(a: P, b: P) -> P { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: P, b: P) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: P, b: P) -> P { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn mix(a: P, b: P, t: f64) -> P { [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t] }
const UP: P = [0.0, 0.0, 1.0];

#[derive(Default)] struct Soup { index: HashMap<([i64; 3], [i8; 2]), u32>, at: Vec<([i64; 3], [i8; 2])>, tris: Vec<[u32; 3]> }
/// Collects polygons by place, material and object.
#[derive(Default)] pub struct Builder { soups: BTreeMap<(i32, i32, u32, u32), Soup>, pub tris: usize }
impl Builder {
    /// A flat, convex polygon that is seen from the side `face` points to. `material`: its number in the pack.
    pub fn poly(&mut self, material: u32, id: u32, p: &[P], face: P) {
        let c = p.iter().fold([0.0; 3], |a, b| [a[0] + b[0] / p.len() as f64, a[1] + b[1] / p.len() as f64, a[2] + b[2] / p.len() as f64]); let s = self.soups.entry(((c[0] / CELL).floor() as i32, (c[1] / CELL).floor() as i32, material, id)).or_default();
        let g: Vec<[i64; 3]> = p.iter().map(|p| p.map(|v| (v * STEP).round() as i64)).collect();
        for k in 1..p.len() - 1 { let (mut a, b, mut c) = (g[0], g[k], g[k + 1]); let f = |a: [i64; 3]| a.map(|v| v as f64); let mut n = cross(sub(f(b), f(a)), sub(f(c), f(a))); let l = dot(n, n).sqrt(); if l < 1.0 { continue } if dot(n, face) < 0.0 { (a, c) = (c, a); n = n.map(|v| -v) } let n = oct(n.map(|v| v / l));
            let t = [a, b, c].map(|v| { let next = s.at.len() as u32; *s.index.entry((v, n)).or_insert_with(|| { s.at.push((v, n)); next }) }); s.tris.push(t); self.tris += 1 }
    }
    /// Turns everything into meshes of the pack and instances of the scene.
    pub fn finish(self, pack: &mut Pack, out: &mut Scene) -> R<()> {
        let (mut meshes, mut lets, mut verts, mut tris): (Vec<Mesh>, Vec<Meshlet>, Vec<Vertex>, Vec<u32>) = (vec![], vec![], vec![], vec![]); let base = pack.meshes.len() as u32;
        for ((_, _, material, id), mut s) in self.soups { if s.tris.is_empty() { continue }
            let lo: [i64; 3] = std::array::from_fn(|k| s.at.iter().map(|v| v.0[k]).min().unwrap()); let hi: [i64; 3] = std::array::from_fn(|k| s.at.iter().map(|v| v.0[k]).max().unwrap()); if (0..3).any(|k| hi[k] - lo[k] > 65535) { return Err("a piece of ground is larger than 64 m".into()) }
            let tile = [0, 1].map(|k| (lo[k] as f64 / STEP / TILE).floor().max(0.0)); let o = [lo[0] - (tile[0] * TILE * STEP) as i64, lo[1] - (tile[1] * TILE * STEP) as i64, lo[2]]; let at = |i: u32| -> P { let v = s.at[i as usize].0; std::array::from_fn(|k| (v[k] - lo[k] + o[k]) as f64 / STEP) };
            let block = |t: &[u32; 3]| { let c = s.at[t[0] as usize].0; (c[1] / (16 * 1024), c[0] / (16 * 1024)) }; s.tris.sort_by_key(block); let first = lets.len() as u32; let count = s.tris.len() as u32;
            let mut i = 0; while i < s.tris.len() { let mut map: HashMap<u32, u32> = HashMap::new(); let mut v: Vec<u32> = vec![]; let mut t: Vec<[u32; 3]> = vec![]; let here = block(&s.tris[i]);
                while i < s.tris.len() && t.len() < 124 && (block(&s.tris[i]) == here || t.len() < 40) { let q = s.tris[i]; if v.len() + q.iter().filter(|k| !map.contains_key(k)).count() > 64 { break } t.push(q.map(|k| *map.entry(k).or_insert_with(|| { v.push(k); v.len() as u32 - 1 }))); i += 1 }
                let p: Vec<P> = v.iter().map(|k| at(*k)).collect(); let (a, b) = p.iter().fold(([f64::MAX; 3], [f64::MIN; 3]), |(a, b), p| (std::array::from_fn(|k| a[k].min(p[k])), std::array::from_fn(|k| b[k].max(p[k])))); let c = mix(a, b, 0.5); let r = p.iter().map(|p| dot(sub(*p, c), sub(*p, c)).sqrt()).fold(0.0, f64::max);
                let n: Vec<P> = t.iter().map(|t| { let n = cross(sub(p[t[1] as usize], p[t[0] as usize]), sub(p[t[2] as usize], p[t[0] as usize])); let l = dot(n, n).sqrt(); n.map(|v| v / l) }).collect(); let sum = n.iter().fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]); let l = dot(sum, sum).sqrt().max(1e-9); let ax = sum.map(|v| v / l); let d = n.iter().map(|n| dot(*n, ax)).fold(1.0, f64::min); let (ax, cut) = if d > 0.1 { (ax, (1.0 - d * d).max(0.0).sqrt()) } else { (UP, 1.0) };
                let f = |a: P, w: f64| [a[0] as f32, a[1] as f32, a[2] as f32, w as f32]; let rel = |p: P| p; lets.push(Meshlet { sphere: f(rel(c), r * 1.0001 + 1e-4), cone: f(ax, (cut + 2e-3).min(1.0)), uv: [0.0, 0.0, 1e-6, 1e-6], verts: verts.len() as u32, tris: tris.len() as u32, counts: v.len() as u32 | (t.len() as u32) << 8, material });
                verts.extend(v.iter().map(|k| { let q = s.at[*k as usize]; Vertex { p: std::array::from_fn(|a| (q.0[a] - lo[a]) as u16), n: q.1, uv: [0; 2], pad: 0 } })); tris.extend(t.iter().map(|t| t[0] | t[1] << 8 | t[2] << 16)) }
            let mut name = [0u8; 32]; let text = format!("map_{}", meshes.len()); name[..text.len()].copy_from_slice(text.as_bytes()); let l = o.map(|v| (v as f64 / STEP) as f32); let h: [f32; 3] = std::array::from_fn(|k| ((hi[k] - lo[k]) as f64 / STEP) as f32); let mut lods = [Lod { first: 0, count: 0, err: 0.0, tris: 0 }; 6]; lods[0] = Lod { first, count: lets.len() as u32 - first, err: 0.0, tris: count };
            let r = h.iter().map(|v| v * v).sum::<f32>().sqrt() * 0.5 + 1e-3; meshes.push(Mesh { name, sphere: [l[0] + h[0] * 0.5, l[1] + h[1] * 0.5, l[2] + h[2] * 0.5, r], lo: [l[0], l[1], l[2], 1.0 + (1.0 / STEP) as f32], ext: [h[0], h[1], h[2], 0.0], lods });
            out.instances.push(Instance { rows: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], tile: tile[0] as u32 | (tile[1] as u32) << 16, mesh: base + meshes.len() as u32 - 1, material: id, object_id: id }) }
        pack.extend(&meshes, &lets, &verts, &tris); Ok(())
    }
}
fn oct(n: P) -> [i8; 2] { let l = n[0].abs() + n[1].abs() + n[2].abs(); let (x, y) = (n[0] / l, n[1] / l); let (x, y) = if n[2] < 0.0 { ((1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 }, (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 }) } else { (x, y) }; [(x * 127.0).round() as i8, (y * 127.0).round() as i8] }

/// Materials of the ground.
pub struct Look { pub road: u32, pub walk: u32, pub kerb: u32, pub grass: u32, pub white: u32, pub yellow: u32 }
/// A road cut into cross-sections. Whatever lies on it uses the same cuts, so it follows the surface exactly.
struct Strip<'a> { r: &'a Road, at: Vec<f64>, o: [f64; 2] }
impl Strip<'_> {
    fn section(&self, i: usize) -> usize { self.r.section(0.5 * (self.at[i] + self.at[i + 1])) }
    /// Position of cut `i` as seen from piece `k` (section boundaries belong to both sides).
    fn s(&self, i: usize, k: usize) -> f64 { let q = &self.r.sections[k]; self.at[i].min(q.end - 1e-7).max(q.s) }
    fn p(&self, s: f64, t: f64, up: f64) -> P { let p = self.r.point(s, t, up); [p[0] + self.o[0], p[1] + self.o[1], p[2]] }
    /// Point at `s` on the flat piece `i`, `t(s)` metres to the left at its two ends.
    fn on(&self, i: usize, s: f64, t: &dyn Fn(f64) -> f64, up: f64) -> P { let k = self.section(i); let (a, b) = (self.s(i, k), self.s(i + 1, k)); let f = ((s - self.at[i]) / (self.at[i + 1] - self.at[i])).clamp(0.0, 1.0); mix(self.p(a, t(a), up), self.p(b, t(b), up), f) }
    fn piece(&self, s: f64) -> usize { self.at.partition_point(|a| *a <= s + 1e-9).clamp(1, self.at.len() - 1) - 1 }
    /// A line on the surface from `s0` to `s1`, `w` wide, `t(s)` metres to the left.
    fn line(&self, b: &mut Builder, m: u32, id: u32, s0: f64, s1: f64, t: &dyn Fn(f64) -> f64, w: f64) { let mut i = self.piece(s0); let mut s = s0; while s < s1 - 1e-6 && i + 1 < self.at.len() { let e = self.at[i + 1].min(s1); if e - s > 1e-3 { let (l, r) = (|x: f64| t(x) + 0.5 * w, |x: f64| t(x) - 0.5 * w); b.poly(m, id, &[self.on(i, s, &l, PAINT), self.on(i, s, &r, PAINT), self.on(i, e, &r, PAINT), self.on(i, e, &l, PAINT)], UP) } s = e; i += 1 } }
}
/// Lines of a road mark: offset to the left, width, dash and gap (0: unbroken).
fn lines(m: &Mark, id: i32) -> Vec<[f64; 4]> {
    if !m.lines.is_empty() { return m.lines.iter().map(|l| [l[2], if l[3] > 0.0 { l[3] } else { m.width }, l[0], l[1]]).collect() }
    let w = m.width; let d = 0.5 * w + 0.06; let first = if id > 0 { -d } else { d }; let (solid, broken) = ([0.0, 0.0], [3.0, 6.0]); let two = |a: [f64; 2], b: [f64; 2]| vec![[first, w, a[0], a[1]], [-first, w, b[0], b[1]]]; // the first word is the line nearer to the middle of the road
    match m.kind.as_str() { "solid" | "edge" => vec![[0.0, w, 0.0, 0.0]], "broken" => vec![[0.0, w, 3.0, 6.0]], "solid solid" => two(solid, solid), "solid broken" => two(solid, broken), "broken solid" => two(broken, solid), "broken broken" => two(broken, broken), "botts dots" => vec![[0.0, 0.1, 0.1, 1.2]], _ => vec![] }
}
fn clip(p: Vec<[f64; 2]>, k: f64, keep_above: bool) -> Vec<[f64; 2]> { let inside = |q: &[f64; 2]| (q[1] >= k) == keep_above; let mut o = vec![]; for i in 0..p.len() { let (a, b) = (p[i], p[(i + 1) % p.len()]); if inside(&a) { o.push(a) } if inside(&a) != inside(&b) { let t = (k - a[1]) / (b[1] - a[1]); o.push([a[0] + (b[0] - a[0]) * t, k]) } } o }

pub fn roads(m: &Map, net: &Net, look: &Look, out: &mut Scene) -> Builder {
    let mut b = Builder::default(); let mut ids: HashMap<(String, u8), u32> = HashMap::new(); let mut id = |key: String, what: u8| *ids.entry((key, what)).or_insert_with(|| { out.objects += 1; out.objects - 1 });
    for r in &m.roads {
        let s = Strip { r, at: stations(r, 6.0), o: net.origin }; let key = r.junction.as_ref().map_or(format!("r{}", r.id), |j| format!("j{j}")); let n = s.at.len() - 1;
        for i in 0..n { let k = s.section(i); let q = &r.sections[k]; let (a, e) = (s.s(i, k), s.s(i + 1, k));
            for l in q.sides.iter().flatten() { let side = l.id.signum() as f64; let inner = l.id - l.id.signum(); let (ha, he) = (lift(r, k, l.id, a), lift(r, k, l.id, e)); let (ia, ie, oa, oe) = (r.border(k, inner, a), r.border(k, inner, e), r.border(k, l.id, a), r.border(k, l.id, e)); if (oa - ia).abs() < 1e-3 && (oe - ie).abs() < 1e-3 { continue }
                let (mesh, what) = if paved(&l.kind) { (look.road, 0) } else if l.walkable() { (look.walk, 1) } else if matches!(l.kind.as_str(), "curb" | "border") { (look.kerb, 2) } else { (look.grass, 3) }; let o = id(key.clone(), what); let flat = |b: &mut Builder, m: u32, o: u32, ta: [f64; 2], te: [f64; 2], za: [f64; 2], ze: [f64; 2]| b.poly(m, o, &[s.p(a, ta[0], za[0]), s.p(a, ta[1], za[1]), s.p(e, te[1], ze[1]), s.p(e, te[0], ze[0])], UP);
                let raised = ha[0].max(he[0]) > 0.01; let below = |x: f64| if inner == 0 { 0.0 } else { lift(r, k, inner, x)[1] }; let kerb = raised && (ha[0] - below(a) > 0.01 || he[0] - below(e) > 0.01) && what != 2;
                if kerb { // a kerb stone along the inner edge, its face, then the pavement
                    let ok = id(key.clone(), 2); let cut = |i: f64, o: f64| i + side * KERB_W.min((o - i).abs()); let (ca, ce) = (cut(ia, oa), cut(ie, oe)); flat(&mut b, look.kerb, ok, [ia, ca], [ie, ce], [ha[0]; 2], [he[0]; 2]); flat(&mut b, mesh, o, [ca, oa], [ce, oe], ha, he);
                    let (f, g) = (s.p(a, ia, 0.0), s.p(a, ia - side, 0.0)); b.poly(look.kerb, ok, &[s.p(a, ia, below(a) - 0.05), s.p(a, ia, ha[0]), s.p(e, ie, he[0]), s.p(e, ie, below(e) - 0.05)], sub(g, f))
                } else { flat(&mut b, mesh, o, [ia, oa], [ie, oe], ha, he) }
                // Outer edge: down into the ground, or to the next lane if that is lower.
                let next = q.lane(l.id + l.id.signum()); let foot = |x: f64, h: f64| match next { Some(n) => lift(r, k, n.id, x)[0].min(h), None => h - 0.7 }; if next.is_none() || ha[1] - foot(a, ha[1]) > 0.01 || he[1] - foot(e, he[1]) > 0.01 { let (f, g) = (s.p(a, oa, 0.0), s.p(a, oa + side, 0.0)); let (m, o) = if raised { (look.kerb, id(key.clone(), 2)) } else { (mesh, o) }; b.poly(m, o, &[s.p(a, oa, foot(a, ha[1])), s.p(a, oa, ha[1]), s.p(e, oe, he[1]), s.p(e, oe, foot(e, he[1]))], sub(g, f)) }
                if raised { for (at, i, o, h, back) in [(a, ia, oa, ha, true), (e, ie, oe, he, false)] { if at > 1e-3 && at < r.len - 1e-3 { continue } let ok = id(key.clone(), 2); let l = r.line(at)[2]; let d = if back { -1.0 } else { 1.0 }; b.poly(look.kerb, ok, &[s.p(at, i, -0.05), s.p(at, i, h[0]), s.p(at, o, h[1]), s.p(at, o, -0.05)], [d * l.cos(), d * l.sin(), 0.0]) } } } }
        // Lane markings.
        for (k, q) in r.sections.iter().enumerate() { let lanes = q.sides.iter().flatten().map(|l| l.id).chain([0]); for lid in lanes { let v = q.marks(lid); for (i, m) in v.iter().enumerate() { let (s0, s1) = ((q.s + m.s).max(q.s), v.get(i + 1).map_or(q.end, |n| q.s + n.s).min(q.end)); let mesh = if m.color == "yellow" { look.yellow } else { look.white }; let up = lift(r, k, lid, s0)[1]; if up > 0.01 { continue }
            for l in lines(m, lid) { let t = |x: f64| r.border(k, lid, x) + l[0]; let o = id(format!("{key} mark {k} {lid}"), 4); if l[2] <= 0.0 || l[3] <= 0.0 { s.line(&mut b, mesh, o, s0, s1, &t, l[1]) } else { let mut x = s0 + 0.5 * l[3]; while x < s1 { s.line(&mut b, mesh, o, x, (x + l[2]).min(s1), &t, l[1]); x += l[2] + l[3] } } } } } }
        // Crosswalks: stripes along the road, cut to the outline.
        for (n, c) in r.objects.iter().enumerate() { if c.kind != "crosswalk" || c.outline.len() < 3 { continue } let o = id(format!("{key} crosswalk {n}"), 5); let (lo, hi) = c.outline.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[1]), a.1.max(p[1]))); let count = ((hi - lo) / 1.1).round().max(1.0); let step = (hi - lo) / count;
            for j in 0..count as usize { let t = lo + (j as f64 + 0.5) * step; let p = clip(clip(c.outline.clone(), t - 0.25, true), t + 0.25, false); let (a, e) = p.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[0]), a.1.max(p[0]))); if p.len() >= 3 { s.line(&mut b, look.white, o, a.max(0.0), e.min(r.len), &|_| t, 0.5) } } }
    }
    for (j, q) in &net.fills { let o = id(format!("j{}", m.junctions[*j as usize].id), 0); b.poly(look.road, o, q, UP) }
    // Stop lines, dashed where one only has to give way.
    for (i, p) in net.paths.iter().enumerate() { if p.junction.is_some() { continue } let Some(w) = p.next.iter().map(|w| &net.paths[*w as usize]).find(|w| w.junction.is_some() && (w.light.is_some() || w.rule != Rule::Free)) else { continue }; let o = id(format!("stop {i}"), 6); let dashed = w.light.is_none() && w.rule == Rule::Yield; let half = 0.5 * p.width - 0.1; let n = if dashed { (p.width / 0.9) as usize } else { 1 };
        for k in 0..n { let (a, e) = if dashed { let d = 2.0 * half / n as f64; (-half + (k as f64 + 0.2) * d, -half + (k as f64 + 0.8) * d) } else { (-half, half) }; let c = |s: f64, t: f64| { let q = p.pose(s); let (x, y) = (q.x - q.yaw.sin() * t, q.y + q.yaw.cos() * t); [x, y, net.ground(x, y).map_or(q.z + t * q.bank, |g| g.0) + PAINT] }; let (f, g) = (p.stop + 0.3, p.stop + 0.65); b.poly(look.white, o, &[c(f, a), c(f, e), c(g, e), c(g, a)], UP) } }
    b
}

/// The land: level with the roads close to them, gentle hills farther away, and below every road that crosses it.
pub struct Land { size: f64, near: Vec<[f64; 3]>, low: HashMap<(i32, i32), f64>, known: HashMap<(i32, i32), f64> }
const FINE: f64 = 2.0; const COARSE: i32 = 8;
impl Land {
    /// `under`: more surfaces the land must stay below.
    pub fn new(net: &Net, under: &[[P; 4]]) -> Land {
        let mut near = vec![]; for p in &net.paths { let n = (p.len / 10.0).ceil() as usize; for i in 0..=n { let q = p.pose(p.len * i as f64 / n as f64); near.push([q.x, q.y, q.z]) } }
        let mut low: HashMap<(i32, i32), f64> = HashMap::new(); let r = FINE * 1.42; for q in net.quads.iter().map(|q| &q.p).chain(under) { let f = |k: usize, m: fn(f64, f64) -> f64| q.iter().map(|p| p[k]).reduce(m).unwrap(); let z = f(2, f64::min) - 0.08; for y in ((f(1, f64::min) - r) / FINE).ceil() as i32..=((f(1, f64::max) + r) / FINE).floor() as i32 { for x in ((f(0, f64::min) - r) / FINE).ceil() as i32..=((f(0, f64::max) + r) / FINE).floor() as i32 { let v = low.entry((x, y)).or_insert(z); *v = v.min(z) } } }
        let mut l = Land { size: net.size, near, low, known: HashMap::new() };
        // Heights of all corners that will be drawn, worked out on all processors.
        let n = (l.size / FINE).round() as i32 / COARSE; let mut want: Vec<(i32, i32)> = vec![]; for by in 0..n { for bx in 0..n { let k = if l.fine(bx, by) { 1 } else { COARSE }; for y in (0..=COARSE).step_by(k as usize) { for x in (0..=COARSE).step_by(k as usize) { want.push((bx * COARSE + x, by * COARSE + y)) } } } } want.sort(); want.dedup();
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get()); let part = want.len().div_ceil(threads).max(1); let z: Vec<f64> = std::thread::scope(|s| { let l = &l; let t: Vec<_> = want.chunks(part).map(|c| s.spawn(move || c.iter().map(|c| l.corner(*c)).collect::<Vec<f64>>())).collect(); t.into_iter().flat_map(|t| t.join().unwrap()).collect() }); l.known = want.into_iter().zip(z).collect(); l
    }
    fn far(&self, x: f64, y: f64) -> f64 { let (mut z, mut w, mut d0) = (0.0, 0.0, f64::MAX); for p in &self.near { let (dx, dy) = (crate::net::wrap(p[0] - x, self.size), crate::net::wrap(p[1] - y, self.size)); let d = dx * dx + dy * dy; d0 = d0.min(d); let k = 1.0 / (d + 4.0).powi(2); z += k * p[2]; w += k }
        let t = ((d0.sqrt() - 25.0) / 120.0).clamp(0.0, 1.0); let k = std::f64::consts::TAU / self.size; z / w + t * t * (3.0 - 2.0 * t) * (3.5 * (5.0 * k * x + 1.0).sin() * (6.0 * k * y).cos() + 2.0 * (11.0 * k * x).cos() * (9.0 * k * y + 2.0).sin()) }
    /// Height at a corner of the fine grid.
    fn corner(&self, c: (i32, i32)) -> f64 { if let Some(z) = self.known.get(&c) { return *z } let z = self.far(c.0 as f64 * FINE, c.1 as f64 * FINE); self.low.get(&c).map_or(z, |l| l.min(z)) }
    /// Corner of the drawn land: where a fine block meets a coarse one, on the straight line of the coarse edge.
    fn drawn(&self, c: (i32, i32), fine: &dyn Fn(i32, i32) -> bool) -> f64 {
        let (b, r) = ((c.0.div_euclid(COARSE), c.1.div_euclid(COARSE)), (c.0.rem_euclid(COARSE), c.1.rem_euclid(COARSE))); let on = |a: (i32, i32), b: (i32, i32), k: i32| { let (p, q) = (self.corner(a), self.corner(b)); p + (q - p) * k as f64 / COARSE as f64 };
        if r.0 == 0 && r.1 != 0 && !(fine(b.0, b.1) && fine(b.0 - 1, b.1)) { on((c.0, b.1 * COARSE), (c.0, (b.1 + 1) * COARSE), r.1) } else if r.1 == 0 && r.0 != 0 && !(fine(b.0, b.1) && fine(b.0, b.1 - 1)) { on((b.0 * COARSE, c.1), ((b.0 + 1) * COARSE, c.1), r.0) } else { self.corner(c) }
    }
    fn fine(&self, bx: i32, by: i32) -> bool { (by * COARSE..=(by + 1) * COARSE).any(|y| (bx * COARSE..=(bx + 1) * COARSE).any(|x| self.low.contains_key(&(x, y)))) }
    /// Height of the drawn land.
    pub fn height(&self, x: f64, y: f64) -> f64 { let s = FINE * COARSE as f64; let (bx, by) = ((x / s).floor() as i32, (y / s).floor() as i32); let k = if self.fine(bx, by) { 1 } else { COARSE }; let g = FINE * k as f64; let (i, j) = ((x / g).floor() as i32, (y / g).floor() as i32); let (u, v) = (x / g - i as f64, y / g - j as f64); let h = |a: i32, b: i32| self.drawn(((i + a) * k, (j + b) * k), &|x, y| self.fine(x, y)); let (a, c) = (h(0, 0), h(1, 1)); if u >= v { let b = h(1, 0); a + u * (b - a) + v * (c - b) } else { let d = h(0, 1); a + v * (d - a) + u * (c - d) } }
    pub fn build(&self, b: &mut Builder, grass: u32, out: &mut Scene) {
        let n = (self.size / (FINE * COARSE as f64)).round() as i32; let blocks: Vec<bool> = (0..n * n).map(|i| self.fine(i % n, i / n)).collect(); let fine = |x: i32, y: i32| blocks[(y.rem_euclid(n) * n + x.rem_euclid(n)) as usize]; let first = out.objects; let side = (self.size / TILE) as i32; out.objects += (side * side) as u32; let mut seen: HashMap<(i32, i32), f64> = HashMap::new();
        for by in 0..n { for bx in 0..n { let f = fine(bx, by); let k = if f { 1 } else { COARSE }; let id = first + ((by * side / n) * side + bx * side / n) as u32; let mut p = |x: i32, y: i32| -> P { let z = *seen.entry((x, y)).or_insert_with(|| { let m = self.size / FINE; let w = |a: i32| a.rem_euclid(m as i32); self.drawn((w(x), w(y)), &fine) }); [x as f64 * FINE, y as f64 * FINE, z] }; let (x0, y0) = (bx * COARSE, by * COARSE);
            // A coarse block takes the points of finer neighbours into its two triangles, so no crack can open.
            if !f { let along = |a: (i32, i32), b: (i32, i32), on: bool| -> Vec<(i32, i32)> { let n = if on { COARSE } else { 1 }; (0..n).map(|i| (a.0 + (b.0 - a.0) * i / n, a.1 + (b.1 - a.1) * i / n)).collect() }; let (x1, y1) = (x0 + COARSE, y0 + COARSE);
                let low = [along((x0, y0), (x1, y0), fine(bx, by - 1)), along((x1, y0), (x1, y1), fine(bx + 1, by)), vec![(x1, y1)]].concat(); let high = [along((x1, y1), (x0, y1), fine(bx, by + 1)), along((x0, y1), (x0, y0), fine(bx - 1, by)), vec![(x0, y0)]].concat();
                for (l, tip) in [(low, (x1, y0)), (high, (x0, y1))] { let k = l.iter().position(|c| *c == tip).unwrap(); let c: Vec<P> = l.iter().map(|c| p(c.0, c.1)).collect(); let n = c.len() - 1; let (mut i, mut j) = (0, n); while j - i > 2 { if i < k - 1 && (j == k + 1 || i * (n - k) <= (n - j) * k) { b.poly(grass, id, &[c[i], c[i + 1], c[j]], UP); i += 1 } else { b.poly(grass, id, &[c[i], c[j - 1], c[j]], UP); j -= 1 } } b.poly(grass, id, &[c[i], c[k], c[j]], UP) }
                continue }
            let mut j = 0; while j < COARSE { let mut i = 0; while i < COARSE { let q = [p(x0 + i, y0 + j), p(x0 + i + k, y0 + j), p(x0 + i + k, y0 + j + k), p(x0 + i, y0 + j + k)]; b.poly(grass, id, &q, UP); i += k } j += k }
        } }
    }
}

#[cfg(test)] mod tests {
    use super::*;
    /// Every edge of the land belongs to two triangles, so nothing shows through.
    #[test] fn land_has_no_cracks() {
        let net = crate::net::tests::hills(); let land = Land::new(&net, &[]); let mut b = Builder::default(); let mut out = Scene::default(); land.build(&mut b, 0, &mut out);
        let size = (net.size * STEP) as i64; let mut edges: HashMap<[[i64; 3]; 2], i32> = HashMap::new(); for s in b.soups.values() { for t in &s.tris { for k in 0..3 { let e = [s.at[t[k] as usize].0, s.at[t[(k + 1) % 3] as usize].0]; *edges.entry(e).or_default() += 1; *edges.entry([e[1], e[0]]).or_default() -= 1 } } }
        let open: Vec<_> = edges.iter().filter(|(e, n)| **n != 0 && !(0..2).any(|k| e[0][k] == e[1][k] && (e[0][k] == 0 || e[0][k] == size))).collect(); println!("{} edges, {} open", edges.len(), open.len()); for (e, n) in open.iter().take(6) { println!("{:?} {n}", e.map(|p| p.map(|v| v as f64 / STEP))) } assert!(open.is_empty());
    }
}
