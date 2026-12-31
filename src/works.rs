//! What carries a road where it leaves the ground, and what lies beside it: bridges with piers and railings, tunnels with walls,
//! ceilings and lamps, open cuts between walls, crash barriers of motorways, rivers and lakes, ferries.
use crate::{city::{Light, Scene}, gpu::R, ground::{Builder, Land, Strip, P}, net::{lift, stations, wrap, Net, Obb, Pose}, pack::{Material, Pack}, scene::TILE, xodr::{Build, Map, Road}};
use std::collections::HashMap;

// ---- what the land is used for
#[derive(Debug)] pub struct Area { pub kind: String, pub rings: Vec<Vec<[f64; 2]>>, lo: [f64; 2], hi: [f64; 2] }
impl Area { fn has(&self, x: f64, y: f64) -> bool { if x < self.lo[0] || x > self.hi[0] || y < self.lo[1] || y > self.hi[1] { return false } self.rings.iter().map(|r| (0..r.len()).filter(|i| { let (a, b) = (r[*i], r[(i + 1) % r.len()]); (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] }).count()).sum::<usize>() % 2 == 1 } }
/// The areas of a map, in city coordinates, found by 64 m cell.
#[derive(Default)] pub struct Zones { pub all: Vec<Area>, cells: HashMap<(i32, i32), Vec<u32>> }
impl Zones {
    pub fn new(m: &Map, net: &Net) -> Zones { let mut z = Zones::default(); for (kind, rings) in &m.areas { let rings: Vec<Vec<[f64; 2]>> = rings.iter().map(|r| r.iter().map(|p| [p[0] + net.origin[0], p[1] + net.origin[1]]).collect()).collect(); let end = |k: usize, f: fn(f64, f64) -> f64| rings.iter().flatten().map(|p| p[k]).reduce(f).unwrap_or(0.0); let (lo, hi) = ([end(0, f64::min), end(1, f64::min)], [end(0, f64::max), end(1, f64::max)]);
            let c = |v: f64| (v / 64.0).floor() as i32; for y in c(lo[1])..=c(hi[1]) { for x in c(lo[0])..=c(hi[0]) { z.cells.entry((x, y)).or_default().push(z.all.len() as u32) } } z.all.push(Area { kind: kind.clone(), rings, lo, hi }) } z }
    /// The area at a place. Where several lie over each other the last one of the map counts, woods and parks before fields.
    pub fn at(&self, x: f64, y: f64) -> Option<u32> { let v = self.cells.get(&((x / 64.0).floor() as i32, (y / 64.0).floor() as i32))?; let rank = |i: &u32| match self.all[*i as usize].kind.as_str() { "field" => 0, "houses" => 1, _ => 2 }; v.iter().copied().filter(|i| self.all[*i as usize].kind != "water" && self.all[*i as usize].has(x, y)).max_by_key(|i| (rank(i), *i)) }
    pub fn wet(&self, x: f64, y: f64) -> bool { self.cells.get(&((x / 64.0).floor() as i32, (y / 64.0).floor() as i32)).into_iter().flatten().any(|i| self.all[*i as usize].kind == "water" && self.all[*i as usize].has(x, y)) }
    pub fn kind(&self, x: f64, y: f64) -> &str { self.at(x, y).map_or("", |i| &self.all[i as usize].kind) }
}

// ---- building blocks
fn seg(a: P, b: P) -> f64 { (b[0] - a[0]).hypot(b[1] - a[1]) }
/// The outer edge of a road on one side: how far to the left, and how high above its surface.
fn edge(r: &Road, side: usize, k: usize, s: f64) -> (f64, f64) { let id = r.sections[k].sides[side].last().map_or(0, |l| l.id); (r.border(k, id, s), if id == 0 { 0.0 } else { lift(r, k, id, s)[1] }) }
fn sign(side: usize) -> f64 { if side == 0 { 1.0 } else { -1.0 } }
/// Upright box: middle, heading, half length and half width, from `z0` to `z1`.
pub(crate) fn block(b: &mut Builder, m: u32, id: u32, c: [f64; 2], yaw: f64, h: [f64; 2], z0: f64, z1: f64) {
    let (s, k) = yaw.sin_cos(); let q = |u: f64, v: f64, z: f64| [c[0] + k * u * h[0] - s * v * h[1], c[1] + s * u * h[0] + k * v * h[1], z]; let r = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
    b.poly(m, id, &r.map(|(u, v)| q(u, v, z1)), [0.0, 0.0, 1.0]); b.poly(m, id, &r.map(|(u, v)| q(u, v, z0)), [0.0, 0.0, -1.0]);
    for i in 0..4 { let (a, e) = (r[i], r[(i + 1) % 4]); let n = [(a.0 + e.0) * 0.5, (a.1 + e.1) * 0.5]; b.poly(m, id, &[q(a.0, a.1, z0), q(e.0, e.1, z0), q(e.0, e.1, z1), q(a.0, a.1, z1)], [k * n[0] - s * n[1], s * n[0] + k * n[1], 0.0]) }
}
struct Site<'a> { b: &'a mut Builder, net: &'a Net, land: &'a Land, out: &'a mut Scene }
impl Site<'_> {
    fn id(&mut self) -> u32 { self.out.objects += 1; self.out.objects - 1 }
    fn cuts(st: &Strip, a: f64, e: f64, step: f64) -> Vec<f64> { let mut v = vec![a]; for s in st.at.iter().copied().filter(|s| *s > a + 0.05 && *s < e - 0.05).chain([e]) { let l = *v.last().unwrap(); let n = ((s - l) / step).ceil().max(1.0); for i in 1..=n as usize { v.push(l + (s - l) * i as f64 / n) } } v }
    /// Draws a closed outline along the edge of a road: (metres outwards from the edge, metres above the road), counter-clockwise.
    fn along(&mut self, m: u32, id: u32, st: &Strip, side: usize, a: f64, e: f64, step: f64, shape: &dyn Fn(f64) -> Vec<[f64; 2]>) {
        let sg = sign(side); let v = Self::cuts(st, a, e, step); for (i, w) in v.windows(2).enumerate() { let k = st.r.section(0.5 * (w[0] + w[1])); let at = |s: f64| { let s = s.min(st.r.sections[k].end - 1e-7).max(st.r.sections[k].s); let t = edge(st.r, side, k, s).0; shape(s).into_iter().map(|p| st.p(s, t + sg * p[0], p[1])).collect::<Vec<P>>() }; let (p, q) = (at(w[0]), at(w[1])); let o = shape(0.5 * (w[0] + w[1])); let h = st.r.line(0.5 * (w[0] + w[1]))[2]; let n = p.len();
            for j in 0..n { let l = (j + 1) % n; let (du, dv) = (o[l][0] - o[j][0], o[l][1] - o[j][1]); let f = sg * dv; self.b.poly(m, id, &[p[j], q[j], q[l], p[l]], [-h.sin() * f, h.cos() * f, -du]) }
            if i == 0 { self.b.poly(m, id, &p, [-h.cos(), -h.sin(), 0.0]) } if i + 2 == v.len() { self.b.poly(m, id, &q, [h.cos(), h.sin(), 0.0]) } } }
    /// Makes the strip beside a road solid.
    fn solid(&mut self, st: &Strip, side: usize, a: f64, e: f64, out: f64, half: f64) { let sg = sign(side); for w in Self::cuts(st, a, e, 6.0).windows(2) { let at = |s: f64| { let t = edge(st.r, side, st.r.section(s.min(st.r.len - 1e-6)), s).0; st.p(s, t + sg * out, 0.0) }; let (p, q) = (at(w[0]), at(w[1])); self.out.obstacles.push(Obb { x: 0.5 * (p[0] + q[0]), y: 0.5 * (p[1] + q[1]), z: 0.5 * (p[2] + q[2]), yaw: (q[1] - p[1]).atan2(q[0] - p[0]), hx: 0.5 * seg(p, q), hy: half }) } }
    fn posts(&mut self, m: u32, id: u32, st: &Strip, side: usize, a: f64, e: f64, every: f64, out: f64, h: [f64; 2], z: [f64; 2]) { let n = ((e - a) / every).round().max(1.0) as usize; for i in 0..=n { let s = (a + (e - a) * i as f64 / n as f64).clamp(a + 0.05, e - 0.05); let (t, up) = edge(st.r, side, st.r.section(s), s); let p = st.p(s, t + sign(side) * out, 0.0); block(self.b, m, id, [p[0], p[1]], st.r.line(s)[2], h, p[2] + up + z[0], p[2] + up + z[1]) } }
    /// Is there a road below the height `z` within a box?
    fn over(&self, c: [f64; 2], yaw: f64, h: [f64; 2], z: f64) -> bool { let (s, k) = yaw.sin_cos(); (-3..=3).any(|i| (-3..=3).any(|j| { let (u, v) = (h[0] * i as f64 / 3.0, h[1] * j as f64 / 3.0); let (x, y) = (c[0] + k * u - s * v, c[1] + s * u + k * v); self.net.quads_at(x, y).any(|q| q.height(x, y).is_some_and(|h| h < z)) })) }
}

/// Materials: concrete of bridges, of walls and of ceilings, steel of railings and of crash barriers, lamps, water.
pub struct Stuff { ceiling: u32, bridge: u32, wall: u32, tiles: u32, rail: u32, guard: u32, lamp: u32, water: u32, hull: [u32; 4] }
const PLAIN: Material = Material { tint: [0.0; 4], rmnu: [0.5, 0.0, 1.0, 1.0], tex: [u32::MAX; 4], class: 0, flags: 0, pad: [0; 2] };
impl Stuff { pub fn new(p: &mut Pack) -> R<Stuff> {
    let of = |p: &Pack, n: &str, class: u32, by: f32| -> R<Material> { let mut m = p.materials()[p.material(p.mesh(n)?) as usize]; m.class = class; for k in 0..3 { m.tint[k] *= by } Ok(m) }; let flat = |c: [f32; 3], rough: f32, metal: f32, class: u32| Material { tint: [c[0], c[1], c[2], 1.0], rmnu: [rough, metal, 1.0, 1.0], class, ..PLAIN };
    let below = |m: Material| Material { flags: m.flags | 512, ..m };
    let lamp = Material { flags: 64, pad: [6f32.to_bits(), 0], ..flat([1.0, 0.93, 0.8], 0.4, 0.0, 6) };
    let v = [of(p, "box_wall_concrete_wall_008", 26, 1.15)?, of(p, "box_wall_concrete_wall_008", 4, 0.95)?, below(of(p, "box_wall_concrete_tile_facade", 4, 1.1)?), flat([0.16, 0.19, 0.20], 0.45, 0.8, 5), flat([0.50, 0.52, 0.53], 0.42, 0.9, 28), lamp, flat([0.020, 0.040, 0.036], 0.06, 0.0, 23), flat([0.62, 0.62, 0.58], 0.4, 0.0, 21), flat([0.02, 0.10, 0.13], 0.35, 0.0, 21), flat([0.17, 0.19, 0.19], 0.8, 0.0, 21), flat([0.02, 0.03, 0.04], 0.1, 0.0, 21), below(of(p, "box_wall_concrete_wall_008", 4, 0.95)?)];
    let n = p.add_materials(&v); Ok(Stuff { ceiling: n + 11, bridge: n, wall: n + 1, tiles: n + 2, rail: n + 3, guard: n + 4, lamp: n + 5, water: n + 6, hull: [n + 7, n + 8, n + 9, n + 10] }) } }

/// Height of a tunnel's ceiling.
const ROOM: f64 = 4.8;
pub fn build(m: &Map, net: &Net, land: &Land, stuff: &Stuff, b: &mut Builder, out: &mut Scene) {
    let mut w = Site { b, net, land, out };
    for r in &m.roads { let st = Strip { r, at: stations(r, 6.0), o: net.origin }; let joint = r.junction.is_some();
        for k in &r.works { match k.kind { Build::Bridge => bridge(&mut w, stuff, &st, k.a, k.b, joint), Build::Tunnel if !joint => tunnel(&mut w, stuff, &st, k.a, k.b), Build::Cut if !joint => cut(&mut w, stuff, &st, k.a, k.b), _ => {} } }
        if r.motorway && !joint { barrier(&mut w, stuff, &st) } }
    // The water: one sheet, seen where the land lies lower.
    if !land.levels.is_empty() { let g = 16.0; let id = w.id(); for ((x, y), z) in land.wet() { let (x, y) = (x as f64 * g, y as f64 * g); w.b.poly(stuff.water, id, &[[x, y, z], [x + g, y, z], [x + g, y + g, z], [x, y + g, z]], [0.0, 0.0, 1.0]) } }
}
fn bridge(w: &mut Site, f: &Stuff, st: &Strip, a: f64, e: f64, joint: bool) {
    let r = st.r; let id = w.id(); w.b.decks.insert(id); let slab = 0.7; let both = |s: f64| { let k = r.section(s); [edge(r, 0, k, s).0, edge(r, 1, k, s).0] };
    for q in Site::cuts(st, a, e, 6.0).windows(2) { let k = r.section(0.5 * (q[0] + q[1])); let c = |s: f64| { let s = s.min(r.sections[k].end - 1e-7).max(r.sections[k].s); [edge(r, 0, k, s).0, edge(r, 1, k, s).0].map(|t| st.p(s, t, -slab)) }; let (p, q) = (c(q[0]), c(q[1])); w.b.poly(f.bridge, id, &[p[0], p[1], q[1], q[0]], [0.0, 0.0, -1.0]) }
    let open = |s: f64| !joint && both(s)[0] - both(s)[1] > 1.0;
    for side in 0..2 { let q = &r.sections[r.section(0.5 * (a + e))]; let last = q.sides[side].last(); if joint && !(last.is_some_and(|l| l.walkable()) && q.sides[1 - side].is_empty()) { continue }
        let foot = last.is_some_and(|l| l.walkable()); let up = |s: f64| edge(r, side, r.section(s.min(r.len - 1e-6)), s).1;
        if foot { w.along(f.bridge, id, st, side, a, e, 6.0, &|s| { let u = up(s); vec![[0.0, -slab], [0.35, -slab], [0.35, u + 0.08], [0.0, u + 0.08]] }); for (lo, hi, h) in [(1.0, 1.08, 0.05), (0.72, 0.76, 0.02), (0.45, 0.49, 0.02), (0.2, 0.24, 0.02)] { w.along(f.rail, id, st, side, a, e, 6.0, &|s| { let u = up(s); vec![[0.18 - h, u + lo], [0.18 + h, u + lo], [0.18 + h, u + hi], [0.18 - h, u + hi]] }) } w.posts(f.rail, id, st, side, a, e, 2.0, 0.18, [0.035, 0.035], [0.05, 1.0]) }
        else { w.along(f.bridge, id, st, side, a, e, 6.0, &|_| vec![[0.0, -slab], [0.4, -slab], [0.32, 0.85], [0.1, 0.85], [0.0, 0.3]]) } w.solid(st, side, a, e, 0.2, 0.2) }
    if joint { return }
    for side in 0..2 { let sg = sign(side); w.along(f.bridge, id, st, side, a, e, 6.0, &|s| { let b = both(s); let x = -0.2 * (b[0] - b[1]); let _ = sg; vec![[x - 0.3, -1.3], [x + 0.3, -1.3], [x + 0.3, -slab], [x - 0.3, -slab]] }) }
    // Abutments, where the road comes back to an embankment.
    for (s, far) in [(a, a < 0.1), (e, e > r.len - 0.1)] { let i = if s == a { a + 0.4 } else { e - 0.4 }; if !open(i) { continue } let t = both(i); let c = st.p(i, 0.5 * (t[0] + t[1]), 0.0); let z = w.land.height(c[0], c[1]); if far && c[2] - z > 3.5 { continue } let h = r.line(i)[2]; block(w.b, f.bridge, id, [c[0], c[1]], h, [0.4, 0.5 * (t[0] - t[1]) + 0.35], z - 1.5, c[2] - 0.05) }
    // Piers, moved along where a road passes below.
    let n = ((e - a) / 24.0).round() as i32; for i in 1..n { let s0 = a + (e - a) * i as f64 / n as f64; let place = [0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 11.0, -11.0].iter().map(|d| s0 + d).filter(|s| *s > a + 3.0 && *s < e - 3.0).find_map(|s| { let t = both(s); let wide = t[0] - t[1]; let h = r.line(s)[2]; let at: Vec<[f64; 3]> = if wide > 11.0 { [0.24, -0.24].iter().map(|k| st.p(s, 0.5 * (t[0] + t[1]) + k * wide, 0.0)).collect() } else { vec![st.p(s, 0.5 * (t[0] + t[1]), 0.0)] };
            at.iter().all(|p| !w.over([p[0], p[1]], h, [1.6, 1.6], p[2] - 2.0)).then_some((s, h, wide, at)) }); let Some((s, h, wide, at)) = place else { continue };
        let t = both(s); let c = st.p(s, 0.5 * (t[0] + t[1]), 0.0); let ground = at.iter().map(|p| w.land.height(p[0], p[1])).fold(f64::MAX, f64::min); if c[2] - ground < 1.9 { continue } block(w.b, f.bridge, id, [c[0], c[1]], h, [0.75, 0.40 * wide], c[2] - 1.95, c[2] - 1.25);
        for p in at { let z = w.land.height(p[0], p[1]); block(w.b, f.bridge, id, [p[0], p[1]], h, [0.55, if wide > 11.0 { 0.55 } else { 0.9 }], z - 1.0, p[2] - 1.9); w.out.obstacles.push(Obb { x: p[0], y: p[1], z: z.min(p[2] - 3.7), /* not felt on a low deck above */ yaw: h, hx: 0.55, hy: 0.9 }) } }
}
fn tunnel(w: &mut Site, f: &Stuff, st: &Strip, a: f64, e: f64) {
    let r = st.r; let id = w.id(); for side in 0..2 { w.along(f.tiles, id, st, side, a, e, 6.0, &|_| vec![[0.0, -0.3], [0.5, -0.3], [0.5, ROOM + 0.5], [0.0, ROOM + 0.5]]); w.solid(st, side, a, e, 0.25, 0.25) }
    let ends = |s: f64| { let k = r.section(s.min(r.len - 1e-6)); [edge(r, 0, k, s).0, edge(r, 1, k, s).0] };
    for q in Site::cuts(st, a, e, 6.0).windows(2) { let c = |s: f64, up: f64, x: f64| { let t = ends(s); [st.p(s, t[0] + x, up), st.p(s, t[1] - x, up)] }; for (up, x, face) in [(ROOM, 0.0, -1.0), (ROOM + 0.5, 0.5, 1.0)] { let (p, q) = (c(q[0], up, x), c(q[1], up, x)); w.b.poly(f.ceiling, id, &[p[0], p[1], q[1], q[0]], [0.0, 0.0, face]) } }
    let n = ((e - a) / 9.0).round().max(1.0); let lid = w.id(); for i in 0..n as usize { let s = a + (e - a) * (i as f64 + 0.5) / n; let t = ends(s); let h = r.line(s)[2]; for k in [0.28, -0.28] { let p = st.p(s, 0.5 * (t[0] + t[1]) + k * (t[0] - t[1]), ROOM); block(w.b, f.lamp, lid, [p[0], p[1]], h, [1.3, 0.13], p[2] - 0.08, p[2] - 0.01) }
        let p = st.p(s, 0.5 * (t[0] + t[1]), ROOM - 0.3); let tile = [0, 1].map(|k| (p[k] / TILE).floor()); w.out.lights.push(Light { pos: [(p[0] - tile[0] * TILE) as f32, (p[1] - tile[1] * TILE) as f32, p[2] as f32], radius: 17.0, dir: [0.0, 0.0, -1.0], cone: -0.7, color: [15.0, 13.6, 11.0], tile: tile[0] as u32 | (tile[1] as u32) << 16 }) }
    // The mouths: a wall over the entrance, and a slab that closes the land behind it.
    for (s, d) in [(a, 1.0), (e, -1.0)] { let i = s + d * 0.25; let t = ends(i); let c = st.p(i, 0.5 * (t[0] + t[1]), 0.0); let top = w.land.height(c[0], c[1]).max(c[2] + ROOM + 0.5); let half = 0.5 * (t[0] - t[1]); let h = r.line(i)[2]; block(w.b, f.wall, id, [c[0], c[1]], h, [0.25, half + 0.5], c[2] + ROOM, top + 0.9);
        if top > c[2] + ROOM + 0.6 { for q in 0..2 { let s = s + d * (0.2 + 1.8 * q as f64); let n = 6; let p = |s: f64, j: usize| { let t = ends(s); let (l, k) = (t[0] + 3.7, t[1] - 3.7); let p = st.p(s, l + (k - l) * j as f64 / n as f64, 0.0); [p[0], p[1], w.land.height(p[0], p[1]) + 0.07] }; for j in 0..n { let v = [p(s, j), p(s, j + 1), p(s + d * 1.8, j + 1), p(s + d * 1.8, j)]; w.b.poly(f.wall, id, &v, [0.0, 0.0, 1.0]) } } } }
}
fn cut(w: &mut Site, f: &Stuff, st: &Strip, a: f64, e: f64) {
    let r = st.r; let id = w.id(); let (land, net) = (w.land, w.net); let (wall, slab) = (f.wall, f.bridge);
    for side in 0..2 { let sg = sign(side); let at = |s: f64, d: f64| { let t = edge(r, side, r.section(s.min(r.len - 1e-6)), s).0; st.p(s, t + sg * d, 0.0) }; let rise = |s: f64| [0.9, 2.2, 3.4].iter().map(|d| { let p = at(s, *d); land.height(p[0], p[1]) - p[2] }).fold(0.0, f64::max);
        w.along(wall, id, st, side, a, e, 3.0, &|s| { let z = rise(s) + 0.85; vec![[0.0, -0.6], [0.4, -0.6], [0.4, z], [0.0, z]] }); w.solid(st, side, a, e, 0.2, 0.2);
        // A strip of concrete behind the wall, over the ragged edge of the land.
        let far = |s: f64| { let mut d = 0.6; while d < 3.4 { let p = at(s, d + 0.4); if net.quads_at(p[0], p[1]).any(|q| q.height(p[0], p[1]).is_some_and(|h| h < p[2] + rise(s) + 1.5)) { break } d += 0.4 } d };
        for q in Site::cuts(st, a, e, 2.0).windows(2) { let m = far(q[0]).min(far(q[1])); if m < 0.7 { continue } let n = (m / 1.0).ceil() as usize; let p = |s: f64, j: usize| { let p = at(s, 0.4 + (m - 0.4) * j as f64 / n as f64); [p[0], p[1], land.height(p[0], p[1]).max(p[2] - 0.5) + 0.14] }; for j in 0..n { w.b.poly(slab, id, &[p(q[0], j), p(q[0], j + 1), p(q[1], j + 1), p(q[1], j)], [0.0, 0.0, 1.0]) }
            let (x, y) = (p(q[0], n), p(q[1], n)); let low = |p: P| [p[0], p[1], p[2] - 0.6]; let h = r.line(0.5 * (q[0] + q[1]))[2]; w.b.poly(slab, id, &[x, y, low(y), low(x)], [-h.sin() * sg, h.cos() * sg, 0.0]) } }
}
/// Steel barriers along a motorway, except where another road joins and where a bridge has its own.
fn barrier(w: &mut Site, f: &Stuff, st: &Strip) {
    let r = st.r; let id = w.id(); let n = (r.len / 4.0).floor() as usize; for side in 0..2 { let sg = sign(side); let free = |i: usize| { let s = (i as f64 + 0.5) * r.len / n as f64; r.work(s).is_none() && [0.2, 0.7, 1.4].iter().all(|d| { let t = edge(r, side, r.section(s), s).0; let p = st.p(s, t + sg * d, 0.0); w.net.floor(p[0], p[1], p[2]).is_none() }) }; let ok: Vec<bool> = (0..n).map(free).collect();
        let mut i = 0; while i < n { if !ok[i] { i += 1; continue } let mut j = i; while j < n && ok[j] { j += 1 } let (a, e) = (i as f64 * r.len / n as f64, j as f64 * r.len / n as f64); w.along(f.guard, id, st, side, a, e, 6.0, &|_| vec![[0.42, 0.45], [0.5, 0.45], [0.5, 0.76], [0.42, 0.76], [0.46, 0.6]]); w.posts(f.guard, id, st, side, a, e, 4.0, 0.56, [0.05, 0.05], [-0.4, 0.72]); w.solid(st, side, a, e, 0.5, 0.1); i = j } }
}

// ---- ferries
/// Length and width of a ferry, how fast it runs, and how long it lies at each end.
pub const BOAT: [f64; 2] = [24.0, 8.6]; const KNOTS: f64 = 2.6; const STAY: f64 = 14.0;
/// The boat, seen from its middle at the water line. It has a ramp at each end and does not turn round.
pub fn boat(p: &mut Pack, f: &Stuff) -> R<()> {
    let mut b = Builder::default(); let [white, hull, deck, glass] = f.hull; let (l, w) = (BOAT[0] * 0.5, BOAT[1] * 0.5); let ring = |l: f64, w: f64, z: f64| [[l, w * 0.62], [l - 2.6, w], [-l + 2.6, w], [-l, w * 0.62], [-l, -w * 0.62], [-l + 2.6, -w], [l - 2.6, -w], [l, -w * 0.62]].map(|q| [q[0], q[1], z]);
    let (low, mid, top) = (ring(l - 1.6, w - 0.7, -1.0), ring(l, w, 0.95), ring(l, w, 1.15)); for (a, c, m) in [(low, mid, hull), (mid, top, white)] { for i in 0..8 { let j = (i + 1) % 8; b.poly(m, 0, &[a[i], a[j], c[j], c[i]], [a[i][0] + a[j][0], a[i][1] + a[j][1], 0.0]) } } b.poly(deck, 0, &top, [0.0, 0.0, 1.0]); b.poly(hull, 0, &low, [0.0, 0.0, -1.0]);
    for s in [1.0, -1.0] { block(&mut b, white, 0, [0.0, s * (w - 0.12)], 0.0, [l - 2.8, 0.09], 1.15, 2.15); for (x, z) in [(l + 0.1, 1.15), (l + 0.1, 1.15)] { block(&mut b, deck, 0, [s * (x + 1.0), 0.0], 0.0, [1.1, w * 0.55], z - 0.14, z) }
        for x in [-l + 4.0, l - 4.0] { block(&mut b, white, 0, [x, s * (w - 0.4)], 0.0, [0.09, 0.09], 1.15, 5.2) } }
    // The bridge stands over the deck on two legs, so that cars can pass below.
    for s in [1.0, -1.0] { block(&mut b, white, 0, [0.0, s * (w - 0.75)], 0.0, [3.4, 0.55], 1.15, 5.2) } block(&mut b, white, 0, [0.0, 0.0], 0.0, [3.6, w - 0.1], 5.2, 5.45); block(&mut b, white, 0, [0.0, 0.0], 0.0, [2.0, 2.4], 5.45, 6.25); block(&mut b, glass, 0, [0.0, 0.0], 0.0, [1.97, 2.37], 6.25, 7.15); block(&mut b, white, 0, [0.0, 0.0], 0.0, [2.3, 2.7], 7.15, 7.35); block(&mut b, white, 0, [-0.8, 0.0], 0.0, [0.06, 0.06], 7.35, 10.2); block(&mut b, white, 0, [-0.8, 0.0], 0.0, [0.05, 0.9], 9.0, 9.1);
    b.finish_whole(p, "boat")
}
/// Where a boat is at a moment.
pub fn sail(line: &[[f64; 3]], size: f64, time: f64) -> Pose {
    let len: f64 = line.windows(2).map(|w| seg(w[0], w[1])).sum(); let span = (len - BOAT[0] - 2.0).max(0.0); let run = 1.5 * span / KNOTS; let t = time.rem_euclid(2.0 * (run + STAY)); let ease = |x: f64| { let x = x.clamp(0.0, 1.0); x * x * (3.0 - 2.0 * x) }; let go = if run < 1e-6 { 0.0 } else if t < run + STAY { ease((t - STAY) / run) } else { 1.0 - ease((t - run - 2.0 * STAY) / run) };
    let mut s = 0.5 * BOAT[0] + 1.0 + go * span; for w in line.windows(2) { let l = seg(w[0], w[1]); if s <= l || std::ptr::eq(w, &line[line.len() - 2..]) { let k = s / l.max(1e-9); let p = |i: usize| w[0][i] + (w[1][i] - w[0][i]) * k; return Pose { x: p(0).rem_euclid(size), y: p(1).rem_euclid(size), z: p(2) + 0.03 * (time * 0.9).sin(), yaw: (w[1][1] - w[0][1]).atan2(w[1][0] - w[0][0]), slope: 0.004 * (time * 0.7).sin(), bank: 0.008 * (time * 0.55 + 1.0).sin() } } s -= l } Pose::default()
}
/// Courses on the water, and a ramp from each end up to the road that stops there.
pub fn slips(m: &Map, net: &Net, land: &Land, f: &Stuff, b: &mut Builder, out: &mut Scene) {
    for v in &m.ferries { let v: Vec<[f64; 2]> = v.iter().map(|p| [p[0] + net.origin[0], p[1] + net.origin[1]]).collect(); let mid = v[v.len() / 2]; let c = [0.5 * (v[0][0] + mid[0]), 0.5 * (v[0][1] + mid[1])]; let Some(z) = land.water(mid[0], mid[1]).or_else(|| land.water(c[0], c[1])) else { continue }; let line: Vec<P> = v.iter().map(|p| [p[0], p[1], z]).collect();
        for (p, q) in [(line[0], line[1]), (line[line.len() - 1], line[line.len() - 2])] { // the nearest end of a road
            let near = m.roads.iter().filter(|r| r.junction.is_none()).flat_map(|r| [r.point(0.0, 0.0, 0.0), r.point(r.len, 0.0, 0.0)]).map(|e| [e[0] + net.origin[0], e[1] + net.origin[1], e[2]]).min_by(|a, b| seg(*a, p).total_cmp(&seg(*b, p))).filter(|e| seg(*e, p) < 60.0); let Some(e) = near else { continue };
            let id = out.objects; out.objects += 1; let l = seg(q, p); let u = [(p[0] - q[0]) / l, (p[1] - q[1]) / l]; let foot = [p[0] + u[0] * 3.0, p[1] + u[1] * 3.0]; let k = seg(e, [foot[0], foot[1], 0.0]).max(0.1); let d = [(e[0] - foot[0]) / k, (e[1] - foot[1]) / k]; let wide = 3.6;
            let row = |c: [f64; 2], d: [f64; 2], h: Option<f64>| { let n = [-d[1] * wide, d[0] * wide]; let top = [-1.0, -0.5, 0.0, 0.5, 1.0].iter().map(|i| land.height(c[0] + n[0] * i, c[1] + n[1] * i) + 0.10).fold(z + 1.0, f64::max); let h = h.unwrap_or(top); [[c[0] + n[0], c[1] + n[1], h], [c[0] - n[0], c[1] - n[1], h]] };
            let n = (k / 2.0).ceil(); let mut rows = vec![row([p[0] - u[0] * 0.2, p[1] - u[1] * 0.2], u, Some(z + 1.0))]; for i in 0..n as usize { let s = k * i as f64 / n; rows.push(row([foot[0] + d[0] * s, foot[1] + d[1] * s], d, None)) } rows.push(row([e[0], e[1]], d, Some(e[2] + 0.02)));
            for w in rows.windows(2) { b.poly(f.bridge, id, &[w[0][0], w[0][1], w[1][1], w[1][0]], [0.0, 0.0, 1.0]); for (i, s) in [(0, 1.0), (1, -1.0)] { let low = |p: P| [p[0], p[1], p[2] - 5.0]; b.poly(f.bridge, id, &[w[0][i], w[1][i], low(w[1][i]), low(w[0][i])], [-u[1] * s, u[0] * s, 0.0]); let (x, y) = (w[0][i], w[1][i]); out.obstacles.push(Obb { x: 0.5 * (x[0] + y[0]), y: 0.5 * (x[1] + y[1]), z: 0.5 * (x[2] + y[2]), yaw: (y[1] - x[1]).atan2(y[0] - x[0]), hx: 0.5 * seg(x, y), hy: 0.1 }) } }
            let low = |p: P| [p[0], p[1], p[2] - 5.0]; b.poly(f.bridge, id, &[rows[0][0], rows[0][1], low(rows[0][1]), low(rows[0][0])], [-u[0], -u[1], 0.0]) }
        out.ferries.push(line) }
}
/// Metres from the middle of the nearest motorway, up to about 100.
pub struct Fast { size: f64, cells: HashMap<(i32, i32), Vec<[f64; 2]>> }
impl Fast { pub fn new(m: &Map, net: &Net) -> Fast { let mut f = Fast { size: net.size, cells: HashMap::new() }; for r in m.roads.iter().filter(|r| r.motorway) { for i in 0..=(r.len / 8.0) as usize { let p = r.line((i as f64 * 8.0).min(r.len)); let q = [p[0] + net.origin[0], p[1] + net.origin[1]]; f.cells.entry(((q[0] / 64.0) as i32, (q[1] / 64.0) as i32)).or_default().push(q) } } f }
    pub fn far(&self, x: f64, y: f64) -> f64 { let c = [(x / 64.0) as i32, (y / 64.0) as i32]; (-1..=1).flat_map(|i| (-1..=1).map(move |j| (c[0] + i, c[1] + j))).filter_map(|c| self.cells.get(&c)).flatten().map(|p| wrap(p[0] - x, self.size).hypot(wrap(p[1] - y, self.size))).fold(f64::MAX, f64::min) } }

#[cfg(test)] mod tests {
    use super::*;
    fn region() -> (Map, Net) { let m = crate::xodr::read(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/region.xodr")).unwrap()).unwrap(); let n = Net::from_map(&m).unwrap(); (m, n) }
    #[test] fn water_is_found_where_it_is_drawn() { let (m, net) = region(); let z = Zones::new(&m, &net); let land = Land::new(&net, &[], &z); let (mut dry, mut n) = (0, 0); for i in 0..200 { for j in 0..200 { let (x, y) = (net.size * i as f64 / 200.0, net.size * j as f64 / 200.0); if land.water(x, y).is_some() { n += 1; if !z.wet(x, y) { dry += 1 } } } }
        assert!(n > 300 && dry == 0) }
    #[test] fn the_region_has_every_kind_of_road() { let (m, net) = region(); let n = |k: Build| m.roads.iter().flat_map(|r| &r.works).filter(|w| w.kind == k).count(); assert!(n(Build::Bridge) >= 6 && n(Build::Tunnel) >= 2 && n(Build::Cut) >= 4); assert!(m.roads.iter().any(|r| r.motorway) && m.roads.iter().any(|r| r.sections[0].sides.iter().flatten().any(|l| l.dirt)) && m.ferries.len() == 1); let three = net.quads.iter().any(|q| { let (x, y) = ((q.p[0][0] + q.p[2][0]) * 0.5, (q.p[0][1] + q.p[2][1]) * 0.5); let mut z: Vec<f64> = [(0.0, 0.0), (15.0, 0.0), (-15.0, 0.0), (0.0, 15.0), (0.0, -15.0)].iter().flat_map(|d| net.quads_at(x + d.0, y + d.1).filter_map(move |q| q.height(x + d.0, y + d.1))).collect(); z.sort_by(f64::total_cmp); z.dedup_by(|a, b| (*a - *b).abs() < 3.0); z.len() >= 3 }); assert!(three, "three levels within a few steps") }
    #[test] fn a_ferry_keeps_to_its_course() { let l = [[100.0, 100.0, -2.0], [100.0, 180.0, -2.0]]; let mut old = sail(&l, 1000.0, 0.0); let (mut lo, mut hi) = (f64::MAX, f64::MIN); for i in 1..4000 { let p = sail(&l, 1000.0, i as f64 * 0.05); assert!((p.y - old.y).abs() < 0.05 * KNOTS * 1.01 && (p.x - 100.0).abs() < 1e-9); lo = lo.min(p.y); hi = hi.max(p.y); old = p } assert!((lo - 113.0).abs() < 0.01 && (hi - 167.0).abs() < 0.01, "{lo} {hi}") }
}
