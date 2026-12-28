//! The town around the roads of an OpenDRIVE map: buildings along the pavements, trees, street furniture, signs and parked cars.
//! Everything follows the curves and slopes of the roads; what an OpenDRIVE file does not say is made up from the seed.
use crate::{city::{Kit, Scene, Tile, FREE}, gpu::R, ground::{self, Land, Look, P}, net::{lift, overlap, paved, Net, Obb}, pack::Pack, scene::{place, Instance, Rng, TILE}, sim::frame, xodr::{Map, Road}};
use std::{collections::HashMap, f64::consts::{FRAC_PI_2 as Q, PI}};

/// One pavement of a road at one place: its two edges, sideways and in height.
struct Kerb { inner: f64, outer: f64, h: [f64; 2] }
fn kerb(r: &Road, side: usize, s: f64) -> Option<Kerb> { let k = r.section(s.clamp(0.0, r.len - 1e-6)); let l = r.sections[k].sides[side].iter().rfind(|l| l.walkable())?; let (a, b) = (r.border(k, l.id - l.id.signum(), s), r.border(k, l.id, s)); ((b - a).abs() > 0.8).then(|| Kerb { inner: a, outer: b, h: lift(r, k, l.id, s) }) }
/// Middle and width of the parking lane.
fn bay(r: &Road, side: usize, s: f64) -> Option<(f64, f64)> { let k = r.section(s.clamp(0.0, r.len - 1e-6)); let l = r.sections[k].sides[side].iter().find(|l| l.kind == "parking")?; let (a, b) = (r.border(k, l.id - l.id.signum(), s), r.border(k, l.id, s)); Some(((a + b) * 0.5, (b - a).abs())) }
/// A building that has found its place. `corner`: first corner of the front, on the wall; `edge`: the pavement in front of it.
struct Plot { corner: [f64; 2], yaw: f64, w: usize, deep: f64, top: f64, low: f64, door: usize, edge: Vec<P>, walk: u32 }
impl Plot {
    fn at(&self, a: f64, d: f64) -> [f64; 2] { let (s, c) = self.yaw.sin_cos(); [self.corner[0] + c * a - s * d, self.corner[1] + s * a + c * d] }
    fn body(&self) -> Obb { let l = self.w as f64 * 3.0; let m = self.at(l * 0.5, 0.15 + self.deep * 0.5); Obb { x: m[0], y: m[1], z: 0.0, yaw: self.yaw, hx: l * 0.5 - 0.06, hy: self.deep * 0.5 + 0.1 } }
    fn front(&self, p: P, d: f64) -> P { let (s, c) = self.yaw.sin_cos(); let q = self.at((p[0] - self.corner[0]) * c + (p[1] - self.corner[1]) * s, d); [q[0], q[1], p[2]] }
}
/// Is a rectangle free of road and pavement? Checked every metre; the narrowest lane is wider.
fn clear(net: &Net, o: &Obb, margin: f64) -> bool { let (s, c) = o.yaw.sin_cos(); let (hx, hy) = (o.hx + margin, o.hy + margin); let n = |h: f64| (2.0 * h).ceil() as i32; let (nx, ny) = (n(hx), n(hy)); (0..=ny).all(|j| { let d = -hy + 2.0 * hy * j as f64 / ny as f64; (0..=nx).all(|i| { let a = -hx + 2.0 * hx * i as f64 / nx as f64; net.ground(o.x + c * a - s * d, o.y + s * a + c * d).is_none() }) }) }
/// Boxes on the plan, by 32 m cell.
struct Taken { size: f64, all: Vec<Obb>, cells: HashMap<(i32, i32), Vec<u32>> }
impl Taken {
    fn reach(o: &Obb) -> impl Iterator<Item = (i32, i32)> { let r = o.hx.hypot(o.hy); let c = |v: f64| (v / 32.0).floor() as i32; let (x0, x1, y0, y1) = (c(o.x - r), c(o.x + r), c(o.y - r), c(o.y + r)); (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| (x, y))) }
    fn free(&self, o: &Obb) -> bool { Self::reach(o).all(|c| self.cells.get(&c).is_none_or(|v| v.iter().all(|i| !overlap(&self.all[*i as usize], o, self.size)))) }
    fn add(&mut self, o: Obb) { for c in Self::reach(&o) { self.cells.entry(c).or_default().push(self.all.len() as u32) } self.all.push(o) }
}

/// Things at the edge of a road: `turn` 0 looks along s on the left side, against it on the right, like the kerb of a city block.
struct Edge<'a> { r: &'a Road, side: usize, o: [f64; 2], keep: Vec<[f64; 2]> }
impl Edge<'_> {
    fn sign(&self) -> f64 { if self.side == 0 { 1.0 } else { -1.0 } }
    fn p(&self, s: f64, t: f64, up: f64) -> P { let p = self.r.point(s, t, up); [p[0] + self.o[0], p[1] + self.o[1], p[2]] }
    fn yaw(&self, s: f64) -> f64 { self.r.line(s)[2] + if self.side == 0 { 0.0 } else { PI } }
    /// Point on the pavement, `d` metres from the kerb.
    fn walk(&self, s: f64, d: f64) -> Option<P> { let k = kerb(self.r, self.side, s)?; let w = (k.outer - k.inner).abs(); let f = d / w; (d < w - 0.05).then(|| self.p(s, k.inner + self.sign() * d, k.h[0] + (k.h[1] - k.h[0]) * f)) }
    /// Not at a crossing or a junction.
    fn quiet(&self, s: f64, margin: f64) -> bool { s > margin + 2.0 && s < self.r.len - margin - 2.0 && self.keep.iter().all(|k| s < k[0] - margin || s > k[1] + margin) }
}

fn plots(m: &Map, net: &Net, rng: &mut Rng, taken: &mut Taken, walk: &dyn Fn(&Road) -> u32) -> Vec<Plot> {
    let mut v = vec![];
    for r in m.roads.iter().filter(|r| r.junction.is_none()) { for side in 0..2 {
        let e = Edge { r, side, o: net.origin, keep: vec![] }; let mut s = 2.0; let edge = |s: f64| kerb(r, side, s).map(|k| e.p(s, k.outer, k.h[1]));
        while s < r.len - 13.0 { let Some(a) = edge(s) else { s += 2.0; continue }; let mut found = None; let most = 4 + rng.below(6);
            'sizes: for w in (4..=most).rev() { let long = w as f64 * 3.0; let mut pts = vec![a]; let mut q = s; loop { q += 0.5; if q > r.len - 1.0 { continue 'sizes } let Some(p) = edge(q) else { continue 'sizes }; pts.push(p); if (p[0] - a[0]).hypot(p[1] - a[1]) >= long + 0.02 { break } }
                let b = pts[pts.len() - 1]; let (first, last) = if side == 0 { (a, b) } else { (b, a) }; let yaw = (last[1] - first[1]).atan2(last[0] - first[0]); let (sn, cs) = yaw.sin_cos(); let into = |p: P| -sn * (p[0] - first[0]) + cs * (p[1] - first[1]); let set = pts.iter().map(|p| into(*p)).fold(0.0, f64::max) + 0.04; if set > 1.2 { continue }
                let (top, low) = pts.iter().fold((f64::MIN, f64::MAX), |z, p| (z.0.max(p[2]), z.1.min(p[2]))); if top - low > 1.5 && w > 4 { continue }
                if side == 1 { pts.reverse() } let door = if top - low < 0.12 { rng.below(w) } else if pts[0][2] > pts[pts.len() - 1][2] { 0 } else { w - 1 }; // steps and slopes: the door is where the pavement is highest
                for deep in [12.0, 9.0, 7.0] { let p = Plot { corner: [first[0] - sn * set, first[1] + cs * set], yaw, w, deep, top, low, door, edge: pts.clone(), walk: walk(r) }; let body = p.body(); let mut inner = body; inner.hy -= 0.1; let shift = 0.1; inner.x -= sn * shift; inner.y += cs * shift; if clear(net, &inner, 0.0) && taken.free(&body) { found = Some((p, body, q)); break 'sizes } } }
            match found { Some((p, body, q)) => { taken.add(body); v.push(p); s = q + if rng.f() < 0.22 { rng.range(3.0, 9.0) } else { 0.02 } } None => s += 1.5 } } } }
    v
}
/// The model for a sign, by its German number.
fn sign(g: &crate::xodr::Signal) -> Option<&'static str> { Some(match (g.kind.as_str(), g.value) { ("205", _) => "ts_yield", ("206", _) => "ts_stop", ("274", v) if v <= 35.0 => "ts_limit30", ("274", v) if v <= 45.0 => "ts_limit40", ("274", v) if v <= 55.0 => "ts_limit50", ("267", _) => "ts_noentry", ("220", _) => "ts_oneway", ("283" | "286", _) => "ts_noparking", ("314", _) => "ts_parking", ("350", _) => "ts_crossing", _ => return None }) }

pub fn build(p: &mut Pack, m: &Map, net: &Net, seed: u64) -> R<Scene> {
    let mut unknown: HashMap<String, usize> = HashMap::new(); for g in m.roads.iter().flat_map(|r| &r.signals).filter(|g| !g.dynamic && !g.reference && sign(g).is_none()) { *unknown.entry(format!("sign {} {}", g.kind, g.value)).or_default() += 1 }
    let mut unknown: Vec<_> = unknown.into_iter().collect(); unknown.sort(); for (k, n) in unknown { eprintln!("the map: skipped {n} x {k}, no model for it") }
    let mut out = Scene { side: net.side, wrap: true, objects: 1, ..Default::default() }; let kit = Kit::new(p)?; let mut rng = Rng::new(seed ^ 0x51DE);
    let grass = p.mesh("box_grass_leafy_grass")?;
    let look = Look { road: p.material(kit.road[0]), walk: p.material(p.mesh("box_walk_concrete_pavement")?), kerb: p.material(kit.kerb), white: p.material(kit.white), yellow: p.material(kit.yellow), grass: p.tinted(grass, [0.45, 0.62, 0.42]) };
    let mut b = ground::roads(m, net, &look, &mut out); let mut taken = Taken { size: net.size, all: vec![], cells: HashMap::new() };
    let plots = plots(m, net, &mut rng, &mut taken, &|_| look.walk);
    // High buildings and gardens inside the blocks.
    let roads: Vec<[f64; 2]> = net.paths.iter().flat_map(|p| (0..=(p.len / 8.0) as usize).map(move |i| { let q = p.pose((i as f64 * 8.0).min(p.len)); [q.x, q.y] })).collect();
    let cells = ((net.size / 96.0) as i32).max(1); let cell = |x: f64| (x.rem_euclid(net.size) / net.size * cells as f64) as i32; let mut near: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new(); for r in roads { near.entry((cell(r[0]), cell(r[1]))).or_default().push(r) } // distance to the nearest road, right up to 96 m
    let far = |x: f64, y: f64| (-1..=1).flat_map(|b| (-1..=1).map(move |a| (a, b))).filter_map(|(a, b)| near.get(&((cell(x) + a).rem_euclid(cells), (cell(y) + b).rem_euclid(cells)))).flatten().map(|r| crate::net::wrap(r[0] - x, net.size).powi(2) + crate::net::wrap(r[1] - y, net.size).powi(2)).fold(f64::MAX, f64::min).sqrt();
    let mut towers = vec![]; for _ in 0..400 { if towers.len() >= 12 { break } let (x, y) = (rng.range(0.0, net.size), rng.range(0.0, net.size)); let o = Obb { x, y, z: 0.0, yaw: rng.range(0.0, PI), hx: rng.range(10.0, 17.0), hy: rng.range(10.0, 17.0) }; let d = far(x, y); if !(22.0..90.0).contains(&d) || !clear(net, &o, 3.0) || !taken.free(&Obb { hx: o.hx + 4.0, hy: o.hy + 4.0, ..o }) { continue } taken.add(o); towers.push(o) }
    // The land stays below roads, forecourts and floors.
    let mut under: Vec<[P; 4]> = vec![]; for q in &plots { let l = q.w as f64 * 3.0; let z = |c: [f64; 2]| [c[0], c[1], q.top - 0.05]; under.push([z(q.at(0.0, 0.3)), z(q.at(l, 0.3)), z(q.at(l, q.deep)), z(q.at(0.0, q.deep))]); for w in q.edge.windows(2) { under.push([w[0], w[1], q.front(w[1], 0.3), q.front(w[0], 0.3)]) } }
    let land = Land::new(net, &under); land.build(&mut b, look.grass, &mut out);
    for q in &plots { let id = out.objects; out.objects += 1; for w in q.edge.windows(2) { b.poly(q.walk, id, &[w[0], w[1], q.front(w[1], 0.33), q.front(w[0], 0.33)], [0.0, 0.0, 1.0]) } }
    let mut t = Tile { out: &mut out, r: Rng::new(seed ^ 0xB0B), o: [0.0; 2], pack: p, front: [0.0; 3], up: 0.0 };
    for q in &plots { t.o = [0, 1].map(|k| (q.corner[k] / TILE).floor() * TILE); t.front = [q.corner[0] - t.o[0], q.corner[1] - t.o[1], q.yaw]; t.up = q.top - 0.14; let l = q.w as f64 * 3.0;
        let bottom = (0..=4).flat_map(|i| [0.0, q.deep].map(|d| q.at(l * i as f64 / 4.0, d))).map(|c| land.height(c[0], c[1])).fold(q.low, f64::min) - 0.6; let id = t.out.objects; t.house(&kit, FREE, 0.0, 0, q.w, q.deep, Some(q.door), 7, false);
        let c = q.at(l * 0.5, 0.17 + q.deep * 0.5); let top = q.top - 0.02; t.up = 0.0; t.slab_at(c[0] - t.o[0], c[1] - t.o[1], bottom, [l - 0.02, q.deep + 0.26, top - bottom], q.yaw, kit.kerb, id) }
    t.o = [0.0; 2]; let low = |o: &Obb| { let (s, c) = o.yaw.sin_cos(); [-1.0, 0.0, 1.0].iter().flat_map(|a| [-1.0, 0.0, 1.0].map(|d| { let (a, d) = (a * o.hx, d * o.hy); land.height(o.x + c * a - s * d, o.y + s * a + c * d) })).fold(f64::MAX, f64::min) };
    for o in &towers { let z = low(o) - 0.3; let h = t.r.range(26.0, 74.0); let (id, k, rm) = (t.id(), t.pick(&kit.towers), t.pick(&kit.roof)); t.slab_at(o.x, o.y, z, [2.0 * o.hx, 2.0 * o.hy, h], o.yaw, k, id); t.slab_at(o.x, o.y, z + h, [2.0 * o.hx - 0.6, 2.0 * o.hy - 0.6, 0.08], o.yaw, rm, id); for _ in 0..4 { let (k, a, d) = (t.pick(&kit.rooftop), t.r.range(-0.7, 0.7) * o.hx, t.r.range(-0.7, 0.7) * o.hy); let (s, c) = o.yaw.sin_cos(); t.put(o.x + c * a - s * d, o.y + s * a + c * d, z + h + 0.08, 1.8, o.yaw, k, id) } }
    for r in m.roads.iter() { street(&mut t, &kit, r, net) }
    // Trees and shrubs on open land: gardens behind the houses, woods farther out.
    let n = (net.size * net.size / 90.0) as usize; for _ in 0..n { let (x, y) = (t.r.range(0.0, net.size), t.r.range(0.0, net.size)); let d = far(x, y); let k = std::f64::consts::TAU / net.size; let wood = (7.0 * k * x + 1.3).sin() * (6.0 * k * y).cos() + 0.6 * (13.0 * k * x).cos() * (15.0 * k * y + 0.7).sin(); let chance = if d < 60.0 { 0.35 } else if wood > 0.35 { 0.85 } else { 0.04 }; if t.r.f() > chance { continue }
        let tree = d >= 60.0 || t.r.f() < 0.45; let r = if tree { 1.6 } else { 0.6 }; let o = Obb { x, y, z: 0.0, yaw: 0.0, hx: r, hy: r }; if !clear(net, &o, if tree { 0.6 } else { 0.2 }) || !taken.free(&o) { continue }
        let (k, s, yaw, id) = (if tree { t.pick(&kit.trees) } else { t.pick(&kit.shrubs) }, t.r.range(0.7, 1.2), t.r.range(0.0, 6.2), t.id()); t.put(x, y, land.height(x, y) - 0.06, s, yaw, k, id) }
    b.finish(p, &mut out)?; Ok(out)
}

/// Kerbside things of one road: trees, lamps, benches, signs, parked cars, and wear on the surface.
fn street(t: &mut Tile, kit: &Kit, r: &Road, net: &Net) {
    let keep: Vec<[f64; 2]> = r.objects.iter().filter(|o| o.kind == "crosswalk" && !o.outline.is_empty()).map(|o| o.outline.iter().fold([f64::MAX, f64::MIN], |a, p| [a[0].min(p[0]), a[1].max(p[0])])).collect(); let normal = r.junction.is_none();
    if normal { for side in 0..2 { let e = Edge { r, side, o: net.origin, keep: keep.clone() }; let signs: Vec<f64> = r.signals.iter().filter(|s| (s.t > 0.0) == (side == 0)).map(|s| s.s).collect(); let quiet = |s: f64, m: f64| e.quiet(s, m) && signs.iter().all(|k| (k - s).abs() > 1.2);
        let tree = t.pick(&kit.trees); let mut s = 6.0 + t.r.range(0.0, 3.0); let mut i = 0;
        while s < r.len - 5.0 { if quiet(s, 3.0) { if let Some(q) = e.walk(s, 0.5) { let yaw = e.yaw(s);
                if i % 3 == 0 { let id = t.id(); t.put(q[0], q[1], q[2], 1.35, yaw, kit.lamp, id); t.lamp_at(q, 11.0, 24.0) } else if t.r.f() < 0.8 { let (id, k, y) = (t.id(), t.r.range(0.6, 0.85), t.r.range(0.0, 6.2)); t.put(q[0], q[1], q[2] - 0.05, k, y, tree, id) } }
                if t.r.f() < 0.3 { let s = s + 3.6; if quiet(s, 2.0) { if let Some(q) = e.walk(s, 0.5) { let (k, id) = (t.pick(&kit.kerbside), t.id()); t.put(q[0], q[1], q[2], 1.0, e.yaw(s), k, id) } } } } s += t.r.range(7.2, 8.4); i += 1 }
        // Parked cars, along the slope, in the direction of their side. They are obstacles.
        let mut s = 5.0; while s < r.len - 5.0 { let fits = |s: f64| bay(r, side, s).filter(|b| b.1 > 1.85); if e.quiet(s, 6.0) && fits(s - 2.6).is_some() && fits(s + 2.6).is_some() && t.r.f() < 0.6 { let b = fits(s).unwrap_or((0.0, 0.0)); if b.1 > 0.0 { let q = e.p(s, b.0, 0.0); let ahead = if (side == 0) != r.left_hand { PI } else { 0.0 } + if t.r.f() < 0.06 { PI } else { 0.0 }; let (_, slope, bank) = r.height(s); let g = if ahead.cos() > 0.0 { 1.0 } else { -1.0 }; let (k, id) = (t.pick(&kit.parked), t.id()); let yaw = r.line(s)[2] + ahead; t.out.instances.push(tilted(q, yaw, g * slope, g * bank.tan(), k, id)); let m = &t.pack.meshes[k as usize]; t.out.obstacles.push(Obb { x: q[0], y: q[1], z: q[2], yaw, hx: m.ext[0] as f64 * 0.5, hy: m.ext[1] as f64 * 0.5 }) } } s += 6.4 } } }
    // Signs of the map; the lights are run by the simulator.
    for g in r.signals.iter().filter(|g| !g.dynamic && !g.reference) { let Some(name) = sign(g) else { continue }; let Ok(k) = t.pack.mesh(name) else { continue };
        let q = r.point(g.s, g.t, g.z); let yaw = r.line(g.s)[2] + if g.facing < 0 { PI } else { 0.0 } + g.turn - Q; let id = t.id(); t.put(q[0] + net.origin[0], q[1] + net.origin[1], q[2], 1.0, yaw, k, id) }
    // Wear and covers.
    let width = |s: f64| { let k = r.section(s); let mut w = [0.0f64; 2]; for (i, sd) in r.sections[k].sides.iter().enumerate() { for l in sd.iter().take_while(|l| paved(&l.kind)) { w[i] = r.border(k, l.id, s) } } w }; let half = width(r.len * 0.5); let area = r.len * (half[0] - half[1]) * if normal { 1.0 } else { 0.25 };
    for (set, n, lo, hi) in [(&kit.patches, 5.0, 1.6, 4.0), (&kit.cracks, 9.0, 3.0, 7.0), (&kit.tyre, 3.0, 5.0, 9.0), (&kit.oil, 5.0, 0.8, 1.8), (&kit.holes, 3.0, 0.75, 0.85)] { let n = area * n / 4300.0; for _ in 0..n as usize + (t.r.f() < n.fract()) as usize {
        let s = t.r.range(0.0, r.len - 1e-3); let w = width(s); let (l, turns, k) = (t.r.range(lo, hi), t.r.below(4), t.pick(set)); let long = std::ptr::eq(set, &kit.tyre); let wide = if long { l * 0.5 } else { l }; if w[0] - w[1] < wide + 1.0 || s < l * 0.5 || s > r.len - l * 0.5 { continue } let c = t.r.range(w[1] + 0.5 * wide + 0.3, w[0] - 0.5 * wide - 0.3);
        let d = 0.4; let (a, z) = ((s - d).max(0.0), (s + d).min(r.len)); let q = |s: f64, c: f64| { let p = r.point(s, c, 0.0); [p[0] + net.origin[0], p[1] + net.origin[1], p[2]] }; let unit = |a: P, b: P| { let v: P = std::array::from_fn(|k| b[k] - a[k]); let l = v.iter().map(|v| v * v).sum::<f64>().sqrt(); v.map(|v| v / l) }; let (f, side) = (unit(q(a, c), q(z, c)), unit(q(s, c - d), q(s, c + d)));
        let (mut u, mut v) = (side.map(|v| -v), f); if !long { for _ in 0..turns { (u, v) = (v, u.map(|v| -v)) } } t.decal_at(q(s, c), u.map(|k| k * wide * 0.5), v.map(|k| k * l * 0.5), 0.12, k) } }
}
/// Like `place`, on a slope.
fn tilted(p: P, yaw: f64, slope: f64, bank: f64, mesh: u32, id: u32) -> Instance { let mut i = place(p, 1.0, yaw, mesh, id); let f = frame(yaw, slope, bank); for r in 0..3 { for c in 0..3 { i.rows[r][c] = f[c][r] as f32 } } i }

impl Tile<'_> {
    /// A street lamp's light above `q`, anywhere in the world.
    fn lamp_at(&mut self, q: P, power: f64, radius: f64) { let o = self.o; self.o = [0, 1].map(|k| (q[k] / TILE).floor() * TILE); self.lamp(q[0] - self.o[0], q[1] - self.o[1], q[2] + 4.45, power, radius); self.o = o }
    fn decal_at(&mut self, c: P, u: P, v: P, depth: f64, mesh: u32) { let o = self.o; self.o = [0, 1].map(|k| (c[k] / TILE).floor() * TILE); self.decal([c[0] - self.o[0], c[1] - self.o[1], c[2]], u, v, depth, mesh, false); self.o = o }
}
