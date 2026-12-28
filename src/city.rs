//! The city scene: a repeating (toroidal) grid of 128 m tiles with several block types, street furniture, decals and lamps.
use crate::{gpu::R, pack::Pack, scene::{self, Instance, Rng, ROAD, TILE}, net::Obb};
use bytemuck::{Pod, Zeroable};
use std::f64::consts::{FRAC_PI_2 as Q, PI};

/// A texture projected onto static surfaces. Rows map tile-relative metres to (u, v, depth), each in [-0.5, 0.5] inside.
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Decal { pub rows: [[f32; 4]; 3], pub tile: u32, pub material: u32, pub marking: u32, pub pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Light { pub pos: [f32; 3], pub radius: f32, pub dir: [f32; 3], pub cone: f32, pub color: [f32; 3], pub tile: u32 }
/// Everything that does not move. `wrap`: the city repeats, so there is no edge to drive off.
#[derive(Default)] pub struct Scene { pub instances: Vec<Instance>, pub side: usize, pub wrap: bool, pub objects: u32, pub decals: Vec<Decal>, pub lights: Vec<Light>, pub obstacles: Vec<Obb> }

const WALK: f64 = 3.6;
const LEN: f64 = TILE - ROAD;

struct Sets { all: Vec<(String, u32)> }
impl Sets {
    fn starting(&self, p: &str) -> Vec<u32> { self.all.iter().filter(|(n, _)| n.starts_with(p)).map(|x| x.1).collect() }
    fn any(&self, ps: &[&str]) -> R<Vec<u32>> { let v: Vec<u32> = ps.iter().flat_map(|p| self.starting(p)).collect(); if v.is_empty() { Err(format!("the pack has no mesh named {ps:?}").into()) } else { Ok(v) } }
}
pub(crate) struct Style { g: Vec<u32>, door: u32, up: Vec<u32>, wall: u32, crown: u32, pier: u32, plaster: bool }

/// Side number of a front that stands anywhere, at any angle (see `Tile::front`).
pub(crate) const FREE: usize = 4;
/// `front`: where side `FREE` begins (its first corner, on the wall) and its angle; `up`: height of the ground everything stands on.
pub(crate) struct Tile<'a> { pub out: &'a mut Scene, pub r: Rng, pub o: [f64; 2], pub pack: &'a Pack, pub front: [f64; 3], pub up: f64 }
impl Tile<'_> {
    pub fn id(&mut self) -> u32 { self.out.objects += 1; self.out.objects - 1 }
    pub fn pick(&mut self, v: &[u32]) -> u32 { v[self.r.below(v.len())] }
    /// Box from its centre in the tile, bottom and size.
    fn slab(&mut self, x: f64, y: f64, z0: f64, s: [f64; 3], mesh: u32, id: u32) { self.slab_at(x, y, z0, s, 0.0, mesh, id) }
    pub fn slab_at(&mut self, x: f64, y: f64, z0: f64, s: [f64; 3], turn: f64, mesh: u32, id: u32) { let mut i = scene::make_box([self.o[0] + x, self.o[1] + y, self.up + z0 + s[2] * 0.5], s, turn, scene::Mat::Road, id); (i.mesh, i.material) = (mesh, id); self.out.instances.push(i) }
    pub fn put(&mut self, x: f64, y: f64, z: f64, s: f64, yaw: f64, mesh: u32, id: u32) { self.out.instances.push(scene::place([self.o[0] + x, self.o[1] + y, self.up + z], s, yaw, mesh, id)) }
    /// Street-side frame of block side `sd`: `a` runs along the kerb, `d` from the kerb into the block.
    fn at(&self, sd: usize, a: f64, d: f64) -> (f64, f64) { match sd { FREE => { let (s, c) = self.front[2].sin_cos(); let d = d - WALK; (self.front[0] + c * a - s * d, self.front[1] + s * a + c * d) } 0 => (ROAD + a, ROAD + d), 1 => (TILE - d, ROAD + a), 2 => (TILE - a, TILE - d), _ => (ROAD + d, TILE - a) } }
    fn turn(&self, sd: usize) -> f64 { if sd == FREE { self.front[2] } else { sd as f64 * Q } }
    fn side(&mut self, sd: usize, a: f64, d: f64, z: f64, s: f64, yaw: f64, mesh: u32, id: u32) { let (x, y) = self.at(sd, a, d); let q = self.turn(sd) + yaw; self.put(x, y, z, s, q, mesh, id) }
    fn block(&mut self, sd: usize, a: f64, d: f64, z: f64, s: f64, yaw: f64, mesh: u32, id: u32) {
        self.side(sd, a, d, z, s, yaw, mesh, id); let (x, y) = self.at(sd, a, d); let m = &self.pack.meshes[mesh as usize];
        self.out.obstacles.push(Obb { x: self.o[0] + x, y: self.o[1] + y, z: self.up, yaw: self.turn(sd) + yaw, hx: m.ext[0] as f64 * 0.5 * s, hy: m.ext[1] as f64 * 0.5 * s });
    }
    /// `c`: centre, `u`, `v`: half axes in metres (image right and up); `n` is the outward normal, `depth` the reach.
    pub fn decal(&mut self, c: [f64; 3], u: [f64; 3], v: [f64; 3], depth: f64, mesh: u32, marking: bool) {
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; let l = dot(n, n).sqrt();
        let row = |a: [f64; 3], k: f64| [(a[0] * k) as f32, (a[1] * k) as f32, (a[2] * k) as f32, (-dot(a, c) * k) as f32];
        let tile = (self.o[0] / TILE) as u32 | ((self.o[1] / TILE) as u32) << 16; let material = self.pack.material(mesh);
        self.out.decals.push(Decal { rows: [row(u, 0.5 / dot(u, u)), row(v, 0.5 / dot(v, v)), row(n, 0.5 / (l * depth))], tile, material, marking: marking as u32, pad: 0 });
    }
    fn ground(&mut self, x: f64, y: f64, z: f64, w: f64, l: f64, yaw: f64, mesh: u32, marking: bool) { let (s, c) = yaw.sin_cos(); self.decal([x, y, self.up + z], [s * w * 0.5, -c * w * 0.5, 0.0], [c * l * 0.5, s * l * 0.5, 0.0], 0.12, mesh, marking) }
    /// On the street face of side `sd`; `z` is the centre height, `d` the wall's distance from the kerb.
    fn on_wall(&mut self, sd: usize, a: f64, d: f64, z: f64, w: f64, h: f64, mesh: u32) { let (x, y) = self.at(sd, a, d); let (s, c) = self.turn(sd).sin_cos(); self.decal([x, y, self.up + z], [c * w * 0.5, s * w * 0.5, 0.0], [0.0, 0.0, h * 0.5], 0.35, mesh, false) }
    pub fn lamp(&mut self, x: f64, y: f64, z: f64, power: f64, radius: f64) {
        let (tx, ty) = ((self.o[0] / TILE) as u32, (self.o[1] / TILE) as u32); let p = power as f32;
        self.out.lights.push(Light { pos: [x as f32, y as f32, (self.up + z) as f32], radius: radius as f32, dir: [0.0, 0.0, -1.0], cone: -0.25, color: [p * 1.7, p * 1.2, p * 0.68], tile: tx | ty << 16 });
    }
    /// A building of `w` modules of 3 m, from module `from` of the front of side `sd`, `deep` metres deep; `at`: module of the door, if it matters.
    pub fn house(&mut self, k: &Kit, sd: usize, margin: f64, from: usize, w: usize, deep: f64, at: Option<usize>, most: usize, low: bool) {
        let (o, st) = (self.id(), &k.styles[self.r.below(k.styles.len())]); let floors = if low { 2 + self.r.below(3) } else if self.r.f() < 0.15 { 9 + self.r.below(4) } else { 3 + self.r.below(5) }.min(most);
        let (door, ac, base) = (self.r.below(w), self.r.f() < 0.4, 0.12); let door = at.unwrap_or(door); let shop = self.r.f() < 0.55; let (gk, uk, sign, awn) = (self.r.below(st.g.len()), self.r.below(4), self.pick(&k.signs), self.pick(&k.awnings)); let aws = self.r.f() < 0.5;
        for c in 0..w { let a = margin + (from + c) as f64 * 3.0 + 3.0;
            for f in 0..floors { let z = base + f as f64 * 3.0; let mesh = if f == 0 { if c == door { st.door } else { st.g[gk] } } else if (c == 0 || c == w - 1) && w > 5 { st.wall } else { st.up[(uk + (c % 3 == 1) as usize) % st.up.len()] }; self.side(sd, a, WALK, z, 1.0, 0.0, mesh, o);
                if ac && f > 0 && mesh != st.wall && self.r.f() < 0.25 { let m = self.pick(&k.aircon); self.side(sd, a - 0.45, WALK - 0.22, z + 0.35, 1.0, 0.0, m, o) }
                if c == 0 { self.side(sd, a - 3.0 + 0.16, WALK, z, 1.0, 0.0, st.pier, o) } if c == w - 1 { self.side(sd, a - 0.16, WALK, z, 1.0, 0.0, st.pier, o) } }
            self.side(sd, a, WALK, base + floors as f64 * 3.0, 1.0, 0.0, st.crown, o);
            if shop && c != door { if aws { let o2 = self.id(); self.side(sd, a - 1.5, WALK - 0.03, 3.02, 0.98, 0.0, awn, o2) } if c == (door + 1) % w || w > 6 && c == (door + 4) % w { let o2 = self.id(); self.side(sd, a - 1.5, WALK - 0.3, 3.28, 1.0, 0.0, sign, o2) } }
            if !shop && self.r.f() < 0.12 && c != door { let (m, o2) = (self.pick(&k.posters), self.id()); self.side(sd, a - 0.55, WALK - 0.02, 0.9, 0.8, 0.0, m, o2) }
            if self.r.f() < 0.16 { let m = self.pick(&k.leaks); self.on_wall(sd, a - 1.5, WALK, base + floors as f64 * 3.0 - 1.4, 2.9, 2.9, m) }
        }
        if self.r.f() < 0.22 { let m = self.pick(&k.graffiti); let a = margin + from as f64 * 3.0 + self.r.range(1.5, w as f64 * 3.0 - 1.5); self.on_wall(sd, a, WALK, 1.15, 2.4, 1.3, m) }
        if self.r.f() < 0.5 { let (m, o2) = (self.pick(&k.mounted), self.id()); self.side(sd, margin + from as f64 * 3.0 + 0.2, WALK - 0.02, 2.4, 1.0, 0.0, m, o2) }
        // The body behind the facade: visible where a neighbour is lower.
        let (h, wide, deep) = (floors as f64 * 3.0 + if st.plaster { 0.6 } else { 0.25 }, w as f64 * 3.0, deep); let c = margin + from as f64 * 3.0 + wide / 2.0; let (cx, cy) = self.at(sd, c, WALK + 0.3 + deep / 2.0); let (sx, sy) = if sd % 2 == 0 { (wide - 0.04, deep) } else { (deep, wide - 0.04) };
        let (wm, rm) = (self.pick(&k.wall), self.pick(&k.roof)); let q = if sd == FREE { self.front[2] } else { 0.0 }; self.slab_at(cx, cy, base - 0.3, [sx, sy, h + 0.3], q, wm, o); self.slab_at(cx, cy, base + h, [sx - 0.5, sy - 0.5, 0.06], q, rm, o);
        if self.r.f() < 0.6 { let e = c + wide * self.r.range(-0.2, 0.2); let (cx, cy) = self.at(sd, e, WALK + 6.0); self.slab_at(cx, cy, base + h, [3.4, 3.0, 2.5], q, wm, o) }
        for _ in 0..self.r.below(4) { let (m, a, d, y) = (self.pick(&k.rooftop), c + wide * self.r.range(-0.36, 0.36), WALK + self.r.range(2.0, deep - 2.0), self.r.below(4) as f64 * Q); self.side(sd, a, d, base + h + 0.05, 1.3, y, m, o) }
    }
}

/// The meshes everything is made of, by use.
pub(crate) struct Kit { pub styles: Vec<Style>, pub wall: Vec<u32>, pub roof: Vec<u32>, pub aircon: Vec<u32>, pub signs: Vec<u32>, pub awnings: Vec<u32>, pub posters: Vec<u32>, pub leaks: Vec<u32>, pub graffiti: Vec<u32>, pub mounted: Vec<u32>, pub rooftop: Vec<u32>, pub towers: Vec<u32>, pub trees: Vec<u32>, pub lamp: u32, pub kerbside: Vec<u32>, pub by_wall: Vec<u32>, pub shrubs: Vec<u32>, pub garden: Vec<u32>, pub cone: Vec<u32>, pub bench: u32, pub parked: Vec<u32>, pub cracks: Vec<u32>, pub patches: Vec<u32>, pub oil: Vec<u32>, pub tyre: Vec<u32>, pub holes: Vec<u32>, pub fence: Vec<u32>, pub grass: Vec<u32>, pub gravel: Vec<u32>, pub lot: Vec<u32>, pub road: Vec<u32>, pub walk: Vec<u32>, pub kerb: u32, pub white: u32, pub yellow: u32, pub cafe: Vec<u32>, pub cart: Vec<u32>, pub barrier: Vec<u32>, pub picnic: Vec<u32>, pub shutters: Vec<u32>, pub plates: Vec<u32>, pub left: Vec<u32>, pub ahead: Vec<u32>, pub left_ahead: Vec<u32> }
impl Kit { pub fn new(p: &Pack) -> R<Kit> {
    let sets = Sets { all: p.meshes.iter().enumerate().map(|(i, m)| (String::from_utf8_lossy(m.name.split(|c| *c == 0).next().unwrap()).into_owned(), i as u32)).collect() };
    let s = |a: &[&str]| sets.any(a); let one = |n: &str| p.mesh(n);
    let (road, walk, grass, roof, wall) = (s(&["box_road_asphalt_02"])?, s(&["box_walk_"])?, s(&["box_grass_leafy", "box_grass_sparse", "box_grass_grass"])?, s(&["box_roof_"])?, s(&["box_wall_"])?);
    let (gravel, lot) = (s(&["box_grass_gravel", "box_grass_brown", "box_walk_concrete"])?, s(&["box_road_"])?); let (kerb, white, yellow) = (s(&["box_kerb_"])?[0], one("box_paint_white")?, one("box_paint_yellow")?);
    let towers = s(&["tower_"])?; let trees = s(&["tree_"])?; let lamp = s(&["lamp_"])?[0];
    let mut styles = vec![];
    for f in ["a", "f"] { for i in 0..12 { let n = |k: &str| one(&format!("{f}{i}_{k}")); if n("wall").is_err() { continue }
        let mut up = vec![n("large")?, n("double")?, n(if f == "a" { "small" } else { "medium" })?]; if f == "a" { up.push(n("plain")?) }
        styles.push(Style { g: vec![n("g_window")?, n("g_double")?], door: n("g_door")?, up, wall: n("wall")?, crown: n("crown")?, pier: n("pier")?, plaster: f == "a" }) } }
    if styles.is_empty() { return Err("the pack has no facade modules".into()) }
    let by_wall = s(&["w_"])?; let kerbside = s(&["k_fire", "k_planter", "k_standing", "k_adboard", "k_metal", "k_bench"])?; let bench = one("k_bench")?; let cone = s(&["k_wet"])?; let cafe = s(&["c_"])?; let cart = s(&["k_coffeecart"])?; let barrier = s(&["k_concrete_road_barrier"])?;
    let shrubs = s(&["p_shrub", "p_fern", "p_anth", "p_cala", "p_weed", "p_nettle", "p_peri", "p_pach"])?; let garden = s(&["p_horse", "p_gothic", "p_marble", "p_lion", "p_boulder", "p_rock", "p_stone", "p_tree_stump", "p_dead"])?; let picnic = s(&["p_wooden_picnic"])?;
    let (signs, awnings, posters) = (s(&["s_"])?, s(&["aw_"])?, s(&["m_poster"])?); let mounted = s(&["m_security", "m_power", "m_garden", "m_industrial", "m_fire"])?; let shutters = s(&["m_rollershutter"])?; let ext = |m: &u32| p.meshes[*m as usize].ext; let rooftop: Vec<u32> = s(&["r_"])?.into_iter().filter(|m| ext(m)[2] > 0.3).collect(); let aircon = s(&["r_exterior"])?; let fence: Vec<u32> = s(&["fence_"])?.into_iter().filter(|m| ext(m)[0] > 0.9 && ext(m)[1] < 0.3 && ext(m)[2] > 1.5).collect(); let plates = s(&["ts_limit", "ts_noparking", "ts_parking", "ts_oneway", "ts_crossing"])?;
    let parked = s(&["car_sedan", "car_coupe", "car_hatch", "car_wagon", "car_suv", "car_mini", "car_pickup", "car_van", "car_taxi", "parked_"])?;
    let (cracks, patches, oil, tyre, holes, leaks, graffiti) = (s(&["d_crack"])?, s(&["d_patch"])?, s(&["d_oil"])?, s(&["d_tyre"])?, s(&["d_manhole"])?, s(&["d_leak_leaking"])?, s(&["d_graffiti"])?);
    let arrow = |ids: &[&str]| -> Vec<u32> { ids.iter().flat_map(|n| sets.starting(&format!("d_mark_roadlines{n}"))).collect() }; let (left, ahead, left_ahead) = (arrow(ARROW_LEFT), arrow(ARROW_AHEAD), arrow(ARROW_LEFT_AHEAD));
    Ok(Kit { styles, wall, roof, aircon, signs, awnings, posters, leaks, graffiti, mounted, rooftop, towers, trees, lamp, kerbside, by_wall, shrubs, garden, cone, bench, parked, cracks, patches, oil, tyre, holes, fence, grass, gravel, lot, road, walk, kerb, white, yellow, cafe, cart, barrier, picnic, shutters, plates, left, ahead, left_ahead })
} }

pub fn build(p: &Pack, side: usize, seed: u64) -> R<Scene> {
    let kit = Kit::new(p)?; let Kit { roof, rooftop, towers, trees, lamp, kerbside, by_wall, shrubs, garden, cone, bench, parked, cracks, patches, oil, tyre, holes, fence, grass, gravel, lot, road, walk, kerb, white, yellow, cafe, cart, barrier, picnic, shutters, plates, left, ahead, left_ahead, .. } = &kit; let (lamp, bench, kerb, white, yellow) = (*lamp, *bench, *kerb, *white, *yellow);
    let mut out = Scene { side, wrap: true, objects: 1, ..Default::default() };
    for ty in 0..side { for tx in 0..side {
        let mut t = Tile { out: &mut out, r: Rng::new(seed ^ ((tx as u64) << 32 | ty as u64).wrapping_mul(0xD6E8FEB86659FD93)), o: [tx as f64 * TILE, ty as f64 * TILE], pack: p, front: [0.0; 3], up: 0.0 };
        // Ground, markings, kerbs. Tops: road 0, markings 0.005, pavement 0.15.
        let (b0, b1) = (ROAD, TILE); let mid = (b0 + b1) * 0.5; let kind = t.r.f(); let (park, lots) = (kind < 0.14, (0.14..0.24).contains(&kind));
        let (rd, wk, gr) = (road[0], t.pick(&walk), if lots { t.pick(&lot) } else { t.pick(&grass) });
        let o = t.id(); t.slab(TILE / 2.0, ROAD / 2.0, -0.5, [TILE, ROAD, 0.5], rd, o); let o = t.id(); t.slab(ROAD / 2.0, mid, -0.5, [ROAD, LEN, 0.5], rd, o);
        let o = t.id(); t.slab(mid, mid, -0.4, [LEN - 2.0 * WALK, LEN - 2.0 * WALK, 0.52], gr, o);
        for (x, y, s) in [(mid, b0 + 1.9, [LEN, 3.4, 0.55]), (mid, b1 - 1.9, [LEN, 3.4, 0.55]), (b0 + 1.9, mid, [3.4, LEN - 7.2, 0.55]), (b1 - 1.9, mid, [3.4, LEN - 7.2, 0.55])] { let o = t.id(); t.slab(x, y, -0.4, s, wk, o) }
        let k = t.id(); for (x, y, s) in [(mid, b0 + 0.1, [LEN, 0.2, 0.57]), (mid, b1 - 0.1, [LEN, 0.2, 0.57]), (b0 + 0.1, mid, [0.2, LEN - 0.4, 0.57]), (b1 - 0.1, mid, [0.2, LEN - 0.4, 0.57])] { t.slab(x, y, -0.4, s, kerb, k) }
        for k in 0..13 { let a = ROAD + 9.0 + k as f64 * 8.0; if a > TILE - 7.0 { break }
            for l in [2.0, 5.5, 8.9, 9.1, 12.5, 16.0] { let c = (l - 9.0f64).abs() < 0.2; let (n, m) = if c { (8.0, yellow) } else { (3.0, white) }; let o = t.id(); t.slab(a, l, -0.02, [n, 0.12, 0.025], m, o); t.slab(l, a, -0.02, [0.12, n, 0.025], m, o); } }
        for s in [ROAD + 2.4, TILE - 2.4] { let o = t.id(); for k in 0..14 { let a = 1.3 + k as f64 * 1.18; t.slab(s, a, -0.02, [3.0, 0.5, 0.025], white, o); t.slab(a, s, -0.02, [0.5, 3.0, 0.025], white, o); } }
        // Stop lines: before the crosswalk, on the lanes that run towards the junction.
        let o = t.id(); for (x, y, s) in [(TILE - 4.7, 5.5, [0.35, 7.0, 0.025]), (ROAD + 4.7, 12.5, [0.35, 7.0, 0.025]), (12.5, TILE - 4.7, [7.0, 0.35, 0.025]), (5.5, ROAD + 4.7, [7.0, 0.35, 0.025])] { t.slab(x, y, -0.02, s, white, o) }
        // Lane arrows, wear and covers on the road, as decals.
        for back in [11.0, 34.0] { for (inner, x, y, yaw) in [(true, TILE - back, 7.25, 0.0), (false, TILE - back, 3.75, 0.0), (true, ROAD + back, 10.75, PI), (false, ROAD + back, 14.25, PI), (true, 10.75, TILE - back, Q), (false, 14.25, TILE - back, Q), (true, 7.25, ROAD + back, -Q), (false, 3.75, ROAD + back, -Q)] {
            let set = if inner { if left_ahead.is_empty() { &left } else { &left_ahead } } else { &ahead }; if !set.is_empty() { let m = t.pick(set); t.ground(x, y, 0.0, 2.6, 4.6, yaw, m, true) } } }
        for (set, n, lo, hi) in [(&patches, 5, 1.6, 4.0), (&cracks, 9, 3.0, 7.0), (&tyre, 3, 5.0, 9.0), (&oil, 5, 0.8, 1.8), (&holes, 3, 0.75, 0.85)] { for _ in 0..n {
            let (a, l) = (t.r.range(0.0, TILE), t.r.range(2.2, 15.8)); let l = if std::ptr::eq(set, &oil) && t.r.f() < 0.7 { if t.r.f() < 0.5 { 1.0 } else { 17.0 } } else { l }; let (w, yaw, m) = (t.r.range(lo, hi), t.r.below(4) as f64 * Q, t.pick(set)); let (x, y) = if t.r.f() < 0.5 { (a, l) } else { (l, a) };
            let (w2, yaw) = if std::ptr::eq(set, &tyre) { (w * 0.5, if x == a { 0.0 } else { Q }) } else if std::ptr::eq(set, &patches) { (w * t.r.range(0.6, 1.8), yaw) } else { (w, yaw) }; t.ground(x, y, 0.0, w, w2, yaw, m, false) } }
        for _ in 0..8 { let (sd, a, d, w) = (t.r.below(4), t.r.range(4.0, 106.0), t.r.range(0.8, 2.8), t.r.range(1.5, 3.2)); let m = if t.r.f() < 0.6 { t.pick(&cracks) } else { t.pick(&oil) }; let (x, y) = t.at(sd, a, d); t.ground(x, y, 0.15, w, w, a, m, false) }

        if park {
            for (x, y, s) in [(mid, mid, [LEN - 7.2, 3.0, 0.06]), (mid, mid, [3.0, LEN - 7.2, 0.062]), (mid, mid, [16.0, 16.0, 0.064])] { let (o, m) = (t.id(), gravel[t.r.below(gravel.len())]); t.slab(x, y, 0.1, s, m, o) }
            let o = t.id(); let m = t.pick(&garden); t.put(mid, mid, 0.16, 1.4, 0.7, m, o);
            for (n, set, lo, hi, keep) in [(34, &trees, 0.7, 1.15, 5.0), (90, &shrubs, 0.7, 1.5, 3.0), (10, &garden, 0.7, 1.2, 5.0), (6, &picnic, 1.0, 1.0, 5.0)] { for _ in 0..n {
                let (x, y) = (t.r.range(b0 + 7.0, b1 - 7.0), t.r.range(b0 + 7.0, b1 - 7.0)); if (x - mid).abs() < keep || (y - mid).abs() < keep { continue } let (s, yaw, m, o) = (t.r.range(lo, hi), t.r.range(0.0, 6.2), t.pick(set), t.id()); t.put(x, y, 0.11, s, yaw, m, o) } }
            for k in 0..8 { let a = b0 + 12.0 + k as f64 * 12.0; let o = t.id(); t.put(a, mid + 2.3, 0.12, 1.0, 0.0, bench, o); let o = t.id(); t.put(mid - 2.3, a, 0.12, 1.0, Q, bench, o); let o = t.id(); t.put(a + 5.0, mid - 2.2, 0.12, 1.1, 0.0, lamp, o); t.lamp(a + 5.0, mid - 2.2, 3.9, 5.0, 14.0) }
        } else if lots {
            let o = t.id(); for row in 0..5 { let y = b0 + 16.0 + row as f64 * 17.0; for c in 0..29 { let x = b0 + 12.0 + c as f64 * 3.0; t.slab(x, y, 0.1, [0.1, 5.0, 0.03], white, o);
                if c < 28 && t.r.f() < 0.62 { let (m, o2, yaw) = (t.pick(&parked), t.id(), if t.r.f() < 0.5 { Q } else { -Q }); t.put(x + 1.5, y, 0.12, 1.0, yaw, m, o2) } }
                for x in [b0 + 30.0, b0 + 75.0] { let o2 = t.id(); t.put(x, y + 8.0, 0.12, 1.5, 0.0, lamp, o2); t.lamp(x, y + 8.0, 5.3, 9.0, 18.0) } }
            for _ in 0..14 { let (x, y, w, m) = (t.r.range(b0 + 10.0, b1 - 10.0), t.r.range(b0 + 10.0, b1 - 10.0), t.r.range(1.0, 5.0), if t.r.f() < 0.5 { t.pick(&oil) } else { t.pick(&cracks) }); t.ground(x, y, 0.12, w, w, x, m, false) }
            let m = t.pick(&fence); let w = p.meshes[m as usize].ext[0] as f64; let n = ((LEN - 9.0) / w) as usize; for sd in 0..4 { let o = t.id(); for k in 0..n { let a = 4.5 + (k as f64 + 0.5) * w; if sd % 2 == 0 && (a - 55.0).abs() < 6.0 { continue } t.side(sd, a, WALK + 0.3, 0.12, 1.0, 0.0, m, o) } }
        } else {
            // Four street walls of 3 m facade modules, split into buildings; towers may rise from the courtyard.
            let high = t.r.f() < 0.45; let n = 34usize; let margin = (LEN - 2.0 * WALK - n as f64 * 3.0) / 2.0 + WALK;
            for sd in 0..4 { let mut k = 0; while k < n {
                let mut w = 4 + t.r.below(6); if n - k < w + 4 { w = n - k }
                t.house(&kit, sd, margin, k, w, 12.0, None, usize::MAX, high);
                k += w;
            } }
            if high { let n = 1 + t.r.below(2); for i in 0..n {
                let (sx, sy) = (t.r.range(24.0, if n == 1 { 44.0 } else { 32.0 }), t.r.range(24.0, 50.0)); let h = t.r.range(38.0, 118.0); let x = if n == 1 { mid } else { mid + if i == 0 { -19.0 } else { 19.0 } }; let (o, m, rm) = (t.id(), t.pick(&towers), t.pick(&roof));
                t.slab(x, mid, 0.0, [sx, sy, h], m, o); t.slab(x, mid, h, [sx - 0.6, sy - 0.6, 0.08], rm, o); if t.r.f() < 0.6 { let (m2, top) = (t.pick(&towers), t.r.range(4.0, 14.0)); t.slab(x, mid, h, [sx * 0.6, sy * 0.6, top], m2, o) }
                for _ in 0..5 { let (m, a, d) = (t.pick(&rooftop), t.r.range(-0.4, 0.4), t.r.range(-0.4, 0.4)); t.put(x + a * sx, mid + d * sy, h + 0.08, 1.8, 0.0, m, o) }
            } } else { for _ in 0..14 { let (m, x, y, s, o) = (t.pick(&trees), t.r.range(b0 + 20.0, b1 - 20.0), t.r.range(b0 + 20.0, b1 - 20.0), t.r.range(0.7, 1.1), t.id()); t.put(x, y, 0.1, s, x, m, o) } }
        }
        // Pavement furniture, signs, trees and parked cars.
        for sd in 0..4 { let z = 0.15;
            let tree = t.pick(&trees); for k in 0..10 { let a = 8.0 + k as f64 * 10.4 + t.r.range(-0.6, 0.6); if t.r.f() < 0.12 { continue } let (o, s, y) = (t.id(), t.r.range(0.62, 0.95), t.r.range(0.0, 6.2)); t.side(sd, a, 0.95, z - 0.05, s, y, tree, o); if t.r.f() < 0.4 { let (m, o) = (t.pick(&shrubs), t.id()); t.side(sd, a + 0.3, 0.9, z, 0.45, y, m, o) } }
            for k in 0..7 { let a = 5.0 + k as f64 * 16.0; let o = t.id(); t.side(sd, a, 0.6, z, 1.35, 0.0, lamp, o); let (x, y) = t.at(sd, a, 0.6); t.lamp(x, y, 4.6, 11.0, 24.0) }
            for _ in 0..6 { let (m, a, o) = (t.pick(&kerbside), t.r.range(6.0, 103.0), t.id()); t.side(sd, a, 0.62, z, 1.0, 0.0, m, o) }
            if !park { for _ in 0..7 { let (m, a, y, o) = (t.pick(&by_wall), t.r.range(4.5, 105.0), t.r.range(-0.3, 0.3), t.id()); let e = p.meshes[m as usize].ext; if e[0].max(e[1]) < 2.2 { t.side(sd, a, WALK - 0.12 - e[1] as f64 * 0.5, z, 1.0, y, m, o) } }
                if t.r.f() < 0.35 { let a = t.r.range(12.0, 90.0); let m = t.pick(&cafe); for k in 0..4 { let o = t.id(); t.side(sd, a + k as f64 * 2.3, WALK - 0.95, z, 1.0, k as f64 * 0.4, m, o) } }
                if t.r.f() < 0.1 { let (m, a, o) = (t.pick(&cart), t.r.range(15.0, 90.0), t.id()); t.side(sd, a, 0.9, z, 1.0, 0.0, m, o) }
                if t.r.f() < 0.12 && !lots { let (m, a, o) = (t.pick(&shutters), t.r.range(8.0, 100.0), t.id()); t.side(sd, a, WALK - 0.05, z, 1.0, 0.0, m, o) } }
            for a in [16.0, 58.0] { let (m, o, a) = (t.pick(&plates), t.id(), a + t.r.range(-3.0, 3.0)); t.side(sd, a, 0.4, z, 1.0, Q, m, o) }
            if t.r.f() < 0.2 { let (m, o) = (t.pick(&cone), t.id()); t.side(sd, 40.0, 2.4, z, 1.0, 0.3, m, o) }
            for k in 0..14 { let a = 9.5 + k as f64 * 6.6; if t.r.f() > 0.62 || a > 102.0 { continue } let (o, m, flip) = (t.id(), t.pick(&parked), if t.r.f() < 0.12 { PI } else { 0.0 }); t.block(sd, a, -1.06, 0.0, 1.0, PI + flip, m, o) }
            if t.r.f() < 0.1 { let (m, a) = (t.pick(&barrier), t.r.range(20.0, 80.0)); for k in 0..3 { let o = t.id(); t.side(sd, a + k as f64 * 2.4, 0.35, z, 0.8, 0.0, m, o) } }
        }
    } }
    Ok(out)
}
const ARROW_LEFT: &[&str] = &["012"]; const ARROW_AHEAD: &[&str] = &["013"]; const ARROW_LEFT_AHEAD: &[&str] = &["014"];

#[cfg(test)] mod tests {
    use super::*;
    /// The repeating city must stay what earlier measurements used. Needs the asset pack; without it there is nothing to check.
    #[test] fn grid_city_stays_the_same() {
        let Ok(p) = Pack::open(std::path::Path::new("assets/city.lsp")) else { return }; let s = build(&p, 5, 3).unwrap(); let mut h = 0u64;
        let o: Vec<[f64; 5]> = s.obstacles.iter().map(|o| [o.x, o.y, o.yaw, o.hx, o.hy]).collect(); for b in [bytemuck::cast_slice::<_, u8>(&s.instances), bytemuck::cast_slice(&s.decals), bytemuck::cast_slice(&s.lights), bytemuck::cast_slice(&o)] { for c in b.chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) } }
        println!("{} instances, {} decals, {} lights, {} obstacles", s.instances.len(), s.decals.len(), s.lights.len(), o.len()); assert_eq!(h, 12526457418570910346);
    }
}
