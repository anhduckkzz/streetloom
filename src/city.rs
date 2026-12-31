//! The city scene: a repeating (toroidal) grid of 128 m tiles with several block types, street furniture, decals and lamps.
use crate::{chart::{Mark, MarkKind}, gpu::R, pack::Pack, scene::{self, Instance, Rng, ROAD, TILE}, net::Obb};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2 as Q, PI};

/// A texture projected onto static surfaces. Rows map tile-relative metres to (u, v, depth), each in [-0.5, 0.5] inside.
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Decal { pub rows: [[f32; 4]; 3], pub tile: u32, pub material: u32, pub marking: u32, pub pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Light { pub pos: [f32; 3], pub radius: f32, pub dir: [f32; 3], pub cone: f32, pub color: [f32; 3], pub tile: u32 }
/// Everything that does not move. `wrap`: the city repeats, so there is no edge to drive off.
#[derive(Default)] pub struct Scene { pub instances: Vec<Instance>, pub side: usize, pub wrap: bool, pub objects: u32, pub decals: Vec<Decal>, pub lights: Vec<Light>, /** What is painted on the road. */ pub marks: Vec<crate::chart::Mark>, pub obstacles: Vec<Obb>, /** Walls of buildings that are no boxes. */ pub walls: Vec<Obb>, /** Courses of ferries. */ pub ferries: Vec<Vec<[f64; 3]>>, /** Of a map: the land between the roads. */ pub land: Option<std::sync::Arc<crate::ground::Land>> }

const WALK: f64 = 3.6;
const LEN: f64 = TILE - ROAD;

struct Sets { all: Vec<(String, u32)> }
impl Sets {
    fn starting(&self, p: &str) -> Vec<u32> { self.all.iter().filter(|(n, _)| n.starts_with(p)).map(|x| x.1).collect() }
    fn any(&self, ps: &[&str]) -> R<Vec<u32>> { let v: Vec<u32> = ps.iter().flat_map(|p| self.starting(p)).collect(); if v.is_empty() { Err(format!("the pack has no mesh named {ps:?}").into()) } else { Ok(v) } }
}
pub(crate) struct Style { g: Vec<u32>, door: u32, up: Vec<u32>, wall: u32, crown: u32, pier: u32, plaster: bool, /** It has its own balconies and cornice. */ own: bool }

/// Side number of a front that stands anywhere, at any angle (see `Tile::front`).
pub(crate) const FREE: usize = 4;
/// `front`: where side `FREE` begins (its first corner, on the wall) and its angle; `up`: height of the ground everything stands on.
pub(crate) struct Tile<'a> { pub out: &'a mut Scene, pub r: Rng, pub o: [f64; 2], pub pack: &'a Pack, pub front: [f64; 3], pub up: f64 }
impl Tile<'_> {
    pub fn id(&mut self) -> u32 { self.out.objects += 1; self.out.objects - 1 }
    pub fn pick(&mut self, v: &[u32]) -> u32 { v[self.r.below(v.len())] }
    /// Box from its centre in the tile, bottom and size.
    fn slab(&mut self, x: f64, y: f64, z0: f64, s: [f64; 3], mesh: u32, id: u32) { self.slab_at(x, y, z0, s, 0.0, mesh, id) }
    pub fn slab_at(&mut self, x: f64, y: f64, z0: f64, s: [f64; 3], turn: f64, mesh: u32, id: u32) { let mut i = scene::make_box([self.o[0] + x, self.o[1] + y, self.up + z0 + s[2] * 0.5], s, turn, id); (i.mesh, i.material) = (mesh, id); self.out.instances.push(i) }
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
        if let Some(style) = self.pack.meshes[mesh as usize].name.strip_prefix(b"d_mark_roadlines").and_then(|n| [("012", "left"), ("013", "straight"), ("014", "straight_left")].iter().find(|a| n.starts_with(a.0.as_bytes()))).filter(|_| marking) {
            let at = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|[a, b]| std::array::from_fn(|k| c[k] + a * u[k] + b * v[k] + if k < 2 { self.o[k] } else { 0.0 })); self.out.marks.push(Mark { kind: MarkKind::Arrow, style: style.1, yellow: false, width: 2.0 * dot(u, u).sqrt(), dash: [0.0; 2], at: at.to_vec(), s: vec![] }) }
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
    pub fn house(&mut self, k: &Kit, sd: usize, margin: f64, from: usize, w: usize, deep: f64, at: Option<usize>, most: usize, low: bool) -> (usize, usize, u32) {
        let (o, which) = (self.id(), self.r.below(k.styles.len())); let st = &k.styles[which]; let floors = if low { 2 + self.r.below(3) } else if self.r.f() < 0.15 { 9 + self.r.below(4) } else { 3 + self.r.below(5) }.min(most);
        let (door, ac, base) = (self.r.below(w), self.r.f() < 0.4, 0.12); let door = at.unwrap_or(door); let shop = self.r.f() < 0.55; let (gk, uk, sign, awn) = (self.r.below(st.g.len()), self.r.below(4), self.pick(&k.signs), self.pick(&k.awnings)); let aws = self.r.f() < 0.5;
        // Colours and added details come from the building's number, so the layout's random stream stays as it is.
        let dice = (o.wrapping_mul(0x9E37_79B1) >> 8) as usize; let new = !k.shops.is_empty(); let look = |m: u32| if new && dice % 3 > 0 { k.looks.get(&m).map_or(m, |v| v[dice % 3 - 1]) } else { m };
        for c in 0..w { let a = margin + (from + c) as f64 * 3.0 + 3.0;
            for f in 0..floors { let z = base + f as f64 * 3.0; let mesh = if f == 0 { if c == door { st.door } else { st.g[gk] } } else if (c == 0 || c == w - 1) && w > 5 { st.wall } else { st.up[(uk + (c % 3 == 1) as usize) % st.up.len()] }; let front = shop && new && f == 0 && c != door; self.side(sd, a, WALK, z, 1.0, 0.0, look(if front { st.wall } else { mesh }), o);
                if front { self.side(sd, a, WALK, z, 1.0, 0.0, k.shops[dice / 3 % k.shops.len()], o) }
                if new && !st.own && f == 1 && dice / 7 % 3 > 0 { self.side(sd, a, WALK, z, 1.0, 0.0, k.belt[dice / 11 % k.belt.len()], o) }
                if new && c == w - 1 && dice / 13 % 2 == 0 && (f > 0 || !shop) { self.side(sd, a - 0.42, WALK, z, 1.0, 0.0, k.pipe[0], o) }
                // Select vertical stacks without consuming the traffic or layout random streams.
                let stack = !ac && !st.own && w >= 3 && c > 0 && c+1 < w && (c+o as usize)%2 == 0;
                if stack && f >= 1 + shop as usize && f <= 5 && mesh != st.wall {
                    for &part in &k.balcony {
                        self.side(sd, a-3., WALK-1.08, z+0.02, 1., 0., part, o);
                    }
                }
                if f == 0 && !aws && shop && c == door {
                    for &part in &k.canopy {
                        self.side(sd, a-3., WALK-1.18, z+2.52, 1., 0., part, o);
                    }
                }
                if ac && f > 0 && mesh != st.wall && self.r.f() < 0.25 { let m = self.pick(&k.aircon); if !st.own || mesh == st.up[1] { self.side(sd, a - 0.45, WALK - 0.22, z + 0.35, 1.0, 0.0, m, o) } }
                if c == 0 { self.side(sd, a - 3.0 + 0.16, WALK, z, 1.0, 0.0, look(st.pier), o) } if c == w - 1 { self.side(sd, a - 0.16, WALK, z, 1.0, 0.0, look(st.pier), o) } }
            self.side(sd, a, WALK, base + floors as f64 * 3.0, 1.0, 0.0, look(st.crown), o);
            if new && !st.own && (!st.plaster || dice / 17 % 2 == 0) { self.side(sd, a, WALK, base + floors as f64 * 3.0, 1.0, 0.0, k.cornice[dice / 19 % k.cornice.len()], o) }
            if shop && c != door { if aws { let o2 = self.id(); self.side(sd, a - 1.5, WALK - 0.03, 3.02, 0.98, 0.0, awn, o2) } if c == (door + 1) % w || w > 6 && c == (door + 4) % w { let o2 = self.id(); self.side(sd, a - 1.5, WALK - 0.3, 3.28, 1.0, 0.0, sign, o2) } }
            if !shop && self.r.f() < 0.12 && c != door { let (m, o2) = (self.pick(&k.posters), self.id()); self.side(sd, a - 0.55, WALK - 0.02, 0.9, 0.8, 0.0, m, o2) }
            if self.r.f() < 0.16 { let m = self.pick(&k.leaks); self.on_wall(sd, a - 1.5, WALK, base + floors as f64 * 3.0 - 1.4, 2.9, 2.9, m) }
        }
        if self.r.f() < 0.22 { let m = self.pick(&k.graffiti); let a = margin + from as f64 * 3.0 + self.r.range(1.5, w as f64 * 3.0 - 1.5); self.on_wall(sd, a, WALK, 1.15, 2.4, 1.3, m) }
        if self.r.f() < 0.5 { let (m, o2) = (self.pick(&k.mounted), self.id()); self.side(sd, margin + from as f64 * 3.0 + 0.2, WALK - 0.02, 2.4, 1.0, 0.0, m, o2) }
        // The body behind the facade: visible where a neighbour is lower.
        let (h, wide, deep) = (floors as f64 * 3.0 + if st.plaster { 0.6 } else { 0.25 }, w as f64 * 3.0, deep); let c = margin + from as f64 * 3.0 + wide / 2.0; let (cx, cy) = self.at(sd, c, WALK + 0.3 + deep / 2.0); let (sx, sy) = if sd % 2 == 0 { (wide - 0.04, deep) } else { (deep, wide - 0.04) };
        let (wm, rm) = (self.pick(&k.wall), self.pick(&k.roof)); let wm = if new { k.plain[dice / 23 % k.plain.len()] } else { wm }; let q = if sd == FREE { self.front[2] } else { 0.0 }; self.slab_at(cx, cy, base - 0.3, [sx, sy, h + 0.3], q, wm, o); self.slab_at(cx, cy, base + h, [sx - 0.5, sy - 0.5, 0.06], q, rm, o);
        if self.r.f() < 0.6 { let e = c + wide * self.r.range(-0.2, 0.2); let (cx, cy) = self.at(sd, e, WALK + 6.0); self.slab_at(cx, cy, base + h, [3.4, 3.0, 2.5], q, wm, o) }
        for _ in 0..self.r.below(4) { let (m, a, d, y) = (self.pick(&k.rooftop), c + wide * self.r.range(-0.36, 0.36), WALK + self.r.range(2.0, deep - 2.0), self.r.below(4) as f64 * Q); self.side(sd, a, d, base + h + 0.05, 1.3, y, m, o) }
        (which, floors, o)
    }
    /// A small house that stands alone: `w` by `d` modules of 3 m, with its front along `front`. Roof and walls behind the windows are the caller's.
    pub fn cottage(&mut self, k: &Kit, w: usize, d: usize, floors: usize, door: Option<usize>) -> u32 {
        let o = self.id(); let dice = (o.wrapping_mul(0x9E37_79B1) >> 8) as usize; let st = &k.styles[dice / 5 % k.styles.len()]; let look = |m: u32| if dice % 3 > 0 { k.looks.get(&m).map_or(m, |v| v[dice % 3 - 1]) } else { m }; let [x, y, yaw] = self.front; let (s, c) = yaw.sin_cos(); let (l, b) = (w as f64 * 3.0, d as f64 * 3.0); let at = |a: f64, d: f64| [x + c * a - s * d, y + s * a + c * d];
        for (i, (p, n)) in [(at(0.0, 0.0), w), (at(l, 0.0), d), (at(l, b), w), (at(0.0, b), d)].into_iter().enumerate() { self.front = [p[0], p[1], yaw + i as f64 * Q];
            for c in 0..n { for f in 0..floors { let open = i % 2 == 0 && (c + dice / 29 + i) % 4 > 0 || i % 2 == 1 && (c + dice / 37) % 3 == 1; let m = if i == 0 && f == 0 && Some(c) == door { st.door } else if open { st.up[(dice / 31 + f) % st.up.len()] } else { st.wall }; self.side(FREE, c as f64 * 3.0 + 3.0, WALK, 0.12 + f as f64 * 3.0, 1.0, 0.0, look(m), o) } } }
        self.front = [x, y, yaw]; o
    }
    /// A plain side or back of a building, `w` modules wide, along `front`: some columns of windows, no doors or shops.
    pub fn flank(&mut self, k: &Kit, (which, floors, o): (usize, usize, u32), w: usize) {
        let st = &k.styles[which]; let dice = (o.wrapping_mul(0x9E37_79B1) >> 8) as usize; let new = !k.shops.is_empty(); let look = |m: u32| if new && dice % 3 > 0 { k.looks.get(&m).map_or(m, |v| v[dice % 3 - 1]) } else { m };
        for c in 0..w { let a = c as f64 * 3.0 + 3.0; let open = w < 3 || (c + dice / 29) % 3 > 0;
            for f in 0..floors { self.side(FREE, a, WALK, 0.12 + f as f64 * 3.0, 1.0, 0.0, look(if f > 0 && open { st.up[dice / 31 % st.up.len()] } else { st.wall }), o) }
            self.side(FREE, a, WALK, 0.12 + floors as f64 * 3.0, 1.0, 0.0, look(st.crown), o) }
    }
}

/// The meshes everything is made of, by use.
pub(crate) struct Kit { lawn: Vec<u32>, turf: Vec<u32>, looks: HashMap<u32, [u32; 2]>, shops: Vec<u32>, belt: Vec<u32>, cornice: Vec<u32>, pipe: Vec<u32>, plain: Vec<u32>, balcony: Vec<u32>, canopy: Vec<u32>, pub styles: Vec<Style>, pub wall: Vec<u32>, pub roof: Vec<u32>, pub aircon: Vec<u32>, pub signs: Vec<u32>, pub awnings: Vec<u32>, pub posters: Vec<u32>, pub leaks: Vec<u32>, pub graffiti: Vec<u32>, pub mounted: Vec<u32>, pub rooftop: Vec<u32>, pub towers: Vec<u32>, pub trees: Vec<u32>, /** Those one can drive under. */ pub tall: Vec<u32>, pub lamp: u32, pub kerbside: Vec<u32>, pub by_wall: Vec<u32>, pub shrubs: Vec<u32>, pub garden: Vec<u32>, pub cone: Vec<u32>, pub bench: u32, pub parked: Vec<u32>, pub cracks: Vec<u32>, pub patches: Vec<u32>, pub oil: Vec<u32>, pub holes: Vec<u32>, pub fence: Vec<u32>, pub grass: Vec<u32>, pub gravel: Vec<u32>, pub lot: Vec<u32>, pub road: Vec<u32>, pub walk: Vec<u32>, pub kerb: u32, pub white: u32, pub yellow: u32, pub cafe: Vec<u32>, pub cart: Vec<u32>, pub barrier: Vec<u32>, pub picnic: Vec<u32>, pub shutters: Vec<u32>, pub plates: Vec<u32>, pub left: Vec<u32>, pub ahead: Vec<u32>, pub left_ahead: Vec<u32> }
impl Kit { pub fn plain(&self) -> &[u32] { &self.plain }
    pub fn new(p: &Pack) -> R<Kit> {
    let sets = Sets { all: p.meshes.iter().enumerate().map(|(i, m)| (String::from_utf8_lossy(m.name.split(|c| *c == 0).next().unwrap()).into_owned(), i as u32)).collect() };
    let s = |a: &[&str]| sets.any(a); let one = |n: &str| p.mesh(n);
    let (road, walk, grass, roof, wall) = (s(&["box_road_asphalt_02"])?, s(&["box_walk_"])?, s(&["box_grass_leafy", "box_grass_sparse", "box_grass_grass"])?, s(&["box_roof_"])?, s(&["box_wall_"])?);
    let (gravel, lot) = (s(&["box_grass_gravel", "box_grass_brown", "box_walk_concrete"])?, s(&["box_road_"])?); let (kerb, white, yellow) = (s(&["box_kerb_"])?[0], one("box_paint_white")?, one("box_paint_yellow")?);
    let towers = s(&["tower_"])?; let trees = s(&["tree_"])?; let tall: Vec<u32> = trees.iter().copied().filter(|m| p.meshes[*m as usize].ext[2] > 6.0).collect(); let tall = if tall.is_empty() { trees.clone() } else { tall }; let lamp = s(&["lamp_"])?[0];
    let mut styles = vec![];
    for f in ["a", "f"] { for i in 0..12 { let n = |k: &str| one(&format!("{f}{i}_{k}")); if n("wall").is_err() { continue }
        let mut up = vec![n("large")?, n("double")?, n(if f == "a" { "small" } else { "medium" })?]; if f == "a" { up.push(n("plain")?) }
        styles.push(Style { g: vec![n("g_window")?, n("g_double")?], door: n("g_door")?, up, wall: n("wall")?, crown: n("crown")?, pier: n("pier")?, plaster: f == "a", own: false }) } }
    for i in 0..12 { let n = |k: &str| one(&format!("n{i}_{k}")); if n("wall").is_err() { break } styles.push(Style { g: vec![n("g_window")?, n("g_double")?], door: n("g_door")?, up: vec![n("large")?, n("double")?, n("small")?], wall: n("wall")?, crown: n("crown")?, pier: n("pier")?, plaster: true, own: true }) }
    if styles.is_empty() { return Err("the pack has no facade modules".into()) }
    let by_wall = s(&["w_"])?; let kerbside = s(&["k_fire", "k_planter", "k_standing", "k_adboard", "k_metal", "k_bench"])?; let bench = one("k_bench")?; let cone = s(&["k_wet"])?; let cafe = s(&["c_"])?; let cart = s(&["k_coffeecart"])?; let barrier = s(&["k_concrete_road_barrier"])?;
    let shrubs = s(&["p_shrub", "p_fern", "p_anth", "p_cala", "p_weed", "p_nettle", "p_peri", "p_pach"])?; let garden = s(&["p_horse", "p_gothic", "p_marble", "p_lion", "p_boulder", "p_rock", "p_stone", "p_tree_stump", "p_dead"])?; let picnic = s(&["p_wooden_picnic"])?;
    let (signs, awnings, posters) = (s(&["s_"])?, s(&["aw_"])?, s(&["m_poster"])?); let mounted = s(&["m_security", "m_power", "m_garden", "m_industrial", "m_fire"])?; let shutters = s(&["m_rollershutter"])?; let ext = |m: &u32| p.meshes[*m as usize].ext; let rooftop: Vec<u32> = s(&["r_"])?.into_iter().filter(|m| ext(m)[2] > 0.3).collect(); let aircon = s(&["r_exterior"])?; let fence: Vec<u32> = s(&["fence_"])?.into_iter().filter(|m| ext(m)[0] > 0.9 && ext(m)[1] < 0.3 && ext(m)[2] > 1.5).collect(); let plates = s(&["ts_limit", "ts_noparking", "ts_parking", "ts_oneway", "ts_crossing"])?;
    let parked = s(&["car_sedan", "car_coupe", "car_hatch", "car_wagon", "car_suv", "car_mini", "car_pickup", "car_van", "car_taxi", "car_crossover", "car_esuv", "car_bigsuv", "car_offroad", "car_compact", "car_hothatch", "car_fastback", "car_saloon", "car_classic", "car_boxy", "car_mpv", "car_panel", "car_kei", "car_minitruck", "car_commuter", "car_supermini", "car_softroader", "car_executive", "car_notchback", "car_esedan", "car_liftback", "car_micro", "car_cityev", "car_retro", "car_tallwagon", "car_estate", "car_allroad", "car_smallsuv", "car_coupesuv", "car_longsuv", "car_trail", "car_familyvan", "car_singlecab", "car_longbed", "parked_"])?;
    let (cracks, patches, oil, holes, leaks, graffiti) = (s(&["d_crack"])?, s(&["d_patch"])?, s(&["d_oil"])?, s(&["d_manhole"])?, s(&["d_leak_leaking"])?, s(&["d_graffiti"])?);
    let arrow = |ids: &[&str]| -> Vec<u32> { ids.iter().flat_map(|n| sets.starting(&format!("d_mark_roadlines{n}"))).collect() }; let (left, ahead, left_ahead) = (arrow(ARROW_LEFT), arrow(ARROW_AHEAD), arrow(ARROW_LEFT_AHEAD));
    let mut looks = HashMap::new(); for (n, i) in &sets.all { if let Some((style, part)) = n.split_once('_') { if let (Ok(a), Ok(b)) = (p.mesh(&format!("{style}v1_{part}")), p.mesh(&format!("{style}v2_{part}"))) { looks.insert(*i, [a, b]); } } }
    // Blind walls beside and behind a building: plain brick, plaster and concrete only.
    let plain: Vec<u32> = PLAIN.iter().filter_map(|n| p.mesh(&format!("box_wall_{n}")).ok()).collect();
    Ok(Kit { lawn: sets.starting("lawn_"), turf: sets.starting("turf_"), looks, shops: sets.starting("shop_"), belt: sets.starting("belt_"), cornice: sets.starting("cornice_"), pipe: sets.starting("pipe_"), plain, balcony: sets.starting("balcony_"), canopy: sets.starting("canopy_"), styles, wall, roof, aircon, signs, awnings, posters, leaks, graffiti, mounted, rooftop, towers, trees, tall, lamp, kerbside, by_wall, shrubs, garden, cone, bench, parked, cracks, patches, oil, holes, fence, grass, gravel, lot, road, walk, kerb, white, yellow, cafe, cart, barrier, picnic, shutters, plates, left, ahead, left_ahead })
} }

const PLAIN: &[&str] = &["brick_4", "brick_wall_001", "brick_wall_003", "brown_brick_02", "red_brick", "red_brick_03", "mixed_brick_wall", "grey_plaster", "grey_plaster_02", "plastered_wall", "plastered_wall_02", "worn_plaster_wall", "concrete_wall_003", "concrete_wall_006"];
/// Colours of painted wood and metal, and factors on the colour of walls.
const PAINTS: [[f32; 3]; 8] = [[0.60, 0.56, 0.47], [0.045, 0.085, 0.065], [0.66, 0.66, 0.63], [0.035, 0.05, 0.085], [0.13, 0.075, 0.045], [0.33, 0.35, 0.35], [0.16, 0.03, 0.028], [0.035, 0.036, 0.038]];
const WALLS: [[f32; 3]; 5] = [[1.0, 0.90, 0.78], [0.80, 0.80, 0.80], [1.12, 1.08, 1.02], [0.86, 0.72, 0.62], [0.92, 0.98, 0.90]];

/// A box from its centre and size.
pub(crate) fn beam(b: &mut crate::ground::Builder, mat: u32, center: [f64;3], size: [f64;3]) {
    for axis in 0..3 {
        for side in [-1., 1.] {
            let mut normal = [0.;3];
            normal[axis] = side;
            let corners = [[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]].map(|[u,v]| {
                let mut offset = normal;
                offset[(axis+1)%3] = u;
                offset[(axis+2)%3] = v;
                std::array::from_fn(|k| center[k]+size[k]*offset[k]*0.5)
            });
            b.poly(mat, 0, &corners, normal);
        }
    }
}

/// Every facade style in two more colour schemes, then shop fronts, string courses, cornices and downpipes. They span x -3..0 like the facade modules, y points into the wall.
fn facade_variety(pack: &mut Pack) -> R<()> {
    use crate::ground::Builder; const NONE: u32 = u32::MAX;
    let base = pack.materials().to_vec(); let glass = base.iter().position(|m| m.class == 3 && m.flags & 8 != 0).ok_or("the pack has no window glass")? as u32;
    let paint = |like: u32, c: [f32; 3], rough: f32| { let mut m = base[like as usize]; m.tex[0] = NONE; m.flags &= !(4 | 16); (m.tint[0], m.tint[1], m.tint[2]) = (c[0], c[1], c[2]); if m.tex.iter().all(|t| *t == NONE) { m.rmnu[0] = rough } m };
    let mut list = vec![];
    for (fi, f) in ["a", "f"].iter().enumerate() { for i in 0..12usize { let Ok(wall) = pack.mesh(&format!("{f}{i}_wall")) else { continue }; let wm = pack.material(wall);
        let parts: Vec<(u32, String)> = pack.meshes.iter().enumerate().filter_map(|(k, m)| { let n = String::from_utf8_lossy(m.name.split(|c| *c == 0).next().unwrap()).into_owned(); n.strip_prefix(&format!("{f}{i}_")).map(|p| (k as u32, p.to_string())) }).collect();
        let frame: Vec<u32> = pack.materials_of(pack.mesh(&format!("{f}{i}_large"))?);
        for v in 0..2usize { let c = PAINTS[(i * 2 + v + fi * 3) % 6]; let t = WALLS[(i * 3 + v * 2 + fi) % 5]; let mut to: Vec<(u32, u32)> = vec![];
            for (mesh, name) in &parts { for m in pack.materials_of(*mesh) { if m == glass || base[m as usize].flags & 8 != 0 || to.iter().any(|x| x.0 == m) { continue }
                    if m == wm { let mut q = base[m as usize]; for k in 0..3 { q.tint[k] *= t[k] } to.push((m, pack.add_materials(&[q]))) } else if fi == 0 || frame.contains(&m) { let q = paint(m, c, 0.5); to.push((m, pack.add_materials(&[q]))) } }
                list.push((*mesh, format!("{f}{i}v{}_{name}", v + 1), vec![])) }
            let n = list.len(); for l in &mut list[n - parts.len()..] { l.2 = to.clone() } } } }
    pack.repaint(&list);
    let stone = pack.material(pack.mesh("box_wall_beige_wall_001")?); let coats: Vec<u32> = PAINTS.iter().map(|c| { let mut m = paint(stone, *c, 0.5); m.tex = [NONE; 4]; m.rmnu[0] = 0.42; m.rmnu[1] = 0.0; m }).collect::<Vec<_>>().into_iter().map(|m| pack.add_materials(&[m])).collect();
    let part = |b: &mut Builder, m: u32, x: [f64; 2], y: [f64; 2], z: [f64; 2]| beam(b, m, [(x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0, (z[0] + z[1]) / 2.0], [x[1] - x[0], y[1] - y[0], z[1] - z[0]]);
    // Two layouts of shop front, each in three colours. The glow of the glass (`emit`) tells the shader to show a shop behind it instead of a flat.
    let mut m = base[glass as usize]; m.pad[0] = 1f32.to_bits(); let window = pack.add_materials(&[m]);
    for (n, c) in [1usize, 3, 6, 7, 0, 4].into_iter().enumerate() { let (m, wide) = (coats[c], n % 2 == 1); let mut b = Builder::default(); let riser = if wide { 0.30 } else { 0.55 };
        for x in [[-3.0, -2.84], [-0.16, 0.0]] { part(&mut b, m, x, [-0.20, 0.0], [0.0, 2.46]); part(&mut b, m, [x[0] + 0.035, x[1] - 0.035], [-0.225, -0.2], [0.42, 2.30]); part(&mut b, m, x, [-0.24, 0.0], [0.0, 0.28]) }
        part(&mut b, m, [-2.84, -0.16], [-0.14, 0.0], [0.0, riser]); part(&mut b, m, [-2.84, -0.16], [-0.19, 0.0], [riser, riser + 0.05]);
        if !wide { for k in 0..3 { let x = -2.76 + k as f64 * 0.88; for (x, z) in [([x, x + 0.76], [0.10, 0.13]), ([x, x + 0.76], [0.45, 0.48]), ([x, x + 0.03], [0.13, 0.45]), ([x + 0.73, x + 0.76], [0.13, 0.45])] { part(&mut b, m, x, [-0.16, -0.14], z) } } }
        for x in if wide { vec![-2.81, -1.5, -0.19] } else { vec![-2.81, -1.93, -1.07, -0.19] } { part(&mut b, m, [x - 0.03, x + 0.03], [-0.15, 0.0], [riser + 0.05, 2.30]) }
        if !wide { part(&mut b, m, [-2.84, -0.16], [-0.14, 0.0], [1.88, 1.93]) }
        part(&mut b, m, [-2.84, -0.16], [-0.17, 0.0], [2.26, 2.46]);
        part(&mut b, m, [-3.0, 0.0], [-0.22, 0.0], [2.46, 2.86]); for z in [[2.46, 2.50], [2.82, 2.86]] { part(&mut b, m, [-3.0, 0.0], [-0.25, -0.22], z) }
        part(&mut b, m, [-3.0, 0.0], [-0.30, 0.0], [2.86, 2.91]); part(&mut b, m, [-3.0, 0.0], [-0.36, 0.0], [2.91, 2.97]);
        b.poly(window, 0, &[[-2.84, -0.10, riser + 0.05], [-0.16, -0.10, riser + 0.05], [-0.16, -0.10, 2.26], [-2.84, -0.10, 2.26]], [0.0, -1.0, 0.0]);
        b.finish_whole(pack, "shop")? }
    // String courses and cornices in stone and in dark brick red; downpipes in painted metal.
    let mut dull = |c: [f32; 3]| { let mut q = base[stone as usize]; for k in 0..3 { q.tint[k] *= c[k] } pack.add_materials(&[q]) }; let stones = [stone, dull([0.72, 0.70, 0.68]), dull([0.62, 0.42, 0.34])];
    for m in stones { let mut b = Builder::default(); part(&mut b, m, [-3.0, 0.0], [-0.07, 0.0], [-0.10, 0.06]); part(&mut b, m, [-3.0, 0.0], [-0.11, 0.0], [0.06, 0.11]); part(&mut b, m, [-3.0, 0.0], [-0.04, 0.0], [-0.17, -0.10]); b.finish_whole(pack, "belt")? }
    for (n, m) in stones.into_iter().chain([coats[0], coats[7]]).enumerate() { let mut b = Builder::default(); let big = n % 2 == 0;
        part(&mut b, m, [-3.0, 0.0], [-0.08, 0.0], [-0.62, -0.50]); part(&mut b, m, [-3.0, 0.0], [-0.13, 0.0], [-0.50, -0.46]);
        let (count, wide, deep) = if big { (4, 0.17, 0.34) } else { (12, 0.11, 0.16) };
        for k in 0..count { let x = -3.0 + (k as f64 + 0.5) * 3.0 / count as f64; part(&mut b, m, [x - wide / 2.0, x + wide / 2.0], [-deep, 0.0], [-0.17, -0.04]); if big { part(&mut b, m, [x - wide / 2.0, x + wide / 2.0], [-deep * 0.55, 0.0], [-0.42, -0.17]) } }
        part(&mut b, m, [-3.0, 0.0], [-deep - 0.07, 0.0], [-0.04, 0.05]); part(&mut b, m, [-3.0, 0.0], [-deep - 0.13, 0.0], [0.05, 0.12]);
        b.finish_whole(pack, "cornice")? }
    let mut b = Builder::default(); let r = 0.05; let ring: Vec<[f64; 2]> = (0..8).map(|k| { let a = (k as f64 + 0.5) * PI / 4.0; [a.cos() * r, a.sin() * r - 0.09] }).collect();
    for k in 0..8 { let (p, q) = (ring[k], ring[(k + 1) % 8]); b.poly(coats[7], 0, &[[p[0], p[1], 0.0], [q[0], q[1], 0.0], [q[0], q[1], 3.0], [p[0], p[1], 3.0]], [p[0] + q[0], p[1] + q[1] + 0.18, 0.0]) }
    for z in [0.3, 1.8] { part(&mut b, coats[7], [-0.07, 0.07], [-0.16, 0.0], [z, z + 0.05]) }
    b.finish_whole(pack, "pipe")
}

/// The house styles `n0`, `n1` and so on that `tools/fronts.py` modelled, each in three colour schemes. Their materials are those of meshes of the pack, by name.
pub(crate) fn fronts(pack: &mut Pack) -> R<()> {
    const NONE: u32 = u32::MAX; let b: &[u8] = include_bytes!("fronts.bin"); assert_eq!(&b[..4], b"LSFR"); let n: Vec<usize> = (0..5).map(|i| u32::from_le_bytes(b[4 + 4 * i..][..4].try_into().unwrap()) as usize).collect();
    fn list<T: bytemuck::Pod>(b: &[u8]) -> Vec<T> { b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect() } let part = |i: usize| { let a = 24 + n[..i].iter().sum::<usize>(); &b[a..a + n[i]] };
    let base = pack.materials().to_vec(); let glass = base.iter().position(|m| m.class == 3 && m.flags & 8 != 0).ok_or("the pack has no window glass")? as u32; let stone = base[pack.material(pack.mesh("box_wall_beige_wall_001")?) as usize]; let mut own = vec![];
    for name in part(0).chunks(64) { let name = std::str::from_utf8(name)?.trim_end_matches('\0');
        own.push(if name == "glass" { glass } else if let Some(c) = name.strip_prefix('#') { let v: Vec<f32> = c.split(',').map(str::parse).collect::<Result<_, _>>()?; let mut m = stone; m.tex = [NONE; 4]; m.flags &= !(4 | 16); (m.tint[0], m.tint[1], m.tint[2], m.rmnu[0], m.rmnu[1]) = (v[0], v[1], v[2], v[3], v[4]); pack.add_materials(&[m]) } else { let short = &name[..name.len().min(31)]; pack.material(pack.mesh(short)?) }) }
    let first = pack.meshes.len() as u32; let mut lets: Vec<crate::pack::Meshlet> = list(part(2)); for l in &mut lets { l.material = own[l.material as usize] } pack.extend(&list::<crate::pack::Mesh>(part(1)), &lets, &list::<crate::pack::Vertex>(part(3)), &list::<u32>(part(4)));
    // Other colours: the wall by a factor, painted wood and metal of a style anew. Handles and rails of bare metal stay.
    let all = pack.materials().to_vec(); let mut list = vec![]; for i in 0.. { let Ok(wall) = pack.mesh(&format!("n{i}_wall")) else { break }; let wm = pack.material(wall);
        let parts: Vec<(u32, String)> = pack.meshes.iter().enumerate().skip(first as usize).filter_map(|(k, m)| { let n = String::from_utf8_lossy(m.name.split(|c| *c == 0).next().unwrap()).into_owned(); n.strip_prefix(&format!("n{i}_")).map(|p| (k as u32, p.to_string())) }).collect();
        for v in 0..2usize { let (c, t) = (PAINTS[(i * 3 + v * 2 + 1) % 6], WALLS[(i * 2 + v * 3 + 1) % 5]); let mut to: Vec<(u32, u32)> = vec![];
            for (mesh, _) in &parts { for m in pack.materials_of(*mesh) { let q = &all[m as usize]; if m == glass || to.iter().any(|x| x.0 == m) { continue }
                if m == wm { let mut q = *q; for k in 0..3 { q.tint[k] *= t[k] } to.push((m, pack.add_materials(&[q]))) } else if q.tex == [NONE; 4] && q.rmnu[1] < 0.1 { let mut q = *q; (q.tint[0], q.tint[1], q.tint[2]) = (c[0], c[1], c[2]); to.push((m, pack.add_materials(&[q]))) } } }
            for (mesh, name) in &parts { list.push((*mesh, format!("n{i}v{}_{name}", v + 1), to.clone())) } } }
    // Lawns of parks, green under the blades of `turf_*`.
    for (k, (name, t)) in [("box_grass_leafy_grass", [0.30, 0.52, 0.22]), ("box_grass_sparse_grass", [0.26, 0.48, 0.20])].into_iter().enumerate() { let Ok(mesh) = pack.mesh(name) else { continue }; let m = pack.material(mesh); let mut q = all[m as usize]; for k in 0..3 { q.tint[k] *= t[k] } let new = pack.add_materials(&[q]); list.push((mesh, format!("lawn_{k}"), vec![(m, new)])) }
    pack.repaint(&list); Ok(())
}

/// Instanced architectural details. Both templates face local -Y and fit a 3 m bay.
pub(crate) fn facade_parts(pack: &mut Pack) -> R<()> {
    use crate::ground::Builder;
    let wall = pack.mesh("box_wall_beige_wall_001")?;
    let stone = pack.material(wall);
    let steel = pack.tinted(wall, [0.085,0.10,0.115]);
    let mut b = Builder::default();
    beam(&mut b, stone, [1.5,0.60,0.07], [2.56,1.16,0.14]);
    for x in [0.32,2.68] {
        beam(&mut b, steel, [x,0.59,1.11], [0.045,1.,0.052]);
        for y in [0.10,0.57,1.05] {
            beam(&mut b, steel, [x,y,0.62], [0.042,0.042,0.97]);
        }
        for z in [0.36,0.61,0.86] {
            beam(&mut b, steel, [x,0.59,z], [0.026,1.,0.026]);
        }
    }
    for z in [0.30,0.54,0.78,1.11] {
        let d = if z > 1. { 0.052 } else { 0.026 };
        beam(&mut b, steel, [1.5,0.10,z], [2.36,d,d]);
    }
    beam(&mut b, steel, [1.5,0.10,0.62], [0.04,0.04,0.97]);
    b.finish_named(pack, &mut Scene::default(), "balcony")?;
    let mut b = Builder::default();
    beam(&mut b, steel, [1.5,0.65,0.12], [2.62,1.23,0.11]);
    for x in [0.34,2.66] {
        beam(&mut b, steel, [x,0.86,0.03], [0.065,0.79,0.065]);
    }
    beam(&mut b, stone, [1.5,0.04,0.13], [2.64,0.04,0.065]);
    b.finish_named(pack, &mut Scene::default(), "canopy")?;
    facade_variety(pack)
}

pub fn build(p: &Pack, side: usize, seed: u64) -> R<Scene> {
    let kit = Kit::new(p)?; let Kit { roof, rooftop, towers, trees, lamp, kerbside, by_wall, shrubs, garden, cone, bench, parked, cracks, patches, oil, holes, fence, grass, gravel, lot, road, walk, kerb, white, yellow, cafe, cart, barrier, picnic, shutters, plates, left, ahead, left_ahead, .. } = &kit; let (lamp, bench, kerb, white, yellow) = (*lamp, *bench, *kerb, *white, *yellow);
    let mut out = Scene { side, wrap: true, objects: 1, ..Default::default() };
    for ty in 0..side { for tx in 0..side {
        let mut t = Tile { out: &mut out, r: Rng::new(seed ^ ((tx as u64) << 32 | ty as u64).wrapping_mul(0xD6E8FEB86659FD93)), o: [tx as f64 * TILE, ty as f64 * TILE], pack: p, front: [0.0; 3], up: 0.0 };
        // Ground, markings, kerbs. Tops: road 0, markings 0.005, pavement 0.15.
        let (b0, b1) = (ROAD, TILE); let mid = (b0 + b1) * 0.5; let kind = t.r.f(); let (park, lots) = (kind < 0.14, (0.14..0.24).contains(&kind));
        let (rd, wk, gr) = (road[0], t.pick(&walk), if lots { t.pick(&lot) } else { t.pick(&grass) });
        let o = t.id(); t.slab(TILE / 2.0, ROAD / 2.0, -0.5, [TILE, ROAD, 0.5], rd, o); let o = t.id(); t.slab(ROAD / 2.0, mid, -0.5, [ROAD, LEN, 0.5], rd, o);
        let gr = if park && !kit.lawn.is_empty() { kit.lawn[gr as usize % kit.lawn.len()] } else { gr }; let o = t.id(); t.slab(mid, mid, -0.4, [LEN - 2.0 * WALK, LEN - 2.0 * WALK, 0.52], gr, o);
        if park && !kit.turf.is_empty() { let half = LEN / 2.0 - WALK; let n = ((half - 1.5) / 2.0).ceil() as usize; let at = |i: usize| { let d = (2.5 + 2.0 * (i % n) as f64).min(half - 1.0); if i < n { mid - d } else { mid + d } }; for j in 0..2 * n { for i in 0..2 * n { let (x, y) = (at(i), at(j)); if (x - mid).abs() < 9.0 && (y - mid).abs() < 9.0 { continue }
            let h = ((i as u64) << 32 | j as u64).wrapping_add(tx as u64 * 7919 + ty as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40; t.put(x, y, 0.12, 1.0, (h & 3) as f64 * Q, kit.turf[(h >> 2) as usize % kit.turf.len()], o) } } }
        for (x, y, s) in [(mid, b0 + 1.9, [LEN, 3.4, 0.55]), (mid, b1 - 1.9, [LEN, 3.4, 0.55]), (b0 + 1.9, mid, [3.4, LEN - 7.2, 0.55]), (b1 - 1.9, mid, [3.4, LEN - 7.2, 0.55])] { let o = t.id(); t.slab(x, y, -0.4, s, wk, o) }
        let k = t.id(); for (x, y, s) in [(mid, b0 + 0.1, [LEN, 0.2, 0.57]), (mid, b1 - 0.1, [LEN, 0.2, 0.57]), (b0 + 0.1, mid, [0.2, LEN - 0.4, 0.57]), (b1 - 0.1, mid, [0.2, LEN - 0.4, 0.57])] { t.slab(x, y, -0.4, s, kerb, k) }
        for k in 0..13 { let a = ROAD + 9.0 + k as f64 * 8.0; if a > TILE - 7.0 { break }
            for l in [2.0, 5.5, 8.9, 9.1, 12.5, 16.0] { let c = (l - 9.0f64).abs() < 0.2; let (n, m) = if c { (8.0, yellow) } else { (3.0, white) }; let o = t.id(); t.slab(a, l, -0.02, [n, 0.12, 0.025], m, o); t.slab(l, a, -0.02, [0.12, n, 0.025], m, o); } }
        for s in [ROAD + 2.4, TILE - 2.4] { let o = t.id(); for k in 0..14 { let a = 1.3 + k as f64 * 1.18; t.slab(s, a, -0.02, [3.0, 0.5, 0.025], white, o); t.slab(a, s, -0.02, [0.5, 3.0, 0.025], white, o); } }
        // Stop lines: before the crosswalk, on the lanes that run towards the junction.
        let o = t.id(); for (x, y, s) in [(TILE - 4.7, 5.5, [0.35, 7.0, 0.025]), (ROAD + 4.7, 12.5, [0.35, 7.0, 0.025]), (12.5, TILE - 4.7, [7.0, 0.35, 0.025]), (5.5, ROAD + 4.7, [7.0, 0.35, 0.025])] { t.slab(x, y, -0.02, s, white, o) }
        // The same as data. Every line runs from the first dash to the last.
        let (a, e) = (ROAD + 7.5, ROAD + 9.0 + ((TILE - 7.0 - ROAD - 9.0) / 8.0).floor().min(12.0) * 8.0 + 1.5); let at = |x: f64, y: f64| [t.o[0] + x, t.o[1] + y, 0.0]; let mut marks = vec![]; let mut add = |kind, style, yellow, width, dash: [f64; 2], at: Vec<[f64; 3]>| { let far = |p: &[f64; 3]| (p[0] - at[0][0]).hypot(p[1] - at[0][1]) + 0.5 * dash[1]; let s = if kind == MarkKind::Line { at.iter().map(far).collect() } else { vec![] }; marks.push(Mark { kind, style, yellow, width, dash, at, s }) };
        for l in [2.0, 5.5, 9.0, 12.5, 16.0] { let (style, yellow, dash, a, e) = if l == 9.0 { ("double_solid", true, [0.0; 2], a - 2.5, e + 2.5) } else { ("dashed", false, [3.0, 5.0], a, e) }; let n = ((e - a) / 4.0).ceil() as usize; let s = |k: usize| a + (e - a) * k as f64 / n as f64; add(MarkKind::Line, style, yellow, 0.12, dash, (0..=n).map(|k| at(s(k), l)).collect()); add(MarkKind::Line, style, yellow, 0.12, dash, (0..=n).map(|k| at(l, s(k))).collect()) }
        for s in [ROAD + 2.4, TILE - 2.4] { let (a, e) = (1.05, 1.3 + 13.0 * 1.18 + 0.25); add(MarkKind::Crosswalk, "zebra", false, 3.0, [0.5, 0.68], vec![at(s - 1.5, a), at(s + 1.5, a), at(s + 1.5, e), at(s - 1.5, e)]); add(MarkKind::Crosswalk, "zebra", false, 3.0, [0.5, 0.68], vec![at(a, s - 1.5), at(e, s - 1.5), at(e, s + 1.5), at(a, s + 1.5)]) }
        for (x, y, u, v) in [(TILE - 4.7, 5.5, 0.35, 7.0), (ROAD + 4.7, 12.5, 0.35, 7.0), (12.5, TILE - 4.7, 7.0, 0.35), (5.5, ROAD + 4.7, 7.0, 0.35)] { add(MarkKind::Stop, "solid", false, 0.35, [0.0; 2], vec![at(x - u / 2.0, y - v / 2.0), at(x + u / 2.0, y - v / 2.0), at(x + u / 2.0, y + v / 2.0), at(x - u / 2.0, y + v / 2.0)]) }
        t.out.marks.append(&mut marks);
        // Lane arrows, wear and covers on the road, as decals.
        for back in [11.0, 34.0] { for (inner, x, y, yaw) in [(true, TILE - back, 7.25, 0.0), (false, TILE - back, 3.75, 0.0), (true, ROAD + back, 10.75, PI), (false, ROAD + back, 14.25, PI), (true, 10.75, TILE - back, Q), (false, 14.25, TILE - back, Q), (true, 7.25, ROAD + back, -Q), (false, 3.75, ROAD + back, -Q)] {
            let set = if inner { if left_ahead.is_empty() { &left } else { &left_ahead } } else { &ahead }; if !set.is_empty() { let m = t.pick(set); t.ground(x, y, 0.0, 2.6, 4.6, yaw, m, true) } } }
        for (set, n, lo, hi) in [(&patches, 5, 1.6, 4.0), (&cracks, 9, 3.0, 7.0), (&oil, 5, 0.8, 1.8), (&holes, 3, 0.75, 0.85)] { for _ in 0..n {
            let (a, l) = (t.r.range(0.0, TILE), t.r.range(2.2, 15.8)); let l = if std::ptr::eq(set, &oil) && t.r.f() < 0.7 { if t.r.f() < 0.5 { 1.0 } else { 17.0 } } else { l }; let (w, yaw, m) = (t.r.range(lo, hi), t.r.below(4) as f64 * Q, t.pick(set)); let (x, y) = if t.r.f() < 0.5 { (a, l) } else { (l, a) };
            let (w2, yaw) = if std::ptr::eq(set, &patches) { (w * t.r.range(0.6, 1.8), yaw) } else { (w, yaw) }; t.ground(x, y, 0.0, w, w2, yaw, m, false) } }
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
    #[test]
    fn facade_details_keep_layout_and_labels() {
        let Ok(mut pack) = Pack::open(std::path::Path::new("assets/city.lsp")) else { return };
        let base = build(&pack, 5, 3).unwrap();
        let first = pack.meshes.len() as u32;
        facade_parts(&mut pack).unwrap();
        let detailed = build(&pack, 5, 3).unwrap();
        assert_eq!(base.objects, detailed.objects);
        let added = |o: &Instance| ["balcony_", "canopy_", "shop_", "belt_", "cornice_", "pipe_"].iter().any(|p| pack.meshes[o.mesh as usize].name.starts_with(p.as_bytes()));
        let original: Vec<_> = detailed.instances.iter().copied().filter(|o| !added(o)).collect();
        assert!(original.iter().any(|o| o.mesh >= first), "no building has another colour scheme");
        assert_eq!(original.len(), base.instances.len());
        for (a, b) in original.iter().zip(&base.instances) { assert!(a.rows == b.rows && a.tile == b.tile && a.object_id == b.object_id) }
        let materials: &[crate::pack::Material] = bytemuck::cast_slice(pack.section(4));
        for prefix in ["balcony_", "canopy_", "shop_", "belt_", "cornice_", "pipe_"] {
            let parts: Vec<_> = detailed.instances.iter().filter(|o| pack.meshes[o.mesh as usize].name.starts_with(prefix.as_bytes())).collect();
            assert!(!parts.is_empty());
            for part in parts {
                assert_eq!(materials[pack.material(part.mesh) as usize].class, 3);
                assert!((part.rows[2][3] > 2.4 || matches!(prefix, "shop_" | "pipe_")) && part.object_id < base.objects);
            }
        }
    }
    /// The repeating city must stay what earlier measurements used. Needs the asset pack; without it there is nothing to check.
    #[test] fn grid_city_stays_the_same() {
        let Ok(p) = Pack::open(std::path::Path::new("assets/city.lsp")) else { return }; let s = build(&p, 5, 3).unwrap(); let mut h = 0u64;
        let o: Vec<[f64; 5]> = s.obstacles.iter().map(|o| [o.x, o.y, o.yaw, o.hx, o.hy]).collect(); for b in [bytemuck::cast_slice::<_, u8>(&s.instances), bytemuck::cast_slice(&s.decals), bytemuck::cast_slice(&s.lights), bytemuck::cast_slice(&o)] { for c in b.chunks(8) { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) } }
        println!("{} instances, {} decals, {} lights, {} obstacles", s.instances.len(), s.decals.len(), s.lights.len(), o.len()); assert_eq!(h, 18146452698219127207);
    }
}
