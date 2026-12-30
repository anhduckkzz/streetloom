//! What the cameras are: size, lens and film of each, how their views share the images they are drawn in, and the boxes around what they see.
use crate::{gpu::R, lens::{Face, Lens, LensCfg, N}, pack::{Mesh, Meshlet, Pack, Vertex}};
use bytemuck::{Pod, Zeroable};

/// `ev`: stops brighter or darker. `auto`: exposure from the picture itself, else fixed for each weather. `shot`: noise of a white pixel from the chance arrival of light, `read`: noise of the sensor,
/// both as a share of white. `curve`: 0 film, 1 clipped, 2 neutral, 3 log, 4 raw. `event`: change of log brightness for an event up and down, and how much that varies between pixels.
/// `blur`: how much of a step the shutter is open, 0 for a sharp picture. `flare`: of the sun, 1 as in a common lens. `drops`: of rain on the glass while it rains, 1 for a lens nobody wipes.
/// `soft`: how far the lens spreads a point, pixels. `fringe`: how far red and blue lie apart from green in the corners, pixels. `bayer`: 1 for a sensor that sees one colour per pixel. `sharpen`: by the camera's own processor. `jpeg`: quality of the saved picture, 1 to 100, 0 for none. `glare`: halo around lamps at night, 1 as in a common lens.
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Film { pub auto: bool, pub ev: f32, pub shot: f32, pub read: f32, pub curve: u32, pub contrast: f32, pub saturation: f32, pub vignette: f32, pub white: [f32; 3], pub event: [f32; 3], pub blur: f32, pub flare: f32, pub drops: f32, pub soft: f32, pub fringe: f32, pub sharpen: f32, pub jpeg: f32, pub glare: f32, pub bayer: f32, /** How much of a step passes between the first and the last row of the picture, 0 for all at once. */ pub roll: f32 }
impl Film { /** Does the picture need `optics.comp`? */ pub fn optics(&self) -> bool { self.blur > 0.0 || self.roll > 0.0 || self.flare > 0.0 || self.drops > 0.0 || self.lens() || self.bayer > 0.0 || self.sharpen > 0.0 || self.jpeg > 0.0 } pub fn lens(&self) -> bool { self.soft > 0.0 || self.fringe > 0.0 } }
impl Default for Film { fn default() -> Self { Film { auto: false, ev: 0.0, shot: 0.0, read: 0.0, curve: 0, contrast: 1.0, saturation: 1.0, vignette: 0.0, white: [1.0; 3], event: [0.3, 0.3, 0.0], blur: 0.0, flare: 0.0, drops: 0.0, soft: 0.0, fringe: 0.0, sharpen: 0.0, jpeg: 0.0, glare: 1.0, bayer: 0.0, roll: 0.0 } } }
#[derive(Clone, Copy, Debug)] pub struct EyeCfg { pub w: u32, pub h: u32, pub lens: Option<LensCfg>, pub film: Film }
/// Where a camera is and was one step ago (axes right, up, forward), and how far it came.
#[derive(Clone, Copy, Debug, Default)] pub struct Pose { pub pos: [f64; 3], pub axes: [[f64; 3]; 3], pub old: [[f64; 3]; 3], pub moved: [f64; 3], pub focal: [f64; 2], pub seed: u32, pub fresh: bool }
/// Matches `Eye` in common.glsl.
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Eye { pub size: [u32; 2], pub first: u32, pub cam: u32, pub flags: u32, pub face: u32, pub faces: u32, pub seed: u32, pub axes: [[f32; 4]; 3], pub old: [[f32; 4]; 3], pub k: [f32; 4], pub span: [f32; 4], pub ev: f32, pub shot: f32, pub read: f32, pub vignette: f32, pub contrast: f32, pub saturation: f32, pub curve: u32, pub blur: f32, pub white: [f32; 4], pub event: [f32; 4], pub lens: u64, pub flare: f32, pub drops: f32, pub soft: f32, pub fringe: f32, pub sharpen: f32, pub jpeg: f32, pub glare: f32, pub bayer: f32, pub roll: f32, pub pad: f32 }
const _: () = assert!(size_of::<Eye>() == 272);
pub const TONE: u32 = 1; pub const AUTO: u32 = 2; pub const NOISE: u32 = 4; pub const FRESH: u32 = 8; pub const DONE: u32 = 16; pub const OPTICS: u32 = 32;
/// Floats per lens on the GPU: both tables and the axes of the faces, rounded up to whole 16 bytes.
pub const TABLE: usize = 2 * N + 16;

/// One view: a whole camera, or one face of a wide lens.
#[derive(Clone, Copy, Debug)] pub struct Slot { pub world: u32, pub cam: u32, pub face: u32, pub group: u32 }
/// Views of the same size, drawn together. `most`: the largest picture they belong to.
#[derive(Clone, Debug)] pub struct Group { pub w: u32, pub h: u32, pub lens: bool, pub first: u32, pub n: u32, pub cols: u32, pub block: u32, pub most: [u32; 2] }
impl Group { pub fn rows(&self) -> u32 { self.block.div_ceil(self.cols) } }
pub struct Plan { pub slots: Vec<Slot>, pub groups: Vec<Group>, pub atlas: [u32; 2], /** First pixel of each camera within a world, and pixels of a world. */ pub at: Vec<u64>, pub px: u64, pub lenses: Vec<Option<Lens>>, /** The view of each world's first camera. */ pub front: Vec<u32> }
impl Plan {
    /// `room`: samples in the shared images, unless a single view has more; `limit`: their largest side.
    pub fn new(worlds: u32, eyes: &[EyeCfg], ss: u32, room: u64, limit: u32) -> R<Plan> {
        let lenses = eyes.iter().enumerate().map(|(i, e)| { if e.w == 0 || e.h == 0 || e.w > 16384 || e.h > 16384 { return Err(format!("camera {i}: a picture has 1 to 16384 pixels each way").into()) } e.lens.map(|l| Lens::new(&l, e.w, e.h).map_err(|m| format!("camera {i}: {m}").into())).transpose() }).collect::<R<Vec<_>>>()?;
        let (mut at, mut px) = (vec![], 0u64); for e in eyes { at.push(px); px += e.w as u64 * e.h as u64 } if px * worlds as u64 >= 1 << 32 { return Err("more than 4 billion pixels".into()) }
        // The front face of a lens sets the exposure for all, so front faces come first.
        let mut keys: Vec<((bool, bool, u32, u32), Vec<(u32, u32)>)> = vec![]; for side in [false, true] { for (c, e) in eyes.iter().enumerate() { let faces: Vec<[u32; 2]> = lenses[c].as_ref().map_or(vec![[e.w, e.h]], |l| l.faces.iter().map(|f| f.px).collect());
            for (f, p) in faces.iter().enumerate().filter(|(f, _)| (*f > 0) == side) { let k = (side, lenses[c].is_some(), p[0], p[1]); let v = (c as u32, f as u32); match keys.iter_mut().find(|x| x.0 == k) { Some(x) => x.1.push(v), None => keys.push((k, vec![v])) } } } }
        let (mut slots, mut groups, mut atlas, mut front) = (vec![], vec![], [0u32; 2], vec![0; worlds as usize]);
        for ((_, lens, w, h), views) in keys {
            let n = views.len() as u32 * worlds; let shape = |n: u32| { let c = (1..=n).min_by_key(|c| { let (w, h) = (c * w, n.div_ceil(*c) * h); (w.max(h), w * h) }).unwrap(); (c, [c * w * ss, n.div_ceil(c) * h * ss]) };
            let one = (w * ss) as u64 * (h * ss) as u64; let block = (1..=n.min(4096)).rev().find(|k| { let a = shape(*k).1; a[0] as u64 * a[1] as u64 <= room.max(one) && a[0].max(a[1]) <= limit }).unwrap_or(1); let (cols, a) = shape(block);
            let g = groups.len() as u32; let first = slots.len() as u32; for world in 0..worlds { for &(cam, face) in &views { if cam == 0 && face == 0 { front[world as usize] = slots.len() as u32 } slots.push(Slot { world, cam, face, group: g }) } }
            let most = views.iter().fold([0; 2], |m, v| [m[0].max(eyes[v.0 as usize].w), m[1].max(eyes[v.0 as usize].h)]); groups.push(Group { w, h, lens, first, n, cols, block, most }); atlas = [atlas[0].max(a[0]), atlas[1].max(a[1])];
        }
        Ok(Plan { slots, groups, atlas, at, px, lenses, front })
    }
    /// The tables of all lenses, `TABLE` floats each.
    pub fn tables(&self) -> Vec<f32> { let mut v = vec![]; for l in self.lenses.iter().flatten() { let a = v.len(); v.extend(&l.angle); v.extend(&l.radius); for f in &l.faces { v.extend(f.fwd.map(|x| x as f32)) } v.resize(a + TABLE, 0.0) } v }
    pub fn face(&self, s: &Slot) -> Option<&Face> { self.lenses[s.cam as usize].as_ref().map(|l| &l.faces[s.face as usize]) }
}

/// The part of a mesh that counts as an object: its class and bounds.
#[derive(Clone, Copy, Debug)] pub struct Solid { pub class: u32, pub lo: [f32; 3], pub hi: [f32; 3] }
/// Classes that get boxes: traffic lights, signs, people and everything that drives. Matches shade.comp.
pub fn boxed(class: u32) -> bool { matches!(class, 7 | 8 | 12..=19) }
pub fn solid(p: &Pack, m: &Mesh) -> Option<Solid> {
    let ms: &[Meshlet] = bytemuck::cast_slice(p.section(1)); let vs: &[Vertex] = bytemuck::cast_slice(p.section(2)); let mt: &[crate::pack::Material] = bytemuck::cast_slice(p.section(4)); let l = m.lods[0]; let mut o: Option<Solid> = None;
    for c in &ms[l.first as usize..][..l.count as usize] { let k = mt[c.material as usize].class; if !boxed(k) { continue } let o = o.get_or_insert(Solid { class: k, lo: [f32::MAX; 3], hi: [f32::MIN; 3] });
        for v in &vs[c.verts as usize..][..(c.counts & 255) as usize] { for a in 0..3 { let q = m.lo[a] + m.ext[a] * v.p[a] as f32 / 65535.0; o.lo[a] = o.lo[a].min(q); o.hi[a] = o.hi[a].max(q) } } } o
}
/// The two lights on a post: the one at the post and the one on the arm, which lie on either side of the middle of the mesh. Matches `on_arm` in common.glsl.
pub fn lights(p: &Pack, m: &Mesh) -> [Option<Solid>; 2] {
    let ms: &[Meshlet] = bytemuck::cast_slice(p.section(1)); let vs: &[Vertex] = bytemuck::cast_slice(p.section(2)); let mt: &[crate::pack::Material] = bytemuck::cast_slice(p.section(4)); let l = m.lods[0]; let mut o = [None; 2];
    for c in ms[l.first as usize..][..l.count as usize].iter().filter(|c| mt[c.material as usize].class == 7) { for v in &vs[c.verts as usize..][..(c.counts & 255) as usize] {
        let q: [f32; 3] = std::array::from_fn(|a| m.lo[a] + m.ext[a] * v.p[a] as f32 / 65535.0); let o = o[(q[1] > m.lo[1] + 0.5 * m.ext[1]) as usize].get_or_insert(Solid { class: 7, lo: q, hi: q }); for a in 0..3 { o.lo[a] = o.lo[a].min(q[a]); o.hi[a] = o.hi[a].max(q[a]) } } } o
}
/// The rectangle that a box fills in a picture, seen in full: `corners` relative to the camera in its own frame (x right, y down, z forward).
pub fn outline(corners: &[[f64; 3]; 8], e: &EyeCfg, lens: Option<&Lens>, focal: [f64; 2]) -> Option<[f64; 4]> {
    let mut r = [f64::MAX, f64::MAX, f64::MIN, f64::MIN]; let mut add = |p: [f64; 2]| { r = [r[0].min(p[0]), r[1].min(p[1]), r[2].max(p[0]), r[3].max(p[1])] }; const NEAR: f64 = 0.05;
    for a in 0..8usize { for k in 0..3 { let b = a ^ (1 << k); if b < a { continue } let (mut p, mut q) = (corners[a], corners[b]);
        if let Some(l) = lens { let end = l.end; for i in 0..=16 { let t = i as f64 / 16.0; let d: [f64; 3] = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t); if d[0].hypot(d[1]).atan2(d[2]) <= l.most { add(l.point(d, end)) } } continue }
        if p[2] < NEAR && q[2] < NEAR { continue } if p[2] > q[2] { (p, q) = (q, p) } if p[2] < NEAR { let t = (NEAR - p[2]) / (q[2] - p[2]); p = std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t) }
        for d in [p, q] { add([e.w as f64 * 0.5 + focal[0] * d[0] / d[2], e.h as f64 * 0.5 + focal[1] * d[1] / d[2]]) } } }
    let (w, h) = (e.w as f64, e.h as f64); (r[0] < w && r[1] < h && r[2] > 0.0 && r[3] > 0.0).then(|| [r[0].max(0.0), r[1].max(0.0), r[2].min(w), r[3].min(h)])
}

#[cfg(test)] mod tests {
    use super::*;
    fn eye(w: u32, h: u32) -> EyeCfg { EyeCfg { w, h, lens: None, film: Film::default() } }
    #[test] fn views_of_one_size_stay_in_order() { let p = Plan::new(2, &[eye(1280, 720); 6], 2, 2560 * 1440, 16384).unwrap(); assert_eq!(p.groups.len(), 1); assert_eq!((p.groups[0].cols, p.groups[0].block, p.atlas), (1, 1, [2560, 1440])); for (i, s) in p.slots.iter().enumerate() { assert_eq!((s.world as usize * 6 + s.cam as usize, s.face), (i, 0)) } assert_eq!(p.front, [0, 6]) }
    #[test] fn mixed_sizes_and_a_lens() {
        let l = EyeCfg { lens: Some(LensCfg { kind: 1, f: [0.0; 2], c: [0.0; 2], k: [0.0; 6], fov: 190.0 }), ..eye(640, 480) }; let p = Plan::new(3, &[eye(320, 200), l, eye(100, 100), eye(320, 200)], 1, 2560 * 1440, 16384).unwrap();
        assert_eq!(p.slots.len(), 3 * (3 + 5)); let mut seen = std::collections::HashSet::new(); for (i, s) in p.slots.iter().enumerate() { assert!(seen.insert((s.world, s.cam, s.face))); let g = &p.groups[s.group as usize]; assert!((g.first..g.first + g.n).contains(&(i as u32))); assert!(g.cols * g.w <= p.atlas[0] && g.rows() * g.h <= p.atlas[1]) }
        assert_eq!(p.at, [0, 64000, 64000 + 307200, 74000 + 307200]); let front = p.slots.iter().rposition(|s| s.cam == 1 && s.face == 0).unwrap(); assert!(p.slots.iter().position(|s| s.face > 0).unwrap() > front); assert!(p.front.iter().enumerate().all(|(w, v)| { let s = p.slots[*v as usize]; (s.world, s.cam, s.face) == (w as u32, 0, 0) }))
    }
    #[test] fn outlines() { let at = |z: f64| std::array::from_fn::<[f64; 3], 8, _>(|i| [if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, z + if i & 4 == 0 { -1.0 } else { 1.0 }]); let e = eye(200, 100);
        assert_eq!(outline(&at(11.0), &e, None, [100.0; 2]), Some([90.0, 40.0, 110.0, 60.0])); assert_eq!(outline(&at(0.0), &e, None, [100.0; 2]), Some([0.0, 0.0, 200.0, 100.0])); assert_eq!(outline(&at(-9.0), &e, None, [100.0; 2]), None) }
}
