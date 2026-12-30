//! The lane network that traffic, pedestrians and the ego follow. Built from the repeating grid city or from an OpenDRIVE map;
//! nothing beyond this file knows which. Positions are in metres in the city, which repeats every `size` metres.
use crate::{gpu::R, scene::{ROAD, TILE}, xodr::{Build, Map, Road}};
use std::{collections::HashMap, f64::consts::{FRAC_PI_2 as Q, PI, TAU}};

pub const GREEN: f64 = 13.0; pub const YELLOW: f64 = 3.0; pub const PHASE: f64 = 18.0; pub const NONE: u32 = u32::MAX;
#[derive(Clone, Copy, Default, Debug, PartialEq)] pub struct Pose { pub x: f64, pub y: f64, pub z: f64, pub yaw: f64, /** Rise per metre. */ pub slope: f64, /** Left side up, radians. */ pub bank: f64 }
/// What a driver must do before entering a junction.
#[derive(Clone, Copy, PartialEq, Debug, Default)] pub enum Rule { #[default] Free, Yield, Stop }
/// Vehicles on this path and on `other` can touch while both centres are inside their zone. A zone is [from, to] here and [from, to] on the
/// other path, and may reach onto the lanes before and after. One for each pair of sizes: 0 cars, 1 long one there, 2 long one here, 3 both.
#[derive(Clone, Copy, Debug)] pub struct Conflict { pub other: u32, pub zone: [[f32; 4]; 4] }
/// Length and width of the two sizes, with room to spare.
pub const SIZES: [(f64, f64); 2] = [(5.5, 2.3), (12.1, 2.9)]; /// A real long vehicle.
pub const LONG: (f64, f64) = (11.5, 2.5);
/// How far zones reach beyond a way.
pub const BEYOND: f64 = 7.0;
/// A long vehicle begins to move over this far before a turn, and at least the length of the longest is needed for it.
pub const SWING: f64 = 15.0;
/// One lane from junction to junction, or one way through a junction.
#[derive(Clone, Debug, Default)] pub struct Path {
    pub len: f64, step: f64, at: Vec<Pose>, pub width: f64, pub next: Vec<u32>, pub prev: Vec<u32>, /** Set for ways through a junction. */ pub junction: Option<u32>,
    /** 0 outside junctions, 1 straight, 2 right, 3 left. */ pub turn: u8, /** Speed limit, and the limit the bends set. */ pub limit: f64, pub bend: f64, /** Where to stop before a junction. */ pub stop: f64,
    pub light: Option<u8>, pub rule: Rule, pub conflicts: Vec<Conflict>, /** Bends outside junctions where long vehicles reach into a lane of oncoming traffic. */ pub narrows: Vec<Conflict>, /** Ways that start on the same lane, and how long they stay together. */ pub twins: Vec<(u32, f64)>, /** (position, crossing, distance along the crossing). */ pub crossings: Vec<(f64, u32, f64)>, /** A trip that never ends can start here. */ pub endless: bool, /** Metres of the longest trip from its start. */ pub ahead: f64,
    /** Lanes to change to. */ pub beside: Vec<Beside>, /** The lane ends, the one beside it goes on. */ pub ends: bool,
}
/// A lane in the same direction next to this one, from `from` to `to`, where the line between them may be crossed. `at`: the same two places on the other lane.
#[derive(Clone, Copy, Debug)] pub struct Beside { pub other: u32, pub from: f64, pub to: f64, pub at: [f64; 2], pub left: bool }
#[derive(Clone, Debug, Default)] pub struct Junction { pub x: f64, pub y: f64, pub r: f64, pub phases: u8, pub offset: f64, pub ways: Vec<u32> }
/// What a line of the lane map is: the middle of a lane, the line between two lanes of one direction, between two directions, the edge of the road, a way through a junction, a crossing, where drivers stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)] pub enum LineKind { Centre, Divider, Middle, Edge, Way, Crossing, Stop }
/// `id`: the lane it belongs to, or the crossing.
#[derive(Clone, Debug)] pub struct Line { pub kind: LineKind, pub id: u32, pub at: Vec<[f64; 3]> }
/// A pavement or a crossing, walked in both directions.
#[derive(Clone, Debug, Default)] pub struct Walk { pub len: f64, at: Vec<[f64; 4]>, pub ends: [u32; 2], pub crossing: Option<u32> }
#[derive(Clone, Debug, Default)] pub struct Crossing { pub walk: u32, /** Metres from its ends to the kerb. */ pub kerb: f64, /** The light of the traffic it crosses. */ pub light: Option<(u32, u8)>, pub hits: Vec<(u32, f64, f64)> }
#[derive(Clone, Copy, Debug)] pub struct Post { pub x: f64, pub y: f64, pub z: f64, pub yaw: f64, pub junction: u32, pub phase: u8 }
/// Part of the ground: corners in order, heights, may one drive there.
#[derive(Clone, Copy, Debug)] pub struct Quad { pub p: [[f64; 3]; 4], pub road: bool, /** Gravel or soil. */ pub dirt: bool, /** Part of a bridge, tunnel or cut. */ pub work: Option<Build> }
#[derive(Default)] pub struct Net { pub side: usize, pub size: f64, pub grid: bool, /** Most lanes lead to an end of the map: traffic leaves there, and trips finish. */ pub open: bool, pub paths: Vec<Path>, pub junctions: Vec<Junction>, pub walks: Vec<Walk>, pub crossings: Vec<Crossing>, pub nodes: Vec<Vec<(u32, bool)>>, pub posts: Vec<Post>, pub quads: Vec<Quad>, quad_cells: HashMap<(i32, i32), Vec<u32>>, /** Road between the ways of junctions, which no lane covers. */ pub fills: Vec<(u32, [[f64; 3]; 4])>, /** Where those end on open land; the road is on the left. */ pub rims: Vec<(u32, [[f64; 3]; 2])>, /** Per 64 m cell: places on lanes and on pavements, and the posts, nearest first. */ pub places: Vec<Vec<(u32, f64)>>, pub strolls: Vec<Vec<(u32, f64)>>, near_posts: Vec<Vec<u32>>, /** Courses of ferries on the water. */ pub ferries: Vec<Vec<[f64; 3]>>, /** What was moved: map origin in the city. */ pub origin: [f64; 2], /** What is beside roads and pavements. */ pub land: Option<std::sync::Arc<crate::ground::Land>> }
const CELL: f64 = 64.0;

pub fn wrap(a: f64, size: f64) -> f64 { a - (a / size).round() * size }
#[derive(Clone, Copy, Default, Debug)] pub struct Obb { pub x: f64, pub y: f64, pub z: f64, pub yaw: f64, pub hx: f64, pub hy: f64 }
pub fn overlap(a: &Obb, b: &Obb, size: f64) -> bool {
    let (dx, dy) = (wrap(b.x - a.x, size), wrap(b.y - a.y, size)); if dx * dx + dy * dy > (a.hx.hypot(a.hy) + b.hx.hypot(b.hy)).powi(2) || (a.z - b.z).abs() > 3.0 { return false }
    let ax = |o: &Obb| { let (s, c) = o.yaw.sin_cos(); [(c, s, o.hx), (-s, c, o.hy)] }; let (ua, ub) = (ax(a), ax(b));
    ua.iter().chain(&ub).all(|n| { let r = |u: &[(f64, f64, f64); 2]| u.iter().map(|k| (k.0 * n.0 + k.1 * n.1).abs() * k.2).sum::<f64>(); (dx * n.0 + dy * n.1).abs() <= r(&ua) + r(&ub) })
}

impl Path {
    /// From closely spaced points (x, y, z, bank). Straight ones keep only their ends.
    pub fn new(p: &[[f64; 4]], width: f64) -> Path {
        let mut cum = vec![0.0]; for w in p.windows(2) { cum.push(cum.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])) } let len = *cum.last().unwrap(); let (a, b) = (p[0], p[p.len() - 1]);
        let straight = p.iter().zip(&cum).all(|(q, c)| { let t = c / len.max(1e-9); (0..4).all(|k| (a[k] + (b[k] - a[k]) * t - q[k]).abs() < 2e-3) }); let n = if straight { 1 } else { (len / 0.5).ceil() as usize }.max(1); let step = len / n as f64;
        let get = |s: f64| -> [f64; 4] { let i = cum.partition_point(|c| *c <= s).clamp(1, p.len() - 1); let t = ((s - cum[i - 1]) / (cum[i] - cum[i - 1]).max(1e-12)).clamp(0.0, 1.0); std::array::from_fn(|k| p[i - 1][k] + (p[i][k] - p[i - 1][k]) * t) };
        // Heading and slope from the chords between samples; the ends continue the trend.
        let q: Vec<[f64; 4]> = (0..=n).map(|i| get(i as f64 * step)).collect(); let mut last = f64::NAN; let c: Vec<(f64, f64)> = q.windows(2).map(|w| { let d = [w[1][0] - w[0][0], w[1][1] - w[0][1], w[1][2] - w[0][2]]; let mut a = d[1].atan2(d[0]); if !last.is_nan() { a = last + wrap(a - last, TAU) } last = a; (a, d[2] / d[0].hypot(d[1]).max(1e-9)) }).collect();
        let mix = |i: usize| -> (f64, f64) { let m = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t); if n == 1 { c[0] } else if i == 0 { m(c[0], c[1], -0.5) } else if i == n { m(c[n - 1], c[n - 2], -0.5) } else { m(c[i - 1], c[i], 0.5) } };
        let at = q.iter().enumerate().map(|(i, q)| { let (yaw, slope) = mix(i); Pose { x: q[0], y: q[1], z: q[2], yaw, slope, bank: q[3] } }).collect::<Vec<_>>();
        let mut o = Path { len, step, at, width, limit: 13.9, bend: 99.0, stop: len, ..Default::default() }; o.bend = o.sharpest(); o
    }
    pub fn pose(&self, s: f64) -> Pose {
        let s2 = s.clamp(0.0, self.len); let i = ((s2 / self.step) as usize).min(self.at.len().saturating_sub(2)); let (a, b) = (&self.at[i], &self.at[(i + 1).min(self.at.len() - 1)]); let t = (s2 / self.step - i as f64).clamp(0.0, 1.0); let m = |a: f64, b: f64| a + (b - a) * t;
        let mut p = Pose { x: m(a.x, b.x), y: m(a.y, b.y), z: m(a.z, b.z), yaw: m(a.yaw, b.yaw), slope: m(a.slope, b.slope), bank: m(a.bank, b.bank) }; let o = s - s2; if o != 0.0 { p.x += o * p.yaw.cos(); p.y += o * p.yaw.sin(); p.z += o * p.slope } p
    }
    /// How far to the left a vehicle this long keeps in a bend, so that its corners reach less into the lane outside: half of how far the lane curves away
    /// under it, but never over the inner edge of the lane, and nothing at the ends of the path.
    pub fn lean(&self, s: f64, l: f64, w: f64) -> f64 {
        let room = 0.5 * (self.width - w) - 0.05; let near = (s.min(self.len - s) / 10.0).clamp(0.0, 1.0); if room <= 0.0 || near == 0.0 || self.at.len() < 3 { return 0.0 }
        let (a, m, b) = (self.pose(s - 0.5 * l), self.pose(s), self.pose(s + 0.5 * l)); let (sn, cs) = m.yaw.sin_cos(); (0.5 * ((0.5 * (a.y + b.y) - m.y) * cs - (0.5 * (a.x + b.x) - m.x) * sn)).clamp(-room, room) * near * near * (3.0 - 2.0 * near)
    }
    /// Metres to the left, and the change of that per metre, by which a vehicle this long swings out where this way through a junction begins to turn, `s` metres
    /// after its start: outwards first, as far as the lane before has room, to the left then a little further (to the right there may be people on the pavement), back in the middle by the half of the turn. Before the start, `s` below 0, it moves over.
    /// `lane`: width of the lane before. Its corners, which turn with it, stay in that lane too.
    pub fn swing(&self, s: f64, l: f64, w: f64, lane: f64) -> (f64, f64) {
        let turn = self.at[self.at.len() - 1].yaw - self.at[0].yaw; if self.junction.is_none() || turn.abs() < 0.6 || l <= 6.0 || s <= -SWING || s >= 0.6 * self.len { return (0.0, 0.0) }
        let most = (0.25 * (l - 6.0)).min(1.5); let n = 0.6 * self.len; let corner = (1.0 + 0.75 * l / SWING).max(0.9 + 0.57 * l / n); let first = most.min((0.5 * (lane.min(self.width) - w) - 0.05) / corner).max(0.0); let more = if turn > 0.0 { 0.0 } else { (most - first).min(0.035 * self.len).min(0.25 / (1.0 + 1.57 * l / n)) }; let smooth = |u: f64| (u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u));
        let (y, t) = if s < 0.0 { let (a, b) = smooth(1.0 + s / SWING); (first * a, first * b / SWING) } else { let u = s / n; let (a, b) = smooth(u); (first * (1.0 - a) + more * (PI * u).sin().powi(2), -first * b / n + more * PI / n * (TAU * u).sin()) }; (-turn.signum() * y, -turn.signum() * t)
    }
    /// Speed at which the tightest bend, measured over 3 m, needs 2.2 m/s² sideways.
    fn sharpest(&self) -> f64 { let mut v: f64 = 99.0; let k = (3.0 / self.step).ceil() as usize; if self.at.len() > k { for i in 0..self.at.len() - k { let c = (self.at[i + k].yaw - self.at[i].yaw).abs() / (k as f64 * self.step); if c > 1e-4 { v = v.min((2.2 / c).sqrt()) } } } v.max(3.0) }
    /// World point -> (s, metres to the left). The ends go on straight. `hint`: search only near this s.
    pub fn project(&self, x: f64, y: f64, size: f64, hint: Option<f64>) -> (f64, f64) {
        let n = self.at.len() - 1; let (lo, hi) = hint.map_or((0, n), |h| ((((h - 12.0) / self.step).max(0.0) as usize).min(n - 1), (((h + 12.0) / self.step).ceil().max(1.0) as usize).min(n))); let hi = hi.max(lo + 1); let mut best = (f64::MAX, 0.0, 0.0);
        for i in lo..hi { let (a, b) = (&self.at[i], &self.at[i + 1]); let (dx, dy) = (b.x - a.x, b.y - a.y); let l = dx.hypot(dy).max(1e-9); let (ux, uy) = (dx / l, dy / l); let (px, py) = (wrap(x - a.x, size), wrap(y - a.y, size)); let mut t = px * ux + py * uy; if i > 0 { t = t.max(0.0) } if i + 1 < n { t = t.min(l) }
            let (ex, ey) = (px - t * ux, py - t * uy); let d = ex.hypot(ey); if d < best.0 { best = (d, i as f64 * self.step + t / l * self.step, ux * py - uy * px) } }
        if n > 1 { for _ in 0..2 { let q = self.pose(best.1); let (sn, c) = q.yaw.sin_cos(); let (px, py) = (wrap(x - q.x, size), wrap(y - q.y, size)); best.1 += px * c + py * sn; best.2 = c * py - sn * px } } (best.1, best.2)
    }
}
impl Net {
    /// Where the middle of a vehicle this long is that follows `path` and goes on to `next`: metres to the left of the path, and the change of that per metre. See `Path::lean` and `Path::swing`.
    pub fn long(&self, path: u32, next: u32, s: f64, l: f64, w: f64) -> (f64, f64) {
        let p = &self.paths[path as usize]; let lean = p.lean(s, l, w); let (y, t) = if p.junction.is_some() { p.swing(s, l, w, self.lane_before(p)) } else if next != NONE && p.len > SWING && s > p.len - SWING { let q = &self.paths[next as usize]; q.swing(s - p.len, l, w, Self::room(p)) } else { return (lean, 0.0) }; let room = 0.5 * (p.width - w) - 0.05; (if p.junction.is_none() && room > 0.0 && lean != 0.0 { (lean + y).clamp(-room, room) } else { lean + y }, t)
    }
    /// The width of a lane as far as it can be used to swing out at its end: nothing if it is too short to move over in, or bends there, where the corners of a long vehicle already need the room.
    fn room(b: &Path) -> f64 { let end = b.pose(b.len).yaw; if b.len > SWING && [7.0, 14.0, 21.0].iter().all(|d| (b.pose((b.len - d).max(0.0)).yaw - end).abs() < 0.06) { b.width } else { 0.0 } }
    fn lane_before(&self, p: &Path) -> f64 { p.prev.first().map_or(0.0, |b| Self::room(&self.paths[*b as usize])) }
    /// The pose of `path` with that applied.
    fn long_pose(&self, path: u32, next: u32, s: f64, l: f64, w: f64) -> Pose { let mut q = self.paths[path as usize].pose(s); let (y, t) = self.long(path, next, s, l, w); let (sn, c) = q.yaw.sin_cos(); q.x -= sn * y; q.y += c * y; q.yaw += t.atan(); q }
}
impl Net {
    /// The lane map: every lane with its borders, the ways through the junctions, the crossings and the places to stop, as lines with a point every 2 m or less. A border shared by two lanes comes once.
    pub fn lines(&self) -> Vec<Line> {
        use LineKind::*; let steps = |p: &Path| { let l = p.len; let n = (l / 2.0).ceil().max(1.0) as usize; (0..=n).map(move |k| l * k as f64 / n as f64) }; let off = |q: &Pose, y: f64| { let (s, c) = q.yaw.sin_cos(); [q.x - s * y, q.y + c * y, q.z + q.bank * y] };
        let cell = |x: f64, y: f64| ((x.rem_euclid(self.size) / 4.0) as i32, (y.rem_euclid(self.size) / 4.0) as i32); let round = (self.size / 4.0).ceil() as i32; let mut near: HashMap<(i32, i32), Vec<(u32, Pose, f64)>> = HashMap::new(); let mut out = vec![];
        for (i, p) in self.paths.iter().enumerate().filter(|(_, p)| p.junction.is_none()) { for s in steps(p) { let q = p.pose(s); near.entry(cell(q.x, q.y)).or_default().push((i as u32, q, p.width)) } }
        // The lane whose border lies at `e`, seen from lane `i`, and whether it goes the same way.
        let other = |i: u32, e: [f64; 3], yaw: f64, side: f64| { let c = cell(e[0], e[1]); let mut best: Option<(f64, u32, bool)> = None; for dy in -1..=1 { for dx in -1..=1 { for (j, q, w) in near.get(&((c.0 + dx).rem_euclid(round), (c.1 + dy).rem_euclid(round))).into_iter().flatten() { if *j == i || (q.z - e[2]).abs() > 2.0 { continue }
            let (x, y) = (wrap(e[0] - q.x, self.size), wrap(e[1] - q.y, self.size)); let (s, k) = q.yaw.sin_cos(); let turn = (yaw - q.yaw).cos(); if (x * yaw.sin() - y * yaw.cos()) * side <= 0.0 { continue } let d = ((y * k - x * s).abs() - 0.5 * w).abs(); if turn.abs() > 0.9 && (x * k + y * s).abs() < 1.6 && d < 0.6 && best.is_none_or(|b| d < b.0) { best = Some((d, *j, turn > 0.0)) } } } } best };
        for (i, p) in self.paths.iter().enumerate() { let i = i as u32; let at: Vec<Pose> = steps(p).map(|s| p.pose(s)).collect(); out.push(Line { kind: if p.junction.is_some() { Way } else { Centre }, id: i, at: at.iter().map(|q| [q.x, q.y, q.z]).collect() }); if p.junction.is_some() { continue }
            for side in [0.5, -0.5] { let mut line: Option<Line> = None; for q in &at { let e = off(q, side * p.width); let (kind, mine) = match other(i, e, q.yaw, side) { None => (Edge, true), Some((_, j, same)) => (if same { Divider } else { Middle }, i < j) };
                if let Some(l) = &mut line { if l.kind == kind && mine { l.at.push(e); continue } if l.kind != kind { l.at.push(e) } out.push(line.take().unwrap()) } if mine { line = Some(Line { kind, id: i, at: vec![e] }) } } out.extend(line) }
            let joins = p.next.iter().map(|n| &self.paths[*n as usize]).any(|n| n.junction.is_some() && (n.light.is_some() || n.rule != Rule::Free)); if joins { let q = p.pose(p.stop); out.push(Line { kind: Stop, id: i, at: vec![off(&q, 0.5 * p.width), off(&q, -0.5 * p.width)] }) } }
        for (i, c) in self.crossings.iter().enumerate() { let w = &self.walks[c.walk as usize]; out.push(Line { kind: Crossing, id: i as u32, at: [c.kerb, w.len - c.kerb].map(|s| { let q = w.at(s, true); [q[0], q[1], q[2]] }).to_vec() }) }
        out.retain(|l| l.at.len() > 1); out
    }
}
impl Walk {
    fn new(p: Vec<[f64; 3]>) -> Walk { let mut at: Vec<[f64; 4]> = vec![]; for q in p { let s = at.last().map_or(0.0, |l| l[3] + (l[0] - q[0]).hypot(l[1] - q[1])); if at.last().is_none_or(|l| s > l[3] + 1e-6) { at.push([q[0], q[1], q[2], s]) } } Walk { len: at.last().unwrap()[3], at, ..Default::default() } }
    /// x, y, z and heading at `s`, for someone who walks towards the end or, if not `on`, towards the start.
    pub fn at(&self, s: f64, on: bool) -> [f64; 4] { let u = if on { s } else { self.len - s }.clamp(0.0, self.len); let i = self.at.partition_point(|a| a[3] <= u).clamp(1, self.at.len() - 1); let (a, b) = (&self.at[i - 1], &self.at[i]); let t = (u - a[3]) / (b[3] - a[3]); let m = |k: usize| a[k] + (b[k] - a[k]) * t; [m(0), m(1), m(2), (b[1] - a[1]).atan2(b[0] - a[0]) + if on { 0.0 } else { PI }] }
}

impl Net {
    /// 0 green, 1 yellow, 2 red, and the seconds since that phase last turned green.
    pub fn signal(&self, j: u32, phase: u8, time: f64) -> (u8, f64) { let q = &self.junctions[j as usize]; let n = q.phases as f64; let t = (time + q.offset + (n - phase as f64) * PHASE).rem_euclid(n * PHASE); (if t < GREEN { 0 } else if t < GREEN + YELLOW { 1 } else { 2 }, t) }
    /// Seconds until it turns green.
    pub fn until_green(&self, j: u32, phase: u8, time: f64) -> f64 { self.junctions[j as usize].phases as f64 * PHASE - self.signal(j, phase, time).1 }
    pub fn light(&self, way: u32, time: f64) -> Option<u8> { let p = &self.paths[way as usize]; Some(self.signal(p.junction?, p.light?, time).0) }
    pub fn cell(&self, x: f64, y: f64) -> (i32, i32) { ((x.rem_euclid(self.size) / CELL) as i32, (y.rem_euclid(self.size) / CELL) as i32) }
    pub fn cell_at(&self, c: (i32, i32)) -> usize { let n = self.side as i32 * 2; (c.1.rem_euclid(n) * n + c.0.rem_euclid(n)) as usize }
    pub fn posts_near(&self, x: f64, y: f64) -> &[u32] { &self.near_posts[self.cell_at(self.cell(x, y))] }
    /// Height of the ground, and whether it is road. None: neither road nor pavement.
    pub fn ground(&self, x: f64, y: f64) -> Option<(f64, bool)> {
        let (x, y) = (x.rem_euclid(self.size), y.rem_euclid(self.size)); if self.grid { let on = |a: f64| a.rem_euclid(TILE) <= ROAD + 0.05; let r = on(x) || on(y); return Some((if r { 0.0 } else { 0.15 }, r)) } // lawns 0.12: see `top`
        let (mut z, mut n, mut road) = (0.0, 0.0, false); for i in self.quad_cells.get(&((x / 8.0) as i32, (y / 8.0) as i32)).into_iter().flatten() { let q = &self.quads[*i as usize]; if let Some(h) = q.height(x, y) { if q.road && !road { (z, n, road) = (0.0, 0.0, true) } if q.road == road { z += h; n += 1.0 } } } (n > 0.0).then(|| (z / n, road))
    }
    /// Like `ground`, where roads lie over each other: the one near the height `z`.
    pub fn floor(&self, x: f64, y: f64, z: f64) -> Option<(f64, bool)> { if self.grid { return self.ground(x, y) }
        let (x, y) = (x.rem_euclid(self.size), y.rem_euclid(self.size)); let (mut h, mut n, mut road) = (0.0, 0.0, false); for q in self.quads_at(x, y) { if let Some(v) = q.height(x, y).filter(|v| (v - z).abs() < 2.0) { if q.road && !road { (h, n, road) = (0.0, 0.0, true) } if q.road == road { h += v; n += 1.0 } } } (n > 0.0).then(|| (h / n, road)) }
    /// What a wheel at the height `z` rolls on.
    pub fn surface(&self, x: f64, y: f64, z: f64) -> Surface { if self.grid { return Surface::Paved } let (mut road, mut dirt, mut any) = (false, false, false); for q in self.quads_at(x, y) { if q.height(x, y).is_some_and(|v| (v - z).abs() < 2.0) { any = true; if q.road { dirt = if road { dirt && q.dirt } else { q.dirt }; road = true } } } if !any { Surface::Grass } else if dirt { Surface::Dirt } else { Surface::Paved } }
    pub fn quads_at(&self, x: f64, y: f64) -> impl Iterator<Item = &Quad> { self.quad_cells.get(&((x.rem_euclid(self.size) / 8.0) as i32, (y.rem_euclid(self.size) / 8.0) as i32)).into_iter().flatten().map(|i| &self.quads[*i as usize]) }
    /// Height of what a wheel at the height `z` would stand on.
    pub fn stand(&self, x: f64, y: f64, z: f64) -> Option<f64> { if self.grid { return self.top(x, y) } self.floor(x, y, z).map(|g| g.0).or_else(|| self.top(x, y)) }
    /// Height of whatever a wheel would stand on there.
    pub fn top(&self, x: f64, y: f64) -> Option<f64> {
        if self.grid { let deep = |a: f64| { let a = a.rem_euclid(TILE) - ROAD; a > 3.6 && a < TILE - ROAD - 3.6 }; if deep(x) && deep(y) { return Some(0.12) } let q = self.ground(x, y).unwrap(); let edge = |a: f64| { let a = a.rem_euclid(TILE) - ROAD; a < 0.2 || a > TILE - ROAD - 0.2 }; return Some(if !q.1 && (edge(x) || edge(y)) { 0.17 } else { q.0 }) } // kerb stones stand out a little
        self.ground(x, y).map(|g| g.0).or_else(|| self.land.as_ref().map(|l| l.top(x.rem_euclid(self.size), y.rem_euclid(self.size))))
    }
    pub fn slots(&self, wide: bool) -> usize { if self.posts.is_empty() { 0 } else { (if wide { 100 } else { 36 }).min(self.posts.len()) } }

    /// Fills in all that follows from the paths, ways, walks and crossings.
    fn finish(&mut self) {
        let n = self.paths.len(); for i in 0..n { for k in self.paths[i].next.clone() { self.paths[k as usize].prev.push(i as u32) } }
        for i in 0..n { if self.paths[i].junction.is_some() { let p = &self.paths[i]; let d = p.at[p.at.len() - 1].yaw - p.at[0].yaw; self.paths[i].turn = if d.abs() < 0.6 { 1 } else if d < 0.0 { 2 } else { 3 } } }
        // A lane that ends beside one that goes on: traffic merges there.
        for i in 0..n { let p = &self.paths[i]; self.paths[i].ends = p.junction.is_none() && p.next.is_empty() && p.beside.iter().any(|b| { let o = &self.paths[b.other as usize]; !o.next.is_empty() && b.to > p.len - 60.0 && b.to - b.from > 60.0 && o.len - b.at[1] > -1.0 }) }
        // Which paths can be driven on forever?
        let over = |p: &Path| p.ends.then(|| p.beside.iter().map(|b| b.other).collect::<Vec<_>>()).unwrap_or_default();
        for p in &mut self.paths { p.endless = true } loop { let dead: Vec<usize> = (0..n).filter(|i| self.paths[*i].endless && !self.paths[*i].next.iter().chain(&over(&self.paths[*i])).any(|k| self.paths[*k as usize].endless)).collect(); if dead.is_empty() { break } for i in dead { self.paths[i].endless = false } }
        for p in &mut self.paths { p.ahead = if p.endless { f64::INFINITY } else { p.len } } loop { let mut same = true; for i in 0..n { let p = &self.paths[i]; let a = p.next.iter().map(|k| p.len + self.paths[*k as usize].ahead).chain(p.beside.iter().filter(|_| p.ends).map(|b| b.to + self.paths[b.other as usize].ahead - b.at[1])).fold(p.len, f64::max); if a > p.ahead + 1e-6 { self.paths[i].ahead = a; same = false } } if same { break } }
        let long = |f: &dyn Fn(&Path) -> bool| self.paths.iter().filter(|p| p.junction.is_none() && f(p)).map(|p| p.len).sum::<f64>(); self.open = long(&|p| p.endless) < 0.5 * long(&|_| true);
        // Paths that begin on the same lane, and how long they stay together.
        for i in 0..n { let nx = self.paths[i].next.clone(); for a in &nx { for b in &nx { if a == b { continue } let (pa, pb) = (&self.paths[*a as usize], &self.paths[*b as usize]); let mut t = 0.0; while t < pa.len { let q = pa.pose(t); if pb.project(q.x, q.y, self.size, Some(t)).1.abs() > 2.7 { break } t += 0.5 } let t = t.min(pa.len); if !self.paths[*a as usize].twins.iter().any(|w| w.0 == *b) { self.paths[*a as usize].twins.push((*b, t)) } } } }
        // Ways through a junction on which vehicles could touch. All junctions of the grid are alike.
        for j in 0..self.junctions.len() { let ways = self.junctions[j].ways.clone(); let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]); for w in &ways { for f in [0.0, 0.5, 1.0] { let p = &self.paths[*w as usize]; let q = p.pose(p.len * f); lo = [lo[0].min(q.x), lo[1].min(q.y)]; hi = [hi[0].max(q.x), hi[1].max(q.y)] } } let q = &mut self.junctions[j]; if !ways.is_empty() { (q.x, q.y) = ((lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5); q.r = (hi[0] - lo[0]).hypot(hi[1] - lo[1]) * 0.5 }
        }
        // Every junction on its own, so on all processors.
        let count = if self.grid { self.junctions.len().min(1) } else { self.junctions.len() }; let next = std::sync::atomic::AtomicUsize::new(0); let this: &Net = self; let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).min(count.max(1));
        let mut all: Vec<(usize, Vec<(u32, Conflict)>)> = std::thread::scope(|s| { let t: Vec<_> = (0..threads).map(|_| s.spawn(|| { let mut v = vec![]; loop { let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if j >= count { break v } v.push((j, this.touching(&this.junctions[j].ways))) } })).collect(); t.into_iter().flat_map(|t| t.join().unwrap()).collect() }); all.sort_by_key(|a| a.0);
        for (a, c) in all.into_iter().flat_map(|a| a.1) { self.paths[a as usize].conflicts.push(c) }
        if self.grid { for j in 1..self.junctions.len() { let ways = self.junctions[j].ways.clone();
            let first = self.junctions[0].ways[0]; for (k, w) in ways.iter().enumerate() { let c = self.paths[(first + k as u32) as usize].conflicts.iter().map(|c| Conflict { other: c.other - first + ways[0], ..*c }).collect(); self.paths[*w as usize].conflicts = c } } }
        self.find_narrows();
        // Where paths cross the crossings.
        let mut boxes: HashMap<(i32, i32), Vec<(u32, u32)>> = HashMap::new(); for (i, p) in self.paths.iter().enumerate() { let n = (p.len / 4.0).ceil().max(1.0) as usize; for k in 0..n { let (a, b) = (p.pose(p.len * k as f64 / n as f64), p.pose(p.len * (k + 1) as f64 / n as f64)); let c = self.cell((a.x + b.x) * 0.5, (a.y + b.y) * 0.5); boxes.entry(c).or_default().push((i as u32, k as u32)) } }
        for c in 0..self.crossings.len() { let w = &self.walks[self.crossings[c].walk as usize]; let (a, b) = (w.at[0], w.at[w.at.len() - 1]); let (dx, dy) = (b[0] - a[0], b[1] - a[1]); let l = dx.hypot(dy); let mut hits: Vec<(u32, f64, f64)> = vec![]; let m = self.cell(a[0] + dx * 0.5, a[1] + dy * 0.5); let cells = self.side as i32 * 2;
            for cy in -1..=1 { for cx in -1..=1 { for (i, k) in boxes.get(&((m.0 + cx).rem_euclid(cells), (m.1 + cy).rem_euclid(cells))).into_iter().flatten() { let p = &self.paths[*i as usize]; let n = (p.len / 4.0).ceil().max(1.0); let (s0, s1) = (p.len * *k as f64 / n, p.len * (*k + 1) as f64 / n); let (u, v) = (p.pose(s0), p.pose(s1)); let (ex, ey) = (v.x - u.x, v.y - u.y); let (ox, oy) = (wrap(u.x - a[0], self.size), wrap(u.y - a[1], self.size)); let d = dx * ey - dy * ex; if d.abs() < 1e-6 { continue }
                let (t, r) = ((ox * ey - oy * ex) / d, (ox * dy - oy * dx) / d); if (0.0..=1.0).contains(&t) && (0.0..1.0).contains(&r) && (self.paths[*i as usize].pose(s0 + r * (s1 - s0)).z - a[2]).abs() < 2.0 { hits.push((*i, s0 + r * (s1 - s0), t * l)) } } } }
            hits.sort_by(|a, b| a.0.cmp(&b.0)); for (p, s, u) in &hits { self.paths[*p as usize].crossings.push((*s, c as u32, *u)) }
            // The light that stops the traffic: that of a way entered from one of these lanes.
            self.crossings[c].light = hits.iter().find_map(|(p, s, _)| { let q = &self.paths[*p as usize]; if q.junction.is_some() || *s < q.len - 25.0 { return None } q.next.iter().find_map(|w| { let w = &self.paths[*w as usize]; Some((w.junction?, w.light?)) }) }); self.crossings[c].hits = hits }
        for p in &mut self.paths { p.crossings.sort_by(|a, b| a.0.total_cmp(&b.0)) }
        self.nodes = vec![vec![]; self.walks.iter().flat_map(|w| w.ends).max().map_or(0, |m| m as usize + 1)]; for (i, w) in self.walks.iter().enumerate() { self.nodes[w.ends[0] as usize].push((i as u32, true)); self.nodes[w.ends[1] as usize].push((i as u32, false)) }
        for (i, q) in self.quads.iter().enumerate() { let f = |k: usize, m: fn(f64, f64) -> f64, e: f64| ((q.p.iter().map(|p| p[k]).reduce(m).unwrap() + e) / 8.0).floor() as i32; for y in f(1, f64::min, -0.01)..=f(1, f64::max, 0.01) { for x in f(0, f64::min, -0.01)..=f(0, f64::max, 0.01) { self.quad_cells.entry((x, y)).or_default().push(i as u32) } } }
    }

    /// Which of these ways vehicles could touch on, and where.
    fn touching(&self, ways: &[u32]) -> Vec<(u32, Conflict)> {
        let pts: Vec<Vec<(f64, [Pose; 2])>> = ways.iter().map(|w| { let p = &self.paths[*w as usize]; let before = p.prev.first().map(|k| &self.paths[*k as usize]); let after = p.next.first().map(|k| &self.paths[*k as usize]); let n = ((p.len + 2.0 * BEYOND) / 0.5).ceil() as usize; (0..=n).map(|i| { let s = -BEYOND + (p.len + 2.0 * BEYOND) * i as f64 / n as f64; (s, if s < 0.0 { before.map_or(p.pose(s), |b| b.pose((b.len + s).max(0.0))) } else if s > p.len { after.map_or(p.pose(s), |a| a.pose((s - p.len).min(a.len))) } else { p.pose(s) }) }).map(|(s, q): (f64, Pose)| { let (k, next, s2) = if s < 0.0 { let Some(b) = p.prev.first() else { return (s, [q; 2]) }; (*b, *w, (self.paths[*b as usize].len + s).max(0.0)) } else if s > p.len { let Some(a) = p.next.first() else { return (s, [q; 2]) }; (*a, NONE, (s - p.len).min(self.paths[*a as usize].len)) } else { (*w, NONE, s) }; (s, [q, self.long_pose(k, next, s2, LONG.0, LONG.1)]) }).collect() }).collect();
        let mut found = vec![]; for a in 0..ways.len() { for b in 0..ways.len() { if a == b || self.paths[ways[a] as usize].prev.iter().any(|p| self.paths[ways[b] as usize].prev.contains(p)) { continue } let none = [f32::MAX, f32::MIN, f32::MAX, f32::MIN]; let mut c = Conflict { other: ways[b], zone: [none; 4] };
            for (s, p) in &pts[a] { for (t, q) in &pts[b] { let (dx, dy) = (wrap(q[0].x - p[0].x, self.size), wrap(q[0].y - p[0].y, self.size)); let d = dx * dx + dy * dy; if d > 256.0 || (p[0].z - q[0].z).abs() > 3.0 { continue } for (k, z) in c.zone.iter_mut().enumerate() { let b = |k: usize, q: &Pose| Obb { x: q.x, y: q.y, z: q.z, yaw: q.yaw, hx: SIZES[k].0 * 0.5, hy: SIZES[k].1 * 0.5 }; if overlap(&b(k / 2, &p[k / 2]), &b(k % 2, &q[k % 2]), self.size) { *z = [z[0].min(*s as f32), z[1].max(*s as f32), z[2].min(*t as f32), z[3].max(*t as f32)] } } } }
            // Lanes that run side by side touch nowhere but where long vehicles swing out; keep what is real.
            if c.zone.iter().any(|z| z[0] <= z[1]) { found.push((ways[a], c)) } } }
        found
    }

    /// Tight bends outside junctions: where could a long vehicle touch one that comes towards it?
    fn find_narrows(&mut self) {
        if self.grid { return } const BODY: [(f64, f64); 2] = [(5.3, 2.1), (11.9, 2.65)]; let mut near: HashMap<(i32, i32), Vec<(u32, f64, [Obb; 2])>> = HashMap::new(); let cell = |x: f64| (x / 16.0).floor() as i32; let mut all = vec![];
        for (i, p) in self.paths.iter().enumerate() { if p.junction.is_some() || p.at.len() < 3 { continue } let n = p.len.ceil() as usize; for k in 0..=n { let s = p.len * k as f64 / n as f64; let q = p.pose(s); let (lo, hi) = (-7..=7).map(|d| p.pose(s + 2.0 * d as f64).yaw).fold((f64::MAX, f64::MIN), |r, y| (r.0.min(y), r.1.max(y))); if hi - lo < 0.05 { continue }
            let body = |k: usize| { let (l, w) = BODY[k]; let y = if k == 1 { p.lean(s, l, w) } else { 0.0 }; let (sn, c) = q.yaw.sin_cos(); Obb { x: q.x - sn * y, y: q.y + c * y, z: q.z, yaw: q.yaw, hx: 0.5 * l, hy: 0.5 * w } }; let b = [body(0), body(1)]; near.entry((cell(q.x), cell(q.y))).or_default().push((i as u32, s, b)); all.push((i as u32, s, b)) } }
        let none = [f32::MAX, f32::MIN, f32::MAX, f32::MIN]; let mut touch: Vec<(u32, u32, usize, f64, f64)> = vec![];
        for (i, s, a) in &all { let c = (cell(a[0].x), cell(a[0].y)); for dy in -1..=1 { for dx in -1..=1 { for (j, t, b) in near.get(&(c.0 + dx, c.1 + dy)).into_iter().flatten() { if i == j || (a[0].yaw - b[0].yaw).cos() > 0.0 { continue } for k in 1..4 { if overlap(&a[k / 2], &b[k % 2], self.size) { touch.push((*i, *j, k, *s, *t)) } } } } } }
        // Bends less than 25 m apart count as one: nobody can wait between them.
        touch.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.3.total_cmp(&b.3)).then(a.2.cmp(&b.2))); let mut last = (NONE, 0.0);
        for (i, j, k, s, t) in touch { let v = &mut self.paths[i as usize].narrows; if last.0 != i || v.last().is_none_or(|c| c.other != j) || s - last.1 > 25.0 { v.push(Conflict { other: j, zone: [none; 4] }) } last = (i, s); let z = &mut v.last_mut().unwrap().zone[k]; let (s, t) = (s as f32, t as f32); *z = [z[0].min(s - 1.0), z[1].max(s + 1.0), z[2].min(t - 1.0), z[3].max(t + 1.0)] }
    }

    /// Lists what is near each 64 m cell. Needs the stop lines.
    fn settle(&mut self) {
        let cells = self.side * 2; (self.places, self.strolls, self.near_posts) = (vec![vec![]; cells * cells], vec![vec![]; cells * cells], vec![vec![]; cells * cells]);
        for i in 0..self.paths.len() { let p = &self.paths[i]; if p.junction.is_some() || !p.endless && !self.open { continue } let mut s = 8.0; while s < p.stop - 12.0 { let q = p.pose(s); if p.crossings.iter().any(|c| (c.0 - s).abs() < 9.0) { s += 4.0; continue } let c = self.cell_at(self.cell(q.x, q.y)); self.places[c].push((i as u32, s)); s += 4.0 } }
        if self.places.iter().all(|c| c.is_empty()) { if let Some((i, p)) = self.paths.iter().enumerate().filter(|p| p.1.junction.is_none()).max_by(|a, b| a.1.len.total_cmp(&b.1.len)) { let q = p.pose(p.len * 0.3); let c = self.cell_at(self.cell(q.x, q.y)); self.places[c].push((i as u32, p.len * 0.3)) } } // very short roads
        for (i, w) in self.walks.iter().enumerate() { if w.crossing.is_some() { continue } let mut s = 0.5; while s < w.len { let q = w.at(s, true); let c = self.cell_at(self.cell(q[0], q[1])); self.strolls[c].push((i as u32, s)); s += 4.0 } }
        for c in 0..cells * cells { let (x, y) = (((c % cells) as f64 + 0.5) * CELL, ((c / cells) as f64 + 0.5) * CELL); let d = |i: &u32| { let p = &self.posts[*i as usize]; wrap(p.x - x, self.size).hypot(wrap(p.y - y, self.size)) }; let mut v: Vec<u32> = (0..self.posts.len() as u32).collect(); v.sort_by(|a, b| d(a).total_cmp(&d(b)).then(a.cmp(b))); v.truncate(100); self.near_posts[c] = v }
    }

    /// The repeating city of src/city.rs: junctions every 128 m, two lanes each way.
    pub fn grid(side: usize) -> Net {
        const LINK: f64 = TILE - ROAD; const HALF: f64 = ROAD / 2.0; let mut n = Net { side, size: side as f64 * TILE, grid: true, ..Default::default() }; let dirs = [(1i32, 0i32), (0, 1), (-1, 0), (0, -1)]; let m = |a: i32| a.rem_euclid(side as i32) as usize;
        let link = |i: usize, j: usize, d: usize, lane: usize| ((j * side + i) * 8 + d * 2 + lane) as u32; let off = |lane: usize| 1.75 + 3.5 * lane as f64; let ways: Vec<(usize, usize, usize)> = (0..4).flat_map(|d| [(d, 0, 1), (d, 0, 3), (d, 1, 1), (d, 1, 2)]).collect();
        let world = |i: usize, j: usize, d: usize, u: f64, v: f64| { let (dx, dy) = (dirs[d].0 as f64, dirs[d].1 as f64); [i as f64 * TILE + HALF + dx * u - dy * v, j as f64 * TILE + HALF + dy * u + dx * v, 0.0, 0.0] };
        for j in 0..side { for i in 0..side { for d in 0..4 { for lane in 0..2 { let mut p = Path::new(&[world(i, j, d, HALF, -off(lane)), world(i, j, d, HALF + LINK, -off(lane))], 3.5); p.stop = LINK - 5.2; p.beside = vec![Beside { other: link(i, j, d, 1 - lane), from: 0.0, to: LINK, at: [0.0, LINK], left: lane == 1 }]; let (a, b) = (m(i as i32 + dirs[d].0), m(j as i32 + dirs[d].1)); p.next = ways.iter().enumerate().filter(|(_, w)| w.0 == d && w.1 == lane).map(|(k, _)| (side * side * 8 + (b * side + a) * 16 + k) as u32).collect(); n.paths.push(p) } } } }
        for j in 0..side { for i in 0..side { for (d, lane, turn) in &ways { let o = off(*lane); let (pts, out): (Vec<[f64; 4]>, usize) = match turn { 1 => (vec![world(i, j, *d, -HALF, -o), world(i, j, *d, HALF, -o)], *d), t => { let (r, sg) = if *t == 2 { (HALF - o, -1.0) } else { (HALF + o, 1.0) }; ((0..=64).map(|k| { let a = Q * k as f64 / 64.0; world(i, j, *d, r * a.sin() - HALF, -o + sg * r * (1.0 - a.cos())) }).collect(), if *t == 2 { (d + 3) % 4 } else { (d + 1) % 4 }) } };
            let mut p = Path::new(&pts, 3.5); (p.junction, p.light, p.next) = (Some((j * side + i) as u32), Some((d & 1) as u8), vec![link(i, j, out, *lane)]); n.paths.push(p) }
            n.junctions.push(Junction { phases: 2, offset: ((i as u64 * 7919 + j as u64 * 104729) % 36) as f64, ways: (0..16).map(|k| (side * side * 8 + (j * side + i) * 16 + k) as u32).collect(), ..Default::default() });
            for d in 0..4 { let p = world(i, j, d, 10.2, -9.75); n.posts.push(Post { x: p[0], y: p[1], z: 0.13, yaw: d as f64 * Q, junction: (j * side + i) as u32, phase: (d & 1) as u8 }) } } }
        // Pavements: two tracks around every block. Corners count from the one nearest the origin, counter-clockwise.
        let node = |i: usize, j: usize, k: usize, t: usize| ((j * side + i) * 8 + k * 2 + t) as u32; let corner = |i: f64, j: f64, k: usize, t: usize| { let h = [1.7, 2.35][t]; let (lo, hi) = (ROAD + h, TILE - h); [i * TILE + if k == 0 || k == 3 { lo } else { hi }, j * TILE + if k < 2 { lo } else { hi }] };
        for j in 0..side { for i in 0..side { for t in 0..2 { let h = [1.7, 2.35][t]; let (fi, fj) = (i as f64, j as f64);
            for k in 0..4 { let (a, b) = (corner(fi, fj, k, t), corner(fi, fj, (k + 1) % 4, t)); let mut w = Walk::new(vec![[a[0], a[1], 0.15], [b[0], b[1], 0.15]]); w.ends = [node(i, j, k, t), node(i, j, (k + 1) % 4, t)]; n.walks.push(w) }
            for (k, di, dj, to) in [(1, 1, 0, 0), (2, 1, 0, 3), (3, 0, 1, 0), (2, 0, 1, 1)] { let (a, b) = (corner(fi, fj, k, t), corner(fi + di as f64, fj + dj as f64, to, t)); let c = [a, b]; n.crossing(c.map(|p| [p[0], p[1], 0.15]), [0.0, 0.0], h, [node(i, j, k, t), node(m(i as i32 + di), m(j as i32 + dj), to, t)]) } } } }
        n.finish(); n.settle(); n
    }
    /// A crossing from one pavement to another; `road`: height of the road at both kerbs.
    fn crossing(&mut self, e: [[f64; 3]; 2], road: [f64; 2], kerb: f64, ends: [u32; 2]) {
        let l = (e[1][0] - e[0][0]).hypot(e[1][1] - e[0][1]); let p = |s: f64, z: f64| [e[0][0] + (e[1][0] - e[0][0]) * s / l, e[0][1] + (e[1][1] - e[0][1]) * s / l, z];
        let mut w = Walk::new(vec![e[0], p(kerb - 0.12, e[0][2]), p(kerb + 0.13, road[0]), p(l - kerb - 0.13, road[1]), p(l - kerb + 0.12, e[1][2]), e[1]]); (w.ends, w.crossing) = (ends, Some(self.crossings.len() as u32)); self.crossings.push(Crossing { walk: self.walks.len() as u32, kerb, ..Default::default() }); self.walks.push(w)
    }
}
/// `Paved`: roads and pavements. `Dirt`: roads of gravel or soil. `Grass`: beside all of them.
#[derive(Clone, Copy, Debug, PartialEq, Default)] pub enum Surface { #[default] Paved, Dirt, Grass }
impl Surface { /// Share of the grip of asphalt, what it takes to roll as a share of the weight, and how rough it is: metres.
    pub fn feel(self) -> [f64; 3] { match self { Surface::Paved => [1.0, 0.012, 0.0012], Surface::Dirt => [0.7, 0.025, 0.008], Surface::Grass => [0.55, 0.06, 0.016] } } }
impl Quad {
    /// Height at (x, y), if inside or a few millimetres beside it: pieces of road meet with hairline gaps. Each quad is two triangles.
    pub fn height(&self, x: f64, y: f64) -> Option<f64> { for t in [[0, 1, 2], [0, 2, 3]] { let [a, b, c] = t.map(|k| self.p[k]); let d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]); if d.abs() < 1e-9 { continue } let u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / d; let v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / d; if u >= -1e-3 && v >= -1e-3 && u + v <= 1.0 + 1e-3 { return Some(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])) } } None }
}

// ---- from an OpenDRIVE map
/// Kerb height where the map gives pavements none.
pub const KERB: f64 = 0.15; const MARGIN: f64 = 288.0;
/// Height of lane `id`'s inner and outer edge above the road surface.
pub fn lift(r: &Road, k: usize, id: i32, s: f64) -> [f64; 2] { let l = r.lift(k, id, s); if l == [0.0; 2] && r.sections[k].lane(id).is_some_and(|l| l.walkable()) { [KERB; 2] } else { l } }
/// Is this a surface for wheels?
pub fn paved(kind: &str) -> bool { matches!(kind, "driving" | "entry" | "exit" | "onRamp" | "offRamp" | "connectingRamp" | "bidirectional" | "slipLane" | "shared" | "parking" | "shoulder" | "stop" | "biking" | "bus" | "taxi" | "HOV" | "special1" | "special2" | "special3" | "roadWorks") }
struct Raw { /** Width at each point. */ w: Vec<f64>, /** Metres left out at the start, and the length before that. */ cut: (f64, f64), road: usize, on: bool, p: Vec<[f64; 4]>, width: f64, limit: f64, next: Vec<usize>, prev: Vec<usize> }

impl Net {
    pub fn from_map(m: &Map) -> R<Net> {
        // Move the map so that it lies inside the repeating world, far enough from its next copy.
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]); for r in &m.roads { let n = (r.len / 5.0).ceil() as usize; for i in 0..=n { let p = r.line(r.len * i as f64 / n as f64); for k in 0..2 { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]) } } }
        let side = (((hi[0] - lo[0]).max(hi[1] - lo[1]) + 2.0 * MARGIN) / TILE).ceil() as usize; if side > 64 { return Err(format!("the map is {:.1} km wide; at most 7.6 km fit", (hi[0] - lo[0]).max(hi[1] - lo[1]) / 1e3).into()) }
        let size = side as f64 * TILE; let origin: [f64; 2] = std::array::from_fn(|k| ((size - hi[k] - lo[k]) * 0.5).round()); let mut n = Net { side, size, origin, ..Default::default() }; let shift = |p: [f64; 3]| [p[0] + origin[0], p[1] + origin[1], p[2]];
        // Every driving lane of every section, in its direction of travel.
        let mut raw: Vec<Raw> = vec![]; let mut index: HashMap<(usize, usize, i32), usize> = HashMap::new();
        for (ri, r) in m.roads.iter().enumerate() { for (k, q) in r.sections.iter().enumerate() { if q.end - q.s < 1e-3 { continue } for l in q.sides.iter().flatten().filter(|l| l.drivable()) { let on = (l.id < 0) != r.left_hand; let c = ((q.end - q.s) / 0.25).ceil().max(2.0) as usize; let mut wide = 0.0f64; let mut ws = vec![];
            let mut p: Vec<[f64; 4]> = (0..=c).map(|i| { let s = (q.s + (q.end - q.s) * i as f64 / c as f64).min(q.end - 1e-7); let (a, b) = (r.border(k, l.id, s), r.border(k, l.id - l.id.signum(), s)); wide = wide.max((a - b).abs()); ws.push((a - b).abs()); let e = shift(r.point(s, 0.5 * (a + b), 0.0)); let bank = r.height(s).2; [e[0], e[1], e[2], if on { bank } else { -bank }] }).collect(); if !on { p.reverse(); ws.reverse() } if wide < 1.9 { continue } // no room for a car anywhere
            let limit = l.speed.first().map(|v| v.1).filter(|v| *v > 0.0).or_else(|| r.speed.iter().rev().find(|v| v.0 <= q.s + 1e-6).map(|v| v.1).filter(|v| *v > 0.0)).unwrap_or(0.0); index.insert((ri, k, l.id), raw.len()); raw.push(Raw { w: ws, cut: (0.0, 0.0), road: ri, on, p, width: wide, limit, next: vec![], prev: vec![] }) } } }
        if raw.is_empty() { return Err("the map has no driving lanes".into()) }
        // Links between lanes. `end`: which end of each section touches.
        let mut joins: Vec<(usize, usize)> = vec![]; { let mut join = |a: (usize, usize, i32), aend: bool, b: (usize, usize, i32), bend: bool| if let (Some(i), Some(j)) = (index.get(&a), index.get(&b)) { let leaves = raw[*i].on == aend; let enters = raw[*j].on != bend; if leaves && enters { joins.push((*i, *j)) } else if !leaves && !enters { joins.push((*j, *i)) } };
            for (ri, r) in m.roads.iter().enumerate() { let last = r.sections.len() - 1; for (k, q) in r.sections.iter().enumerate() { for l in q.sides.iter().flatten() {
                if let Some(t) = l.succ { if k < last { join((ri, k, l.id), true, (ri, k + 1, t), false) } else if let Some(o) = r.succ.as_ref().filter(|o| !o.junction).and_then(|o| Some((*m.index.get(&o.id)?, o.at_end))) { join((ri, k, l.id), true, (o.0, if o.1 { m.roads[o.0].sections.len() - 1 } else { 0 }, t), o.1) } }
                if let Some(t) = l.pred { if k > 0 { join((ri, k, l.id), false, (ri, k - 1, t), true) } else if let Some(o) = r.pred.as_ref().filter(|o| !o.junction).and_then(|o| Some((*m.index.get(&o.id)?, o.at_end))) { join((ri, k, l.id), false, (o.0, if o.1 { m.roads[o.0].sections.len() - 1 } else { 0 }, t), o.1) } } } } }
            for j in &m.junctions { for c in &j.connections { let (Some(a), Some(b)) = (m.index.get(&c.from), m.index.get(&c.road)) else { continue }; let (ra, rb) = (&m.roads[*a], &m.roads[*b]); let touch = |l: &Option<crate::xodr::Link>| l.as_ref().is_some_and(|l| l.junction && l.id == j.id); let back = if c.at_end { &rb.succ } else { &rb.pred }; let aend = match (touch(&ra.pred), touch(&ra.succ)) { (true, true) => back.as_ref().is_some_and(|l| l.at_end), (_, s) => s };
                for (f, t) in &c.lanes { join((*a, if aend { ra.sections.len() - 1 } else { 0 }, *f), aend, (*b, if c.at_end { rb.sections.len() - 1 } else { 0 }, *t), c.at_end) } } } }
        // A road that says which road follows, but not which lanes: those that meet end to end.
        for (ri, r) in m.roads.iter().enumerate() { for (link, end) in [(&r.succ, true), (&r.pred, false)] { let Some(o) = link.as_ref().filter(|o| !o.junction) else { continue }; let Some(oi) = m.index.get(&o.id).copied() else { continue }; let (k, ok) = (if end { r.sections.len() - 1 } else { 0 }, if o.at_end { m.roads[oi].sections.len() - 1 } else { 0 });
            if r.sections[k].sides.iter().flatten().any(|l| if end { l.succ.is_some() } else { l.pred.is_some() }) { continue }
            for l in r.sections[k].sides.iter().flatten() { let Some(i) = index.get(&(ri, k, l.id)).copied() else { continue }; for t in m.roads[oi].sections[ok].sides.iter().flatten() { let Some(j) = index.get(&(oi, ok, t.id)).copied() else { continue };
                let (a, b) = if raw[i].on == end { (i, j) } else { (j, i) }; let (u, v) = (&raw[a].p, &raw[b].p); let n = u.len(); let dir = |p: [f64; 4], q: [f64; 4]| (q[1] - p[1]).atan2(q[0] - p[0]); let d = dir(u[n - 2], u[n - 1]) - dir(v[0], v[1]); if (u[n - 1][0] - v[0][0]).hypot(u[n - 1][1] - v[0][1]) < 0.3 && d.cos() > 0.98 { joins.push((a, b)) } } } } }
        joins.sort(); joins.dedup(); for (a, b) in joins { raw[a].next.push(b); raw[b].prev.push(a) }
        // Traffic keeps out of lanes in which two cars could not pass each other, and of ways through a junction that lead nowhere or start nowhere.
        let mut dead: Vec<bool> = raw.iter().map(|q| q.width < 2.0).collect(); if dead.iter().all(|d| *d) { dead.fill(false) } loop { let gone: Vec<usize> = (0..raw.len()).filter(|i| !dead[*i] && m.roads[raw[*i].road].junction.is_some() && (raw[*i].next.iter().all(|k| dead[*k]) || raw[*i].prev.iter().all(|k| dead[*k]))).collect(); if gone.is_empty() { break } for i in gone { dead[i] = true } } if dead.iter().all(|d| *d) { return Err("the lanes of the map are not linked to each other".into()) }
        for q in &mut raw { q.next.retain(|k| !dead[*k]); q.prev.retain(|k| !dead[*k]) }
        // A lane that grows out of nothing or tapers away is used only where a car has room.
        for q in &mut raw { let need = 2.8f64.min(q.width * 0.9); let n = q.p.len(); q.cut.1 = q.p.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum(); let thin: Vec<usize> = (0..n).filter(|i| q.w[*i] < need).collect(); let (a, b) = match (q.prev.is_empty(), q.next.is_empty()) { (false, false) => (0, n - 1), (true, false) => (thin.last().map_or(0, |i| i + 1), n - 1), (false, true) => (0, thin.first().map_or(n - 1, |i| i.saturating_sub(1))),
                _ => { let mut edge = vec![-1i64]; edge.extend(thin.iter().map(|i| *i as i64)); edge.push(n as i64); edge.windows(2).map(|w| ((w[0] + 1) as usize, (w[1] - 1).max(0) as usize)).max_by_key(|w| w.1 as i64 - w.0 as i64).unwrap() } }; let a = a.min(n - 2); let b = b.max(a + 1);
            q.cut.0 = q.p[..=a].windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum(); q.p.truncate(b + 1); q.p.drain(..a); }
        // Lanes that simply go on become one path.
        let jid: HashMap<&str, u32> = m.junctions.iter().enumerate().map(|(i, j)| (j.id.as_str(), i as u32)).collect(); let junction = |r: &Raw| m.roads[r.road].junction.as_deref().and_then(|j| jid.get(j)).copied(); let goes_on = |a: usize| -> Option<usize> { let b = *raw[a].next.first()?; (raw[a].next.len() == 1 && raw[b].prev.len() == 1 && junction(&raw[a]) == junction(&raw[b]) && (raw[a].limit == raw[b].limit || junction(&raw[a]).is_some())).then_some(b) };
        let mut place: Vec<Option<(u32, f64)>> = vec![None; raw.len()]; let mut chains: Vec<Vec<usize>> = vec![]; for pass in 0..2 { for a in 0..raw.len() { if dead[a] || place[a].is_some() || pass == 0 && raw[a].prev.iter().any(|p| goes_on(*p) == Some(a)) { continue } let mut c = vec![]; let mut x = Some(a); while let Some(i) = x { if place[i].is_some() { break } place[i] = Some((chains.len() as u32, 0.0)); c.push(i); x = goes_on(i) } chains.push(c) } }
        for (pi, c) in chains.iter().enumerate() { let mut p: Vec<[f64; 4]> = vec![]; let mut len = 0.0; let mut wide = 0.0f64; for i in c { place[*i] = Some((pi as u32, len)); let q = &raw[*i].p; len += q.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>(); p.extend(&q[(!p.is_empty()) as usize..]); wide = wide.max(raw[*i].width) }
            let mut o = Path::new(&p, wide); let l = raw[c[0]].limit; if l > 0.0 { o.limit = l } o.junction = junction(&raw[c[0]]); o.next = raw[*c.last().unwrap()].next.iter().map(|k| place[*k].map_or(NONE, |p| p.0)).collect(); n.paths.push(o) }
        for (pi, c) in chains.iter().enumerate() { n.paths[pi].next = raw[*c.last().unwrap()].next.iter().map(|k| place[*k].unwrap().0).collect() }
        for p in 0..n.paths.len() { if n.paths[p].junction.is_some() { let from = (0..n.paths.len()).find(|q| n.paths[*q].next.contains(&(p as u32))).map(|q| n.paths[q].limit); if let Some(v) = from { n.paths[p].limit = v } } }
        // Position along its path of a point on a lane, `s` in road coordinates.
        let along = |ri: usize, id: i32, s: f64| -> Option<(u32, f64)> { let r = &m.roads[ri]; let k = r.section(s.clamp(0.0, r.len - 1e-6)); let i = *index.get(&(ri, k, id))?; let (p, at) = place[i]?; let q = &r.sections[k]; let t = ((s - q.s) / (q.end - q.s)).clamp(0.0, 1.0); let (before, l) = raw[i].cut; Some((p, at + (l * if raw[i].on { t } else { 1.0 - t } - before).max(0.0))) };
        // Neighbouring lanes with a line between them that may be crossed from this side.
        let mut beside: Vec<(usize, Beside)> = vec![]; for (ri, r) in m.roads.iter().enumerate() { if r.junction.is_some() { continue } for q in &r.sections { for side in &q.sides { for l in side.iter().filter(|l| l.drivable()) { for d in [-1i32, 1] { let Some(o) = side.iter().find(|o| o.id.abs() == l.id.abs() + d && o.drivable()) else { continue };
            let inner = if d > 0 { l } else { o }; let mut cuts = vec![q.s, q.end]; cuts.extend(inner.marks.iter().map(|k| q.s + k.s).filter(|s| *s > q.s && *s < q.end)); cuts.sort_by(f64::total_cmp);
            for w in cuts.windows(2) { let kind = inner.marks.iter().rev().find(|k| q.s + k.s <= w[0] + 1e-6).map_or("none", |k| k.kind.as_str()); let mine = if d > 0 { kind.split(' ').next() } else { kind.split(' ').last() }; if matches!(mine, Some("solid" | "curb" | "grass" | "botts")) { continue }
                let on = (l.id < 0) != r.left_hand; let (s0, s1) = if on { (w[0], w[1] - 1e-6) } else { (w[1] - 1e-6, w[0]) }; let (Some(a), Some(b), Some(c), Some(e)) = (along(ri, l.id, s0), along(ri, l.id, s1), along(ri, o.id, s0), along(ri, o.id, s1)) else { continue }; if a.0 != b.0 || c.0 != e.0 || a.0 == c.0 || b.1 - a.1 < 1.0 { continue }
                beside.push((a.0 as usize, Beside { other: c.0, from: a.1, to: b.1, at: [c.1, e.1], left: (d < 0) != r.left_hand })) } } } } } }
        beside.sort_by(|a, b| (a.0, a.1.other).cmp(&(b.0, b.1.other)).then(a.1.from.total_cmp(&b.1.from))); for (p, b) in beside { if n.paths[p].junction.is_some() || n.paths[b.other as usize].junction.is_some() { continue } let v = &mut n.paths[p].beside; match v.last_mut() { Some(l) if l.other == b.other && b.from - l.to < 1.0 => { l.to = b.to; l.at[1] = b.at[1] } _ => v.push(b) } }
        // A lane that tapers away stops before the stretch beside it does.
        let len: Vec<f64> = n.paths.iter().map(|p| p.len).collect(); for (i, p) in n.paths.iter_mut().enumerate() { for b in &mut p.beside { if b.to > len[i] { b.at[1] -= (b.to - len[i]) * (b.at[1] - b.at[0]) / (b.to - b.from).max(1e-6); b.to = len[i] } let o = len[b.other as usize]; if b.at[1] > o { b.to -= (b.at[1] - o) * (b.to - b.from) / (b.at[1] - b.at[0]).max(1e-6); b.at[1] = o } } }
        n.junctions = m.junctions.iter().map(|_| Junction { phases: 1, ..Default::default() }).collect(); for (i, p) in n.paths.iter().enumerate() { if let Some(j) = p.junction { n.junctions[j as usize].ways.push(i as u32) } }
        let mut group: HashMap<&str, usize> = HashMap::new(); for (i, c) in m.controllers.iter().enumerate() { for s in &c.1 { group.insert(s, i); } }
        // Lights and signs: which ways do they rule? (way, signal, controller, heading of the traffic, post)
        struct Lamp { way: u32, group: Option<usize>, yaw: f64, post: Option<[f64; 4]> } let mut lamps: Vec<Lamp> = vec![];
        let mut stops: Vec<(u32, f64)> = vec![];
        for (ri, r) in m.roads.iter().enumerate() { for g in &r.signals { let rule = match g.kind.as_str() { "205" | "R1-2" => Rule::Yield, "206" | "R1-1" => Rule::Stop, _ => Rule::Free }; if !g.dynamic && rule == Rule::Free && !g.reference { continue }
            let dynamic = g.dynamic || g.reference && m.roads.iter().flat_map(|r| &r.signals).any(|q| q.dynamic && !q.reference && q.id == g.id); if !dynamic && rule == Rule::Free { continue }
            let k = r.section(g.s.clamp(0.0, r.len - 1e-6)); let mut post = (!g.reference).then(|| { let p = shift(r.point(g.s, g.t, 0.0)); let l = r.line(g.s)[2]; [p[0], p[1], p[2] + g.z, l + if g.facing < 0 { PI } else { 0.0 } + g.turn] });
            for l in r.sections[k].sides.iter().flatten().filter(|l| l.drivable()) { let on = (l.id < 0) != r.left_hand; if g.facing != 0 && (g.facing > 0) != on || !g.lanes.is_empty() && !g.lanes.iter().any(|v| (v[0]..=v[1]).contains(&l.id)) { continue } let Some((p, s)) = along(ri, l.id, g.s) else { continue };
                let q = &n.paths[p as usize]; let ways: Vec<u32> = if q.junction.is_some() { vec![p] } else { if q.len - s < 40.0 { stops.push((p, s)) } q.next.iter().copied().filter(|w| n.paths[*w as usize].junction.is_some()).collect() };
                for w in ways { if dynamic { let yaw = n.paths[w as usize].pose(0.0).yaw; lamps.push(Lamp { way: w, group: group.get(g.id.as_str()).copied(), yaw, post: post.take() }) } else { n.paths[w as usize].rule = rule } } } } }
        // One phase per controller, in the order the junction lists them; lights without one share a phase with the opposite direction.
        for j in 0..n.junctions.len() { let mine: Vec<usize> = (0..lamps.len()).filter(|i| n.paths[lamps[*i].way as usize].junction == Some(j as u32)).collect(); if mine.is_empty() { continue } let mut phases: Vec<(Option<usize>, f64)> = m.junctions[j].controllers.iter().filter_map(|c| m.controllers.iter().position(|k| k.0 == *c)).filter(|c| mine.iter().any(|i| lamps[*i].group == Some(*c))).map(|c| (Some(c), 0.0)).collect();
            for i in mine { let l = &lamps[i]; let axis = |a: f64, b: f64| ((a - b) * 2.0).cos() > 0.17; let f = phases.iter().position(|p| if l.group.is_some() { p.0 == l.group } else { p.0.is_none() && axis(p.1, l.yaw) }).unwrap_or_else(|| { phases.push((l.group, l.yaw)); phases.len() - 1 }) as u8; n.paths[l.way as usize].light = Some(f); if let Some(p) = l.post { n.posts.push(Post { x: p[0], y: p[1], z: p[2], yaw: p[3], junction: j as u32, phase: f }) } }
            let q = &mut n.junctions[j]; q.phases = phases.len().max(1) as u8; q.offset = ((j as u64 * 7919) % (q.phases as u64 * 18)) as f64 }
        for (h, l) in m.junctions.iter().flat_map(|j| &j.priority) { let (Some(_), Some(l)) = (m.index.get(h), m.index.get(l)) else { continue }; for (i, r) in raw.iter().enumerate() { if r.road == *l { if let Some((p, _)) = place[i] { let q = &mut n.paths[p as usize]; if q.junction.is_some() && q.rule == Rule::Free { q.rule = Rule::Yield } } } } }
        // Pavements, in two tracks, cut where crossings begin. Ends that meet are one node.
        let mut ends: Vec<[f64; 3]> = vec![]; let mut near: HashMap<(i64, i64), Vec<u32>> = HashMap::new(); let mut node = |p: [f64; 3]| -> u32 { let c = |v: f64| (v / 0.5).floor() as i64; for y in -1..=1 { for x in -1..=1 { for k in near.get(&(c(p[0]) + x, c(p[1]) + y)).into_iter().flatten() { let e = ends[*k as usize]; if (e[0] - p[0]).hypot(e[1] - p[1]) < 0.4 && (e[2] - p[2]).abs() < 1.0 { return *k } } } } ends.push(p); near.entry((c(p[0]), c(p[1]))).or_default().push(ends.len() as u32 - 1); ends.len() as u32 - 1 };
        let mut lanes: HashMap<(i32, i32), Vec<[f64; 4]>> = HashMap::new(); for p in n.paths.iter().filter(|p| p.junction.is_none()) { for i in 0..=(p.len as usize) { let q = p.pose(i as f64); lanes.entry(((q.x / 8.0) as i32, (q.y / 8.0) as i32)).or_default().push([q.x, q.y, q.z, 0.5 * p.width - 0.3]) } }
        let in_lane = |p: &[f64; 3]| { let c = ((p[0] / 8.0) as i32, (p[1] / 8.0) as i32); (-1..=1).any(|b| (-1..=1).any(|a| lanes.get(&(c.0 + a, c.1 + b)).is_some_and(|v| v.iter().any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) < q[3] && (q[2] - p[2]).abs() < 1.5)))) };
        let mut cross = vec![]; for r in &m.roads { let zebra: Vec<(f64, f64)> = r.objects.iter().filter(|o| o.kind == "crosswalk" && !o.outline.is_empty()).map(|o| { let v = |f: fn(f64, f64) -> f64| o.outline.iter().map(|p| p[0]).reduce(f).unwrap(); let (a, b) = (v(f64::min), v(f64::max)); ((a + b) * 0.5, (b - a) * 0.5) }).filter(|z| z.0 > 0.7 && z.0 < r.len - 0.7).collect();
            for side in 0..2 { for t in 0..2usize { let track = |s: f64| -> Option<[f64; 3]> { let k = r.section(s.clamp(0.0, r.len - 1e-6)); let s = s.min(r.sections[k].end - 1e-7); let l = r.sections[k].sides[side].iter().find(|l| l.walkable())?; let (a, b) = (r.border(k, l.id - l.id.signum(), s), r.border(k, l.id, s)); if (b - a).abs() < 0.8 { return None } let f = [0.35, 0.65][t]; let h = lift(r, k, l.id, s); Some(shift(r.point(s, a + (b - a) * f, h[0] + (h[1] - h[0]) * f))) };
                let mut cuts = vec![0.0, r.len]; cuts.extend(zebra.iter().map(|z| z.0 + [-0.5, 0.5][t])); cuts.sort_by(f64::total_cmp); for w in cuts.windows(2) { let c = ((w[1] - w[0]) / 1.0).ceil().max(1.0) as usize; let p: Option<Vec<[f64; 3]>> = (0..=c).map(|i| track(w[0] + (w[1] - w[0]) * i as f64 / c as f64)).collect(); if let Some(p) = p { if w[1] - w[0] < 0.05 { continue } for p in p.split(in_lane).filter(|p| p.len() > 1) { let (a, b) = (node(p[0]), node(p[p.len() - 1])); let mut q = Walk::new(p.to_vec()); q.ends = [a, b]; n.walks.push(q) } } } } }
            for (z, _) in zebra { for t in 0..2usize { let s = z + [-0.5, 0.5][t]; let k = r.section(s); let e: Vec<_> = (0..2).filter_map(|side| { let l = r.sections[k].sides[side].iter().find(|l| l.walkable())?; let (a, b) = (r.border(k, l.id - l.id.signum(), s), r.border(k, l.id, s)); let f = [0.35, 0.65][t]; let h = lift(r, k, l.id, s); Some((shift(r.point(s, a + (b - a) * f, h[0] + (h[1] - h[0]) * f)), ((b - a) * f).abs(), shift(r.point(s, a, 0.0))[2])) }).collect(); if let [a, b] = e[..] { cross.push((a, b, [node(a.0), node(b.0)])) } } } }
        for (a, b, e) in cross { n.crossing([a.0, b.0], [a.2, b.2], a.1.max(b.1), e) }
        // Ground to drive and walk on.
        for r in &m.roads { let v = stations(r, 2.0); for w in v.windows(2) { let k = r.section(0.5 * (w[0] + w[1])); let e = |s: f64| s.min(r.sections[k].end - 1e-7).max(r.sections[k].s); for l in r.sections[k].sides.iter().flatten() { let road = paved(&l.kind); if !road && !l.walkable() { continue } let c = |s: f64, id: i32, h: usize| shift(r.point(s, r.border(k, id, s), lift(r, k, l.id, s)[h])); let (a, b, i) = (e(w[0]), e(w[1]), l.id - l.id.signum()); n.quads.push(Quad { p: [c(a, i, 0), c(b, i, 0), c(b, l.id, 1), c(a, l.id, 1)], road, dirt: road && l.dirt, work: r.work(0.5 * (w[0] + w[1])) }) } } }
        for j in 0..n.junctions.len() { let r: Vec<&Road> = m.roads.iter().filter(|r| r.junction.as_deref() == Some(m.junctions[j].id.as_str())).collect(); let dirt = !r.is_empty() && r.iter().all(|r| r.sections.iter().any(|s| s.sides.iter().flatten().any(|l| l.dirt))); let (q, edge) = fill(&r, &shift); let work = r.first().and_then(|r| r.work(0.5 * r.len)); for q in q { n.quads.push(Quad { p: q, road: true, dirt, work }); n.fills.push((j as u32, q)) } n.rims.extend(edge.into_iter().map(|e| (j as u32, e))) }
        n.finish();
        // Stop before the sign, the crossing and the junction, whichever comes first.
        for i in 0..n.paths.len() { let p = &n.paths[i]; if p.junction.is_some() || !p.next.iter().any(|w| n.paths[*w as usize].junction.is_some()) { continue } let mut s = p.len - 0.4; for (q, at) in &stops { if *q == i as u32 { s = s.min(*at) } } for c in &p.crossings { if c.0 > p.len - 14.0 { s = s.min(c.0 - 2.4) } } n.paths[i].stop = s.max(1.0) }
        // Wait farther back where a turning vehicle would sweep over the front of whoever waits at the line.
        for i in 0..n.paths.len() { let p = &n.paths[i]; if p.junction.is_some() || !p.next.iter().any(|w| n.paths[*w as usize].junction.is_some()) { continue } let long = p.len > 30.0; let sweep = if long { 22.0 } else { BEYOND }; // on a short link nobody can wait farther back without blocking the junction behind
            let mut swept: Vec<Obb> = vec![]; let end = p.pose(p.len); for (qi, q) in n.paths.iter().enumerate().filter(|(_, q)| q.junction.is_some() && (long || !q.prev.contains(&(i as u32)))) { let far = |a: Pose| wrap(a.x - end.x, size).hypot(wrap(a.y - end.y, size)); if far(q.pose(0.5 * q.len)) > 0.5 * q.len + sweep + 20.0 { continue } let after = q.next.first().map(|k| &n.paths[*k as usize]); let mut s = if q.prev.contains(&(i as u32)) { q.len.max(12.0) } else { 0.0 }; /* those who left this very line may come back past it */ while s < q.len + sweep { let o = if s <= q.len { q.pose(s) } else if let Some(a) = after { a.pose((s - q.len).min(a.len)) } else { break }; s += 0.5;
                if far(o) < 30.0 && (o.z - end.z).abs() < 3.0 { let far = if s - 0.5 <= q.len { n.long_pose(qi as u32, NONE, s - 0.5, LONG.0, LONG.1) } else { o }; swept.extend([(o, SIZES[0]), (far, SIZES[1])].map(|(o, z)| Obb { x: o.x, y: o.y, z: o.z, yaw: o.yaw, hx: z.0 * 0.5, hy: z.1 * 0.5 + 0.1 })) } } }
            let clear = |stop: f64| { let q = p.pose((stop - 2.3).max(0.0)); let o = Obb { x: q.x, y: q.y, z: q.z, yaw: q.yaw, hx: 2.3, hy: 1.0 }; !swept.iter().any(|b| overlap(&o, b, size)) };
            if let Some(back) = (0..=if long { 36 } else { 16 }).map(|k| k as f64 * 0.5).find(|b| clear(p.stop - b)) { if back > 0.0 && p.stop - back > 6.0 { n.paths[i].stop -= back } } }
        n.settle();
        if n.paths.iter().all(|p| p.junction.is_some()) { return Err("every road of the map lies inside a junction".into()) } Ok(n)
    }
}
/// Covers what lies between the ways of one junction: gaps up to 5 m wide, and whatever is enclosed by road and pavement, except medians and islands. Squares of half a metre, a little lower than the lanes and reaching under them.
fn fill(roads: &[&Road], shift: &dyn Fn([f64; 3]) -> [f64; 3]) -> (Vec<[[f64; 3]; 4]>, Vec<[[f64; 3]; 2]>) {
    const S: f64 = 0.5; let mut quads: Vec<(Quad, bool)> = vec![]; let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for r in roads { for w in stations(r, 2.0).windows(2) { let k = r.section(0.5 * (w[0] + w[1])); let e = |s: f64| s.min(r.sections[k].end - 1e-7).max(r.sections[k].s); for l in r.sections[k].sides.iter().flatten() { let road = paved(&l.kind); if !road && !l.walkable() && l.kind != "median" { continue } let c = |s: f64, id: i32| shift(r.point(s, r.border(k, id, s), 0.0)); let i = l.id - l.id.signum(); let p = [c(e(w[0]), i), c(e(w[1]), i), c(e(w[1]), l.id), c(e(w[0]), l.id)]; for q in p { for a in 0..2 { lo[a] = lo[a].min(q[a]); hi[a] = hi[a].max(q[a]) } } quads.push((Quad { p, road, dirt: false, work: None }, road)) } } }
    if quads.is_empty() { return Default::default() } let o = [(lo[0] / S).floor() * S - 4.0, (lo[1] / S).floor() * S - 4.0]; let (nx, ny) = (((hi[0] - o[0] + 4.0) / S) as usize + 1, ((hi[1] - o[1] + 4.0) / S) as usize + 1); if nx * ny > 4_000_000 { return Default::default() }
    // What covers the middle of each square: 0 nothing, 1 road, 2 pavement; and how high.
    let mut on = vec![0u8; nx * ny]; let mut z = vec![0f64; nx * ny]; for (q, road) in &quads { let b = |a: usize, f: fn(f64, f64) -> f64| q.p.iter().map(|p| p[a]).reduce(f).unwrap(); let r = |v: f64, a: usize| ((v - o[a]) / S).max(0.0) as usize; for y in r(b(1, f64::min), 1)..=r(b(1, f64::max), 1).min(ny - 1) { for x in r(b(0, f64::min), 0)..=r(b(0, f64::max), 0).min(nx - 1) { let i = y * nx + x; if on[i] == 1 { continue } if let Some(h) = q.height(o[0] + (x as f64 + 0.5) * S, o[1] + (y as f64 + 0.5) * S) { on[i] = if *road { 1 } else { 2 }; z[i] = h } } } }
    let near = |on: &dyn Fn(usize) -> bool, r: f64| -> Vec<bool> { let k = (r / S) as i32; let disc: Vec<(i32, i32)> = (-k..=k).flat_map(|y| (-k..=k).map(move |x| (x, y))).filter(|d| d.0 * d.0 + d.1 * d.1 <= k * k).collect(); let mut v = vec![false; nx * ny]; for y in 0..ny as i32 { for x in 0..nx as i32 { if on(y as usize * nx + x as usize) { for d in &disc { let (a, b) = (x + d.0, y + d.1); if a >= 0 && b >= 0 && a < nx as i32 && b < ny as i32 { v[b as usize * nx + a as usize] = true } } } } } v };
    let wide = near(&|i| on[i] != 0, 2.5); let far = near(&|i| !wide[i], 2.5); let mut outside = vec![false; nx * ny]; let mut todo = vec![0usize]; outside[0] = true; while let Some(i) = todo.pop() { let (x, y) = (i % nx, i / nx); let mut go = |k: usize| if !outside[k] && on[k] == 0 { outside[k] = true; todo.push(k) }; if x > 0 { go(i - 1) } if x + 1 < nx { go(i + 1) } if y > 0 { go(i - nx) } if y + 1 < ny { go(i + nx) } }
    let gap: Vec<bool> = (0..nx * ny).map(|i| on[i] == 0 && (!far[i] || !outside[i])).collect(); let take = { let g = near(&|i| gap[i], S); (0..nx * ny).map(|i| gap[i] || g[i] && on[i] == 1).collect::<Vec<bool>>() };
    // The edge towards open land is a smooth line: where half of what lies within 1.5 m is covered.
    let edge = near(&|i| gap[i], 1.0); let maybe: Vec<bool> = (0..nx * ny).map(|i| on[i] == 0 && edge[i]).collect(); let mut part = vec![1f64; (nx + 1) * (ny + 1)]; let mut done = vec![false; part.len()];
    for i in (0..nx * ny).filter(|i| maybe[*i]) { for k in [0, 1, nx + 1, nx + 2] { let k = i / nx * (nx + 1) + i % nx + k; if std::mem::replace(&mut done[k], true) { continue } let (x, y) = ((k % (nx + 1)) as i32, (k / (nx + 1)) as i32); let mut n = (0, 0); for b in -3..3i32 { for a in -3..3i32 { if (a as f64 + 0.5).hypot(b as f64 + 0.5) > 3.0 { continue } n.1 += 1; let (a, b) = (x + a, y + b); if a >= 0 && b >= 0 && a < nx as i32 && b < ny as i32 { let i = b as usize * nx + a as usize; n.0 += (on[i] != 0 || gap[i]) as i32 } } } part[k] = n.0 as f64 / n.1 as f64 } }
    let take: Vec<bool> = (0..nx * ny).map(|i| take[i] && on[i] == 1 || maybe[i]).collect();
    // Heights at the corners: the mean of the lanes nearby, spreading into the gaps.
    let mut h: Vec<Option<f64>> = vec![None; (nx + 1) * (ny + 1)]; for y in 0..=ny { for x in 0..=nx { let mut s = (0.0, 0.0); for (a, b) in [(0, 0), (1, 0), (0, 1), (1, 1)] { if x >= a && y >= b && x - a < nx && y - b < ny && on[(y - b) * nx + x - a] == 1 { s = (s.0 + z[(y - b) * nx + x - a], s.1 + 1.0) } } if s.1 > 0.0 { h[y * (nx + 1) + x] = Some(s.0 / s.1) } } }
    let wanted: Vec<usize> = (0..nx * ny).filter(|i| take[*i]).flat_map(|i| { let k = i / nx * (nx + 1) + i % nx; [k, k + 1, k + nx + 1, k + nx + 2] }).collect(); for _ in 0..200 { let mut new = vec![]; for k in &wanted { if h[*k].is_none() { let (x, y) = (k % (nx + 1), k / (nx + 1)); let mut s = (0.0, 0.0); for (a, b) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] { let (a, b) = (x as i32 + a, y as i32 + b); if a >= 0 && b >= 0 && a <= nx as i32 && b <= ny as i32 { if let Some(v) = h[b as usize * (nx + 1) + a as usize] { s = (s.0 + v, s.1 + 1.0) } } } if s.1 > 0.0 { new.push((*k, s.0 / s.1)) } } } if new.is_empty() { break } for (k, v) in new { h[k] = Some(v) } }
    let (mut out, mut rims) = (vec![], vec![]);
    for i in (0..nx * ny).filter(|i| take[*i]) { let (x, y) = (i % nx, i / nx); let c = |a: usize, b: usize| { let k = (y + b) * (nx + 1) + x + a; Some(([o[0] + (x + a) as f64 * S, o[1] + (y + b) as f64 * S, h[k]? - 0.008], part[k] - 0.5)) }; let (Some(a), Some(b), Some(d), Some(e)) = (c(0, 0), c(1, 0), c(1, 1), c(0, 1)) else { continue }; let c = [a, b, d, e];
        if on[i] == 1 || c.iter().all(|c| c.1 >= 0.0) { out.push(c.map(|c| c.0)); continue }
        let mut p: Vec<[f64; 3]> = vec![]; let mut cut = [None; 2]; for k in 0..4 { let (a, b) = (c[k], c[(k + 1) % 4]); if a.1 >= 0.0 { p.push(a.0) } if (a.1 >= 0.0) != (b.1 >= 0.0) { let f = a.1 / (a.1 - b.1); let q: [f64; 3] = std::array::from_fn(|k| a.0[k] + f * (b.0[k] - a.0[k])); p.push(q); cut[(b.1 >= 0.0) as usize] = Some(q) } }
        for k in (1..p.len().max(1) - 1).step_by(2) { out.push([p[0], p[k], p[k + 1], p[(k + 2).min(p.len() - 1)]]) } if let [Some(a), Some(b)] = cut { rims.push([a, b]) } }
    (out, rims)
}
/// Positions along a road for cross-sections: close enough that straight pieces between them stay within 1 cm of the curve, and wherever something begins.
pub fn stations(r: &Road, most: f64) -> Vec<f64> {
    let b = r.breaks(); let mut v = vec![b[0]]; for w in b.windows(2) { let mut s = w[0]; while s < w[1] - 1e-6 { let mut c: f64 = 1e-4; for i in 0..=4 { c = c.max(r.curvature((s + most * i as f64 / 4.0).min(w[1])).abs()) } let zz = ((r.height((s + most).min(r.len)).1 - r.height(s).1) / most).abs().max(1e-5); let d = most.min((8.0 * 0.01 / c).sqrt()).min((8.0 * 0.005 / zz).sqrt()).max(0.4); let left = w[1] - s; let n = (left / d).ceil().max(1.0); s = if n <= 1.0 { w[1] } else { s + left / n }; v.push(s) } } v.dedup_by(|a, b| (*a - *b).abs() < 1e-6); v
}

#[cfg(test)] pub mod tests {
    use super::*;
    pub fn hills() -> Net { Net::from_map(&crate::xodr::read(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/hills.xodr")).unwrap()).unwrap()).unwrap() }
    #[test] fn paths_join_and_project() { for n in [Net::grid(5), hills()] { let (mut far, mut turn, mut zz, mut proj) = (0f64, 0f64, 0f64, 0f64); for p in &n.paths { let a = p.pose(p.len); for k in &p.next { let b = n.paths[*k as usize].pose(0.0); far = far.max(wrap(a.x - b.x, n.size).hypot(wrap(a.y - b.y, n.size))); zz = zz.max((a.z - b.z).abs()); turn = turn.max(wrap(a.yaw - b.yaw, TAU).abs()) }
            for f in [0.1, 0.43, 0.9] { let s = p.len * f; let q = p.pose(s); let (t, lat) = p.project(q.x - 0.7 * q.yaw.sin(), q.y + 0.7 * q.yaw.cos(), n.size, Some(s + 3.0)); proj = proj.max((t - s).abs()).max((lat - 0.7).abs()) } }
        println!("{} paths, {} junctions, {} walks, {} crossings, {} posts, side {}; gaps {far:.4} m, height {zz:.4} m, heading {turn:.4}; projection off by {proj:.4} m; endless {}", n.paths.len(), n.junctions.len(), n.walks.len(), n.crossings.len(), n.posts.len(), n.side, n.paths.iter().filter(|p| p.endless).count()); assert!(far < 0.01 && zz < 0.01 && turn < 0.01 && proj < 0.01); assert!(n.paths.iter().all(|p| p.endless)); assert!(n.crossings.iter().all(|c| !c.hits.is_empty())) } }
    #[test] fn long_ones_swing_out_before_they_turn() { for n in [Net::grid(4), hills()] { let mut seen = 0; for (i, p) in n.paths.iter().enumerate() { let turn = p.at[p.at.len() - 1].yaw - p.at[0].yaw; if p.junction.is_none() || turn.abs() < 0.6 { continue } let b = p.prev[0]; let lane = &n.paths[b as usize]; if Net::room(lane) == 0.0 { continue } let (l, w) = LONG; let out = -turn.signum(); let mut last: Option<f64> = None; let mut most = 0f64;
        for k in -200..=(p.len * 10.0) as i32 { let s = k as f64 * 0.1; if lane.len + s < 0.0 { continue } let (y, t) = if s < 0.0 { n.long(b, i as u32, lane.len + s, l, w) } else { n.long(i as u32, NONE, s, l, w) }; if let Some(z) = last { assert!((y - z).abs() < 0.03, "a jump at {s}: {z} {y}") } last = Some(y); most = most.max(y * out);
            if lane.at.len() == 2 { for e in [-0.5, 0.5] { if s + e * l <= 0.0 { assert!((y + e * l * t).abs() + 0.5 * w <= 0.5 * lane.width + if s <= 0.0 { 0.02 } else { 0.2 }, "way {i}, {s}: over the edge of the lane, {y} {t}") } } } } assert!(last.unwrap().abs() < 0.01 && most > 0.1); seen += 1 } assert!(seen > 10) } }
    #[test] fn ways_and_lights() { for n in [Net::grid(4), hills()] { for p in &n.paths { if p.junction.is_some() { assert!(p.prev.len() == 1 && p.next.len() == 1 && p.turn > 0) } for c in &p.conflicts { let o = &n.paths[c.other as usize]; if c.zone[0][0] > c.zone[0][1] { continue } assert!(o.conflicts.iter().any(|d| n.paths[d.other as usize].at[0] == p.at[0])); if let (Some(a), Some(b)) = (p.light, o.light) { let far = (o.pose(0.0).yaw - p.pose(0.0).yaw).cos().abs() < 0.17; assert!(!far || a != b || p.next == o.next, "crossing directions share a green light") } } } let lit = n.crossings.iter().filter(|c| c.light.is_some()).count(); println!("{lit} of {} crossings have lights; turns {:?}; rules {:?}", n.crossings.len(), [1, 2, 3].map(|t| n.paths.iter().filter(|p| p.turn == t).count()), [Rule::Yield, Rule::Stop].map(|t| n.paths.iter().filter(|p| p.rule == t).count())) } }
    /// Under every lane there is ground at the lane's height.
    #[test] fn ground_is_under_the_lanes() { let n = hills(); let mut worst = 0f64; for p in &n.paths { let mut s = 0.3; while s < p.len { let q = p.pose(s); let g = n.ground(q.x, q.y).expect("a hole in the road"); assert!(g.1); worst = worst.max((g.0 - q.z).abs()); s += 0.7 } } println!("ground and lanes differ by {:.1} mm at most", worst * 1e3); assert!(worst < 0.03); assert!(n.ground(5.0, 5.0).is_none()) }
}
