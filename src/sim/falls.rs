//! People who are knocked over or stumble, and cyclists who come off.
use super::*; use crate::figures::spill::{drag, scrape, tip, Frame, LETS_GO};

/// Seconds until somebody lies on the ground, and how far over they are then, where the pack has no poses for it.
const DOWN: f64 = 0.6; pub(super) const FLAT: f64 = 1.53;
/// Somebody on the way down or on the ground: speed east and north, seconds since it began, to which side (1 left, -1 right), whether they are getting up, and the heading they turn to. `ride`: they came off the bicycle of this rider.
#[derive(Clone, Copy, Debug)] pub struct Fall { pub vel: [f64; 2], pub t: f64, pub side: f64, pub up: bool, pub yaw: f64, pub ride: Option<u8> }
/// Who rides a bicycle: the meshes of one turn of the cranks, the bicycle without its rider and with either pedal ahead, the number of the character, and how they come off to the left.
#[derive(Clone)] pub struct Rider { pub strokes: Vec<u32>, pub alone: [u32; 2], pub who: u8, pub spill: Vec<(u32, Frame)> }
/// Metres ridden during one turn of the cranks.
const GEAR: f64 = 5.0;

pub(super) fn angle(t: f64, most: f64) -> f64 { let k = (t / DOWN).clamp(0.0, 1.0); most * k * k }
/// Rolls an instance about its forward axis, positive to the left; `half`: half its width, on which it comes to lie.
pub(super) fn roll(i: &mut Instance, yaw: f64, a: f64, half: f64) {
    let ((sy, cy), (s, c)) = (yaw.sin_cos(), a.sin_cos()); let (f, l, u) = ([cy, sy, 0.0], [-sy * c, cy * c, -s], [-sy * s, cy * s, c]); for r in 0..3 { (i.rows[r][0], i.rows[r][1], i.rows[r][2]) = (f[r] as f32, l[r] as f32, u[r] as f32) } i.rows[2][3] += (half * s.abs()) as f32
}
/// Turns an instance with the trunk of somebody who came off.
pub(super) fn lay(i: &mut Instance, yaw: f64, g: &Frame) { let (s, c) = yaw.sin_cos(); let (s, c) = (s as f32, c as f32); for k in 0..3 { (i.rows[0][k], i.rows[1][k], i.rows[2][k]) = (c * g.r[0][k] - s * g.r[1][k], s * g.r[0][k] + c * g.r[1][k], g.r[2][k]) } i.rows[0][3] += c * g.at[0] - s * g.at[1]; i.rows[1][3] += s * g.at[0] + c * g.at[1]; i.rows[2][3] += g.at[2] }
impl Ped {
    /// Starts to fall at `at`, thrown with `vel`.
    pub(super) fn falls(&mut self, at: [f64; 4], vel: [f64; 2], side: f64, yaw: f64) {
        self.free = Some(Stroll { from: [at[0], at[1], at[2]], to: [at[0], at[1], at[2]], yaw: at[3] }); (self.s, self.v, self.wait) = (0.0, 0.0, None); let (t, ride) = self.fall.map_or((0.0, None), |f| (f.t, f.ride)); self.fall = Some(Fall { vel, t, side: if ride.is_some() { self.fall.unwrap().side } else { side }, up: false, yaw, ride })
    }
    /// Which way the body points from the feet, seen from above, and how much of its height lies along the ground.
    fn lies(&self, yaw: f64) -> ([f64; 2], f64) { self.fall.map_or(([0.0; 2], 0.0), |f| ([-yaw.sin() * f.side, yaw.cos() * f.side], angle(f.t, FLAT).sin())) }
}
/// Whether an instance is as its mesh was made: who falls to the right is a mirror image.
pub fn left(m: &[[f32; 4]; 3]) -> bool { (0..3).map(|i| m[0][i] * (m[1][(i + 1) % 3] * m[2][(i + 2) % 3] - m[1][(i + 2) % 3] * m[2][(i + 1) % 3])).sum::<f32>() > 0.0 }
impl Town {
    /// If this is a mesh of somebody who falls: where the trunk is when that fall begins.
    pub fn first(&self, mesh: u32) -> Option<&Frame> { let v = &self.cast.falls; let i = v.partition_point(|f| f.last().is_some_and(|m| m.0 < mesh)); if let Some(f) = v.get(i).filter(|f| f.first().is_some_and(|m| m.0 <= mesh)) { return Some(&f[0].1) } self.cast.riders.iter().find(|r| r.spill.iter().any(|m| m.0 == mesh)).map(|r| &r.spill[0].1) }
    /// The frames of a fall.
    fn frames(&self, p: &Ped) -> Option<&[(u32, Frame)]> { let v = match p.fall?.ride { Some(r) => &self.cast.riders.get(r as usize)?.spill, None => self.cast.falls.get(p.who as usize)? }; if v.is_empty() { None } else { Some(v) } }
    /// Somebody who falls: the mesh and where their trunk is now, between two frames; mirrored for a fall to the right.
    pub(super) fn spilt(&self, p: &Ped) -> Option<(u32, Frame)> {
        let f = p.fall?; let v = self.frames(p)?; let last = v.len() - 1; let i = v.partition_point(|q| q.1.t <= f.t).saturating_sub(1); let (a, b) = (&v[i].1, &v[(i + 1).min(last)].1); let k = if b.t > a.t { ((f.t - a.t) / (b.t - a.t)).clamp(0.0, 1.0) as f32 } else { 0.0 };
        let mix = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| a[i] + (b[i] - a[i]) * k) }; let mut r: [[f32; 3]; 3] = std::array::from_fn(|i| mix(a.r[i], b.r[i])); let unit = |v: [f32; 3]| { let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(); v.map(|x| x / l) };
        let x = unit([r[0][0], r[1][0], r[2][0]]); let y = [r[0][1], r[1][1], r[2][1]]; let d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; let y = unit([y[0] - d * x[0], y[1] - d * x[1], y[2] - d * x[2]]); let z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]; for i in 0..3 { r[i] = [x[i], y[i], z[i]] }
        let mut g = Frame { t: f.t, at: mix(a.at, b.at), r, lo: mix(a.lo, b.lo), hi: mix(a.hi, b.hi) }; if f.side < 0.0 { g.r[1] = g.r[1].map(|v| -v); g.at[1] = -g.at[1]; (g.lo[1], g.hi[1]) = (-g.hi[1], -g.lo[1]) }
        Some((v[if k > 0.5 { (i + 1).min(last) } else { i }].0, g))
    }
    pub(super) fn tall(&self, p: &Ped) -> f64 { self.cast.size[p.who as usize][2] as f64 }
    /// The middle of a body on the ground and its size: ahead, sideways, up.
    pub(super) fn body(&self, p: &Ped) -> ([f64; 4], [f64; 3]) {
        let q = self.ped_at(p); let e = self.cast.size[p.who as usize].map(|v| v as f64); let Some(f) = p.fall else { return (q, e) }; if let Some((_, g)) = self.spilt(p) { let (s, c) = q[3].sin_cos(); let m = |i: usize| 0.5 * (g.lo[i] + g.hi[i]) as f64; return ([q[0] + m(0) * c - m(1) * s, q[1] + m(0) * s + m(1) * c, q[2], q[3]], std::array::from_fn(|i| (g.hi[i] - g.lo[i]) as f64)) } let (d, k) = p.lies(q[3]); let c = angle(f.t, FLAT).cos(); 
        ([q[0] + 0.5 * e[2] * k * d[0], q[1] + 0.5 * e[2] * k * d[1], q[2], q[3]], [e[0], e[2] * k + e[1] * c, e[2] * c + e[1] * k])
    }
    /// Whether a car touches somebody, on their feet or lying.
    pub(super) fn touches(&self, o: &Obb, p: &Ped) -> bool {
        if p.hidden { return false } let q = self.ped_at(p); if (q[2] - o.z).abs() >= 3.0 { return false } let (sn, c) = o.yaw.sin_cos(); if self.spilt(p).is_some() { let (b, e) = self.body(p); let (s2, c2) = q[3].sin_cos(); return (-1..=1).any(|i| { let l = 0.35 * e[1] * i as f64; let (dx, dy) = (wrap(b[0] - s2 * l - o.x, self.size), wrap(b[1] + c2 * l - o.y, self.size)); (dx * c + dy * sn).abs() < o.hx + 0.22 && (dy * c - dx * sn).abs() < o.hy + 0.22 }) } let (d, k) = p.lies(q[3]); let h = self.tall(p) * k; let n = if h > 0.3 { 3 } else { 1 };
        (0..n).any(|i| { let a = h * i as f64 * 0.45; let (dx, dy) = (wrap(q[0] + a * d[0] - o.x, self.size), wrap(q[1] + a * d[1] - o.y, self.size)); (dx * c + dy * sn).abs() < o.hx + 0.22 && (dy * c - dx * sn).abs() < o.hy + 0.22 })
    }
    /// One step of somebody who falls, lies or gets up. They slide on the road.
    pub(super) fn tumble(&self, w: &World, p: &mut Ped, dt: f64) {
        let end = |p: &Ped| self.frames(p).map(|v| v[v.len() - 1].1.t); let made = end(p); let before = if p.fall.is_some_and(|f| f.up && f.ride.is_some()) { self.spilt(p) } else { None };
        if let (Some((_, a)), Some(f)) = (before, &mut p.fall) { // who came off a bicycle gets up like everybody else, from where they lie
            f.ride = None; f.t = 9.0; if let (Some((_, b)), Some(at)) = (self.spilt(p), &mut p.free) { let (s, c) = at.yaw.sin_cos(); let d = [(a.at[0] - b.at[0]) as f64, (a.at[1] - b.at[1]) as f64]; at.from[0] += c * d[0] - s * d[1]; at.from[1] += s * d[0] + c * d[1] } }
        let whole = end(p); let (Some(f), Some(at)) = (&mut p.fall, &mut p.free) else { return }; if f.up { f.ride = None; f.t = match whole { Some(l) => f.t.min(l) - dt * if f.t > 1.0 { 1.4 } else { 0.7 }, None => f.t.min(DOWN) - 0.35 * dt }; if f.t <= 0.0 { p.fall = None } return }
        f.t = (f.t + dt).min(if made.is_some() { 9.0 } else { DOWN }); let v = f.vel[0].hypot(f.vel[1]); let (x, y) = (at.from[0] + f.vel[0] * dt, at.from[1] + f.vel[1] * dt); let z = self.net.stand(x, y, at.from[2]).filter(|z| (z - at.from[2]).abs() < 1.0).unwrap_or(at.from[2]);
        // Whoever is thrown against a wall stops there.
        let stuck = self.tiles[tile(x.rem_euclid(self.size), y.rem_euclid(self.size), self.side)].iter().any(|(o, _)| { let (sn, c) = o.yaw.sin_cos(); let (dx, dy) = (wrap(x - o.x, self.size), wrap(y - o.y, self.size)); (dx * c + dy * sn).abs() < o.hx + 0.2 && (dy * c - dx * sn).abs() < o.hy + 0.2 }); if stuck { f.vel = [0.0; 2] } else { at.from = [x, y, z] }
        at.yaw += wrap(f.yaw - at.yaw, TAU) * (dt / 0.12).min(1.0); let slow = 0.6 * if made.is_none() { 1.0 } else if f.ride.is_some() { drag(f.t) } else { scrape(f.t) } * self.grip(w, x.rem_euclid(self.size), y.rem_euclid(self.size)).max(0.15) * 9.81 * dt; let k = if v > slow { 1.0 - slow / v } else { 0.0 }; f.vel = f.vel.map(|a| a * k); at.to = at.from; p.v = v * k
    }
    /// Cars knock people over: the ego, and cars that take no notice of people or have lost control.
    pub(super) fn knocks(&self, w: &mut World) {
        let push = |g: &mut Ped, o: &Obb, vel: [f64; 2]| -> bool {
            let q = self.ped_at(g); let v = vel[0].hypot(vel[1]); let (dx, dy) = (wrap(q[0] - o.x, self.size), wrap(q[1] - o.y, self.size)); let now = g.fall.map_or([0.0; 2], |f| f.vel); let along = |a: [f64; 2]| (a[0] * vel[0] + a[1] * vel[1]) / v; if v < 0.8 || along(now) > 0.9 * v || dx * vel[0] + dy * vel[1] < -0.3 * v * o.hx { return false }
            // Thrown along with the car and a little to the side they were on; they fall over the side that is nearer.
            let (ux, uy) = (vel[0] / v, vel[1] / v); let out = 0.18 * v * (dy * ux - dx * uy).signum(); let to = [vel[0] * 1.02 - uy * out, vel[1] * 1.02 + ux * out]; let first = g.fall.is_none_or(|f| f.up); let (side, yaw) = if let (false, Some(f)) = (first, g.fall) { (f.side, f.yaw) } else { let a = to[1].atan2(to[0]); let (l, r) = (wrap(a - TAU / 4.0 - q[3], TAU), wrap(a + TAU / 4.0 - q[3], TAU)); if l.abs() <= r.abs() { (1.0, q[3] + l) } else { (-1.0, q[3] + r) } };
            g.falls(q, to, side, yaw); first };
        let mut peds = std::mem::take(&mut w.peds); let o = self.ego_obb(w); let vel = self.ego_vel(&w.ego);
        for p in &mut peds { if self.touches(&o, p) && push(p, &o, vel) { let k = tyres::MASS / (tyres::MASS + 75.0); let g = &mut w.ego; g.v *= k; if let Some(c) = &mut g.crash { c[0] *= k; c[1] *= k } } }
        for c in w.cars.iter().filter(|c| !c.hidden && (c.will.ignore[3] > 0.0 || c.free.is_some()) && c.v > 0.5 || c.drift.is_some()) { let o = self.car_obb(c); let vel = c.drift.map_or([c.v * o.yaw.cos(), c.v * o.yaw.sin()], |d| [d[0], d[1]]); for p in &mut peds { if self.touches(&o, p) { push(p, &o, vel); } } }
        w.peds = peds
    }
    /// Lays a bicycle down to one side, or to the other if something solid stands there and not here: its rider brakes no longer and slides.
    pub(super) fn topple(&self, c: &mut Car, side: f64) {
        let b = self.car_body(c); let (s, k) = b.o.yaw.sin_cos(); let full = |d: f64| [(1.0, 0.0), (1.8, 0.0), (1.4, 1.5), (1.4, 3.0)].iter().any(|(l, a)| { let (x, y) = (b.o.x + a * k - d * l * s, b.o.y + a * s + d * l * k); self.tiles[tile(x.rem_euclid(self.size), y.rem_euclid(self.size), self.side)].iter().any(|(o, _)| { let (sn, c) = o.yaw.sin_cos(); let (dx, dy) = (wrap(x - o.x, self.size), wrap(y - o.y, self.size)); (dx * c + dy * sn).abs() < o.hx + 0.1 && (dy * c - dx * sn).abs() < o.hy + 0.1 && (o.z - b.o.z).abs() < 3.0 }) }); let side = if full(side) && !full(-side) { -side } else { side }; self.knock(c, &b); c.tip = 1e-3 * side }
    /// Bicycles that were hit fall over, and their riders come off.
    pub(super) fn spills(&self, w: &mut World, dt: f64) {
        for i in 0..w.cars.len() {
            let Some(r) = self.kind(&w.cars[i]).bike else { continue }; let c = &mut w.cars[i]; if c.hidden || !c.wreck { continue } let p = c.free.unwrap_or_default(); let vel = c.drift.map_or([0.0; 2], |d| [d[0], d[1]]);
            if c.tip == 0.0 { let across = vel[1] * p.yaw.cos() - vel[0] * p.yaw.sin(); c.tip = 1e-3 * if across.abs() > 0.2 { across.signum() } else if c.seed & 1 == 0 { 1.0 } else { -1.0 } } c.tip += dt * c.tip.signum(); let side = c.tip.signum(); if c.alone || c.tip.abs() < LETS_GO { continue }
            // The rider needs a place among the people: one who is not there, or the farthest of those that nobody placed.
            let who = self.cast.riders[r as usize].who; let k = w.peds.iter().position(|p| p.hidden).or_else(|| if w.peds.len() < w.room { self.ped_slot(w, w.peds.len(), w.room).ok() } else { None }).or_else(|| (0..w.peds.len()).filter(|k| !w.peds[*k].pinned).max_by(|a, b| { let d = |k: usize| { let q = self.ped_at(&w.peds[k]); self.near(w, q[0], q[1]) }; d(*a).total_cmp(&d(*b)) })); let Some(k) = k else { continue };
            let c = &w.cars[i]; let look = c.sway.look(c.seed, &self.kind(c), 0); let t = c.tip.abs() - LETS_GO; w.cars[i].alone = true; if let Some(d) = &mut w.cars[i].drift { d[2] -= 0.7 * side } let q = &mut w.peds[k]; (q.who, q.pinned, q.hidden, q.walked, q.fall) = (who, true, false, 0.0, Some(Fall { vel, t, side, up: false, yaw: p.yaw, ride: Some(r) })); q.look = Some(look); q.falls([p.x, p.y, p.z, p.yaw], vel, side, p.yaw)
        }
    }
    /// The mesh a car shows: cyclists pedal while they do not brake.
    pub(super) fn mesh(&self, c: &Car) -> u32 { let k = self.kind(c); let Some(r) = k.bike.and_then(|r| self.cast.riders.get(r as usize)) else { return k.mesh }; if c.alone { r.alone[(c.tip < 0.0) as usize] } else { let n = r.strokes.len(); let k = (c.sway.rolled() / GEAR * n as f64) as usize % n; if c.tip == 0.0 { return r.strokes[k] } // the cranks come to the place where the rider lets go
        let far = (1 + n + n / 2 - k + if c.tip < 0.0 { n / 2 } else { 0 }) % n; let d = far as f64 - (n / 2) as f64; r.strokes[(k as f64 + n as f64 + d * (c.tip.abs() / (0.8 * LETS_GO)).min(1.0)).round() as usize % n] } }
    pub(super) fn tipped(&self, c: &Car) -> f64 { tip(c.tip.abs()) * c.tip.signum() }
}

#[cfg(test)] mod tests {
    use super::*; use super::super::{orders::op, tests::plain};
    #[test] fn who_is_hit_falls() {
        let mut s = plain(3); s.worlds[0].cars.clear(); let g = &s.worlds[0].ego; let (x, y, yaw) = (g.x, g.y, g.yaw); let at = |d: f64, l: f64| [x + d * yaw.cos() - l * yaw.sin(), y + d * yaw.sin() + l * yaw.cos()]; let (a, b) = (at(12.0, 0.3), at(12.0, 0.3)); let id = s.order(0, op::PERSON, 0, &[a[0], a[1], b[0], b[1], 0.0]).unwrap(); s.order(0, op::SPEED, 0, &[8.0]).unwrap();
        let mut hit = 0; for _ in 0..60 { s.step(Some(&[0.0, 0.0])); hit += (s.worlds[0].flags & HIT_PERSON != 0) as u32 } let n = s.n_cars; let p = s.worlds[0].peds[id - 1 - n].clone(); let q = s.town.ped_at(&p); let far = (wrap(q[0] - a[0], s.town.size) * yaw.cos()) + wrap(q[1] - a[1], s.town.size) * yaw.sin(); println!("hit for {hit} steps, thrown {far:.1} m, ego {:.1} m/s", s.worlds[0].ego.v);
        assert!(hit > 0 && p.fall.is_some_and(|f| f.t >= DOWN) && far > 2.0 && s.worlds[0].ego.v < 7.8); let mut out = vec![0.0; ACTOR * s.slots()]; s.actors(0, 0, &mut out); let r = &out[id * ACTOR..][..ACTOR]; assert!(r[12] < 0.8 && r[11] > 1.0 && r[15] as u32 & 16 != 0, "{r:?}");
        s.order(0, op::WALK, id, &[1.4, b[0] + 5.0, b[1]]).unwrap(); for _ in 0..80 { s.step(Some(&[-1.0, 0.0])) } let p = &s.worlds[0].peds[id - 1 - n]; assert!(p.fall.is_none() && p.v > 1.0, "gets up and walks on")
    }
}
