//! Changing lanes: past something that stands in the way, into the faster lane, and out of a lane that ends.
//! A car that changes belongs to its new lane at once and drifts over from the old one. Until it has left the old lane, whoever drives there sees it too.
use super::*;

/// What one driver does differently from the others.
#[derive(Clone, Copy, Debug, PartialEq)] pub struct Will {
    /** Never faster than this, m/s. 0: stop. */ pub cap: f64, /** Brakes this hard to get down to `cap`, m/s². */ pub brake: f64, /** Seconds and metres kept to the car ahead. */ pub gap: f64, pub room: f64, /** Metres to the left of the lane's centre. */ pub offset: f64,
    /** Chance to ignore, drawn anew on every lane: red lights, signs and priority, cars, people. */ pub ignore: [f64; 4], /** Changes lanes on its own. */ pub change: bool,
}
impl Default for Will { fn default() -> Will { Will { cap: f64::INFINITY, brake: BRAKE, gap: 1.15, room: 2.0, offset: 0.0, ignore: [0.0; 4], change: true } } }
/// On the way over from lane `from`, there at `s`. It began `y` metres to the left of the new lane and has driven `at` of `len` metres.
#[derive(Clone, Copy, Debug)] pub struct Swap { pub from: u32, pub s: f64, pub y: f64, pub at: f64, pub len: f64 }
impl Swap {
    /// Share of the way across after `u` of the length, and its slope. No jump in curvature at either end.
    fn curve(u: f64) -> (f64, f64) { let u = u.clamp(0.0, 1.0); (u * u * u * (10.0 - 15.0 * u + 6.0 * u * u), 30.0 * u * u * (1.0 - u) * (1.0 - u)) }
    /// Metres to the left of the new lane, and the change of that per metre.
    pub fn side(&self) -> (f64, f64) { let (a, b) = Swap::curve(self.at / self.len); (self.y * (1.0 - a), -self.y * b / self.len) }
    /// Metres still to drive until the centre is `far` metres from the old lane.
    pub fn until(&self, far: f64) -> f64 { let mut u = 0.0; while u < 1.0 && self.y.abs() * Swap::curve(u).0 < far { u += 0.02 } (u * self.len - self.at).max(0.0) }
    pub fn in_old_lane(&self) -> bool { self.side().0.abs() > 0.4 }
}
/// Wants to go to lane `to` and has shown it for `since` seconds. `must`: does not give up.
#[derive(Clone, Copy, Debug)] pub struct Ask { pub to: u32, pub left: bool, pub since: f64, pub must: bool }

/// Metres a change takes at walking pace.
pub(super) fn shortest(heavy: bool) -> f64 { if heavy { 17.0 } else { 10.5 } }
const SHOW: f64 = 1.0; const LOOK: f64 = 0.5;

/// Acceleration behind a leader `gap` metres ahead that is slower by `dv`.
pub(super) fn follow(c: &Car, heavy: bool, gap: f64, dv: f64, room: f64, v0: f64) -> f64 { let a = AMAX[heavy as usize]; let want = room + (c.v * c.will.gap + c.v * dv / (2.0 * (a * BRAKE).sqrt())).max(0.0); a * (1.0 - (c.v / v0).powi(4) - (want / gap.max(0.05)).powi(2)) }

/// Half the room somebody takes up across the road. People and bicycles may lie turned any way.
fn across(o: &Obb) -> f64 { if o.hx < 1.0 { o.hx.max(o.hy) } else { o.hy } }
impl Town {
    pub(super) fn placed(&self, path: u32, s: f64, side: f64, swap: &Option<Swap>) -> Pose {
        let mut p = self.path(path).pose(s); let (y, t) = swap.map_or((0.0, 0.0), |w| w.side()); let y = y + side; if y == 0.0 && t == 0.0 { return p }
        let (sn, c) = p.yaw.sin_cos(); p.x -= sn * y; p.y += c * y; p.z += p.bank * y; let a = t.atan(); let (sa, ca) = a.sin_cos(); (p.yaw, p.slope, p.bank) = (p.yaw + a, p.slope * ca + p.bank * sa, p.bank * ca - p.slope * sa); p
    }
    pub(super) fn car_pose(&self, c: &Car) -> Pose { c.free.unwrap_or_else(|| {
        let k = self.kind(c); let (y, t) = if k.heavy { self.net.long(c.path, c.next, c.s, k.l, k.w) } else { (0.0, 0.0) }; let mut p = self.placed(c.path, c.s, c.side + y, &c.swap); p.yaw += t.atan() + c.veer.atan(); p }) }
    /// Metres until `me` has to wait for somebody who comes the other way through a bend where there is no room for both. `off`: from the start of `path` to the start of the car's own.
    /// Whoever is in the bend, or too close to stop, goes first; then whoever is there sooner.
    pub(super) fn squeeze(&self, w: &World, me: u16, path: u32, off: f64, v0: f64) -> Option<f64> {
        let c = &w.cars[me as usize]; let heavy = self.kind(c).heavy as usize; let mut least: Option<f64> = None; let soon = |d: f64, v: f64| d < v * v / 5.0 + 0.5;
        for x in &self.path(path).narrows {
            let d = off + x.zone[heavy * 2][0].min(x.zone[heavy * 2 + 1][0]) as f64 - c.s; if d > c.v * c.v / 4.0 + 25.0 { continue }
            let blocks = |o: u16, s: f64| -> Option<f64> { let q = &w.cars[o as usize]; if o == me || q.stands() || c.still > 15.0 && q.v < 0.05 && me < o { return None } // two who wait for each other: one of them squeezes through
                let z = x.zone[heavy * 2 + self.kind(q).heavy as usize].map(|v| v as f64); if z[0] > z[1] || s > z[3] { return None }
                let (mine, theirs) = (off + z[0] - c.s, z[2] - s); if mine <= 0.0 { return None } let gap = Some(mine - 1.5); if theirs <= 0.0 { return gap } if theirs > 3.0 && q.v < 0.3 { return None }
                let (a, b) = (mine / c.v.max(3.0), theirs / q.v.max(3.0)); match (soon(mine, c.v), soon(theirs, q.v)) { (false, true) => return gap, (true, false) => return None, _ => {} }
                ((b, o) < (a, me) && b < (off + z[1] - c.s) / c.v.max(0.5 * v0).max(2.0) + 1.5).then_some(mine - 1.5) };
            let mut see = |g: Option<f64>| if let Some(g) = g { least = Some(least.map_or(g, |l| l.min(g))) };
            for o in self.on_path(w, x.other) { see(blocks(o.2, o.1)) }
            let q = self.path(x.other); if x.zone.iter().any(|z| z[0] <= z[1] && z[2] < 30.0) { for k in &q.prev { let len = self.path(*k).len; for o in self.on_path(w, *k) { let a = &w.cars[o.2 as usize]; if a.next == x.other && (a.go || self.path(*k).junction.is_some() || q.junction.is_none()) { see(blocks(o.2, o.1 - len)) } } } }
        }
        least
    }
    /// Would a car at `s` on `path` share a tight bend with one that comes the other way?
    pub(super) fn tight(&self, w: &World, path: u32, s: f64, kind: usize) -> bool {
        self.path(path).narrows.iter().any(|x| { let inside = |k: usize, t: f64| { let z = x.zone[self.cast.cars[kind].heavy as usize * 2 + self.cast.cars[k].heavy as usize].map(|v| v as f64); s >= z[0] - 12.0 && s <= z[1] && t >= z[2] - 12.0 && t <= z[3] }; w.cars.iter().any(|c| c.path == x.other && inside(c.kind as usize, c.s)) || w.ego.plan.front() == Some(&x.other) && inside(0, w.ego.s) })
    }
    /// How fast this driver would like to go on `path`.
    /// How fast somebody would like to go where so much is allowed. Cyclists keep to about 18 km/h.
    pub(super) fn brisk(&self, c: &Car, limit: f64) -> f64 { let v = limit * c.brisk; if self.kind(c).bike.is_some() { v.min(5.8 * c.brisk) } else { v } }
    fn wish(&self, c: &Car, path: u32) -> f64 { let p = self.path(path); self.brisk(c, p.limit).min(p.bend).min(c.will.cap).max(1.0) }
    /// Acceleration if nothing but the lane and its next car counted.
    fn pull(&self, w: &World, me: u16, path: u32, s: f64) -> f64 {
        let c = &w.cars[me as usize]; let k = self.kind(c); let v0 = self.wish(c, path); let (mut cur, mut from, mut off) = (path, s, 0.0); let half = 0.5 * k.l;
        for _ in 0..3 { let p = self.path(cur); if let Some(a) = self.ahead(w, cur, from, me) { let o = &w.cars[a.2 as usize]; return follow(c, k.heavy, off + a.0 - s - half, c.v - a.1, if o.stands() { 9.0 } else { c.will.room }, v0).max(-9.0) }
            off += p.len; if off - s > 90.0 || p.next.len() != 1 { break } (cur, from) = (p.next[0], -1.0) }
        AMAX[k.heavy as usize] * (1.0 - (c.v / v0).powi(4))
    }
    /// The next car behind `s` on `path`: (car, metres from its centre).
    fn behind(&self, w: &World, path: u32, s: f64, me: u16) -> Option<(u16, f64)> {
        if let Some(o) = self.on_path(w, path).iter().rev().find(|o| o.2 != me && o.1 < s) { return Some((o.2, s - o.1)) }
        let mut best: Option<(u16, f64)> = None; let mut todo = vec![(path, s)]; while let Some((p, d)) = todo.pop() { for q in &self.path(p).prev { let len = self.path(*q).len; let last = self.on_path(w, *q).iter().rev().find(|o| o.2 != me && { let c = &w.cars[o.2 as usize]; c.path != *q || c.next == p });
            match last { Some(o) => { let d = d + len - o.1; if best.is_none_or(|b| d < b.1) { best = Some((o.2, d)) } } None => if d + len < 70.0 { todo.push((*q, d + len)) } } } } best
    }
    /// The place beside `s` on lane `to`, and how to get there. None: not now.
    fn way_over(&self, w: &World, me: u16, to: u32, must: bool) -> Option<(f64, Swap, f64)> {
        let c = &w.cars[me as usize]; let (k, here, there) = (self.kind(c), self.path(c.path), self.path(to)); let half = 0.5 * k.l; let b = here.beside.iter().find(|b| b.other == to && c.s >= b.from && c.s <= b.to)?; if k.heavy && there.width < 2.9 { return None }
        let least = shortest(k.heavy); let mut len = (4.0 * c.v).clamp(10.5, 55.0) * least / 10.5; if must { len = len.min(b.to - c.s - 0.1).max(least) } let p = here.pose(c.s); let s = b.at[0] + (b.at[1] - b.at[0]) * (c.s - b.from) / (b.to - b.from).max(1e-6); let (s, y) = there.project(p.x, p.y, self.size, Some(s)); if !(2.0..4.8).contains(&y.abs()) || (y > 0.0) == b.left { return None }
        let end = |p: &Path, s: f64| s + len + half + 1.0 < if p.next.iter().any(|n| self.path(*n).junction.is_some()) { p.stop } else { p.len }; if s < half + 6.0 || !end(there, s) || !(here.ends || end(here, c.s)) || c.s + len > b.to { return None }
        if there.crossings.iter().chain(&here.crossings).any(|x| x.0 > s - half - 3.0 && x.0 < s + len + half + 3.0) { return None }
        // Whoever drives there: room ahead, and nobody behind has to brake hard.
        let hurry = if must { 3.5 } else { 2.0 }; let mine = self.pull(w, me, to, s); if mine < -hurry { return None } if let Some(a) = self.ahead(w, to, s, me) { if a.0 - s - half < 1.5 + 0.25 * c.v { return None } }
        let mut loss = 0.0; if let Some((o, d)) = self.behind(w, to, s, me) { let f = &w.cars[o as usize]; let fk = self.kind(f); let gap = d - half - 0.5 * fk.l; let v0 = self.wish(f, f.path); if gap < 1.5 + 0.25 * f.v { return None } let a = follow(f, fk.heavy, gap, f.v - c.v, f.will.room, v0); if a < -hurry { return None } loss = (self.pull(w, o, f.path, f.s) - a).max(0.0) }
        for (o, v) in &w.loose { let (t, lat) = there.project(o.x, o.y, self.size, Some(s)); if lat.abs() < 1.6 + across(o) && (there.pose(t).z - o.z).abs() < 3.0 { let d = t - s; if d > -(o.hx + half + 4.0 + 1.5 * v) && d < o.hx + half + 4.0 + 1.5 * c.v { return None } } }
        // The car ahead in the old lane must still be out of reach when I have left the lane.
        let swap = Swap { from: c.path, s: c.s, y, at: 0.0, len }; if let Some(a) = self.ahead(w, c.path, c.s, me) { if a.0 - c.s - half + a.1 * 0.5 < self.apart(&swap, me, a.2, w) + 0.5 { return None } }
        for (o, _) in &w.loose { let (t, lat) = here.project(o.x, o.y, self.size, Some(c.s)); if lat.abs() < 1.2 + across(o) && t > c.s && t - o.hx - c.s - half < swap.until(0.5 * k.w + across(o) + 0.35 + lat.abs()) + 0.5 { return None } }
        Some((s, swap, mine - 0.4 * loss))
    }
    /// Metres until `me` can pass beside car `o` in the old lane.
    pub(super) fn apart(&self, s: &Swap, me: u16, o: u16, w: &World) -> f64 { let (a, b) = (&w.cars[me as usize], &w.cars[o as usize]); s.until(0.5 * (self.kind(a).w + self.kind(b).w) + 0.35) }

    /// Everyone thinks about the lanes. One after the other, so that no two take the same gap.
    pub(super) fn lanes(&self, w: &mut World, dt: f64) {
        let every = (LOOK / dt).round().max(1.0) as u32;
        for i in 0..w.cars.len() { let me = i as u16; if let Some(a) = &mut w.cars[i].ask { a.since += dt } let c = &w.cars[i]; let must = c.ask.is_some_and(|a| a.must); if c.free.is_some() || c.swap.is_some() || (w.steps.wrapping_add(i as u32 * 7)) % every != 0 { continue }
            let here = self.path(c.path); if here.beside.is_empty() || c.go || here.junction.is_some() { if !must { w.cars[i].ask = None } continue }
            if !must && here.ends && c.s > here.len - 220.0 { if let Some(b) = here.beside.iter().filter(|b| b.to > c.s && !self.path(b.other).ends).max_by(|a, b| a.to.total_cmp(&b.to)) { w.cars[i].ask = Some(Ask { to: b.other, left: b.left, since: c.ask.map_or(0.0, |a| if a.to == b.other { a.since } else { 0.0 }), must: true }) } }
            let c = &w.cars[i]; let ask = c.ask; let must = ask.is_some_and(|a| a.must);
            let pick = if must { let to = c.ask.unwrap().to; if !here.beside.iter().any(|b| b.other == to && b.to > c.s) { w.cars[i].ask = None; continue } self.way_over(w, me, to, true).map(|q| (to, q)) } else {
                if !c.will.change || c.rest > w.time || c.stands() { w.cars[i].ask = None; continue }
                let now = self.pull(w, me, c.path, c.s); let mut best: Option<(u32, (f64, Swap, f64))> = None; if now < 0.8 * AMAX[self.kind(c).heavy as usize] { for b in &here.beside { let p = self.path(b.other); if c.s < b.from || c.s > b.to || p.ends || here.endless && !p.endless || p.ahead - b.at[1] + 200.0 < here.ahead - b.to { continue } let more = if c.ask.is_some_and(|a| a.to == b.other) { 0.15 } else { 0.4 }; if let Some(q) = self.way_over(w, me, b.other, false) { if q.2 > now + more && best.as_ref().is_none_or(|b| q.2 > b.1 .2) { best = Some((b.other, q)) } } } }
                if best.is_none() { w.cars[i].ask = None } best };
            let Some((to, (s, swap, _))) = pick else { continue }; let left = swap.y < 0.0; let shown = match ask { Some(a) if a.to == to => a.since, _ => { w.cars[i].ask = Some(Ask { to, left, since: 0.0, must: false }); 0.0 } }; if shown < SHOW { continue }
            let heavy = self.kind(&w.cars[i]).heavy; let next = self.choose(&mut w.r, to, heavy); let rest = w.time + 8.0 + w.r.range(0.0, 8.0); let c = &mut w.cars[i]; (c.path, c.s, c.swap, c.ask, c.next, c.prev, c.halted, c.wait, c.rest) = (to, s, Some(swap), None, next, NONE, false, 0.0, rest); w.changes += 1; self.sort(w) }
    }
}
