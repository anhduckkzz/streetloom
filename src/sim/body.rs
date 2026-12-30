//! What a vehicle's body does beyond following its lane: it leans and dives on its springs, and when it hits something both are pushed, turned and slide to rest.
use super::{*, dents::Dents}; use crate::figures::spill::{drag, LETS_GO};

const G: f64 = 9.81; /// Between two vehicles, and between tyres that no longer roll and the road (times the grip of the road).
const SCRAPE: f64 = 0.5; pub(super) const LOCKED: f64 = 0.8;

/// The body on its springs: angles in radians and how fast they change. `was`: speed east and north one step ago.
#[derive(Clone, Copy, Debug, Default)] pub struct Sway { /** Nose up. */ pub pitch: f64, /** Left side up. */ pub roll: f64, pub(super) dp: f64, pub(super) dr: f64, pub(super) was: Option<[f64; 2]>, /** Metres the body is above its place. */ pub lift: f64, pub(super) dl: f64, /** Metres the left front and right rear wheels stand higher, and the others lower, than one plane. */ pub twist: f64, /** Height, slope and bank of the ground one step ago. */ on: Option<[f64; 3]>, /** Metres the wheels have rolled, the angle of the front ones, and the heading before. */ rolled: f64, lock: f64, head: Option<f64> }
impl Sway {
    /// The wheels: they roll with the car and point where it turns. `lock`: the angle of the front ones if it is known.
    pub(super) fn roll(&mut self, v: f64, yaw: f64, base: f64, lock: Option<f64>, dt: f64) {
        self.rolled = (self.rolled + v * dt).rem_euclid(1e4); let turn = wrap(yaw - self.head.replace(yaw).unwrap_or(yaw), TAU) / dt;
        if let Some(a) = lock { self.lock = a } else if v > 0.5 { let to = (base * turn / v).atan().clamp(-0.65, 0.65); self.lock += (to - self.lock) * (dt / 0.12).min(1.0) }
    }
    pub(super) fn rolled(&self) -> f64 { self.rolled }
    /// What the picture shows of a car, in the seed of its instance: 10 bits paint, 8 how far the wheels have turned, 7 the angle of the front ones, then brake, left and right lamps. See `turned` in common.glsl.
    pub(super) fn look(&self, seed: u32, k: &Kind, lamps: u32) -> u32 { let spin = (self.rolled / k.wheels[0] * 256.0 / TAU) as u64 as u32 & 255; let lock = (self.lock / 0.0125).round().clamp(-63.0, 63.0) as i32 as u32 & 127; seed & 1023 | spin << 10 | lock << 18 | (lamps & 7) << 25 }
    /// The wheels stay on the ground while the body swings: how far each is up or down, front left, front right, rear left, rear right, in the free bits of the instance. See `lifted` in common.glsl.
    pub(super) fn hang(&self, k: &Kind, i: &mut crate::scene::Instance) {
        assert!(i.mesh < 4096); let [_, base, mid, half] = k.wheels; let mut bits = 0u32;
        for n in 0..4 { let (x, y) = (mid + if n < 2 { 0.5 } else { -0.5 } * base, if n & 1 == 0 { half } else { -half }); let up = -(self.pitch * x + self.roll * y) - self.lift + if n == 0 || n == 3 { self.twist } else { -self.twist }; bits |= ((up / 0.003).round().clamp(-31.0, 31.0) as i32 as u32 & 63) << (6 * n) }
        i.mesh |= bits << 12; i.material |= bits >> 20 << 28
    }
    /// The ground under the wheels changes at once, over a kerb for example; the body follows on its springs. `v`: speed ahead.
    pub(super) fn follow(&mut self, now: [f64; 3], v: f64, k: &Kind, dt: f64) {
        if let Some(was) = self.on.replace(now) { let up = now[0] - was[0] - 0.5 * (now[1] + was[1]) * v * dt; if up.abs() < 0.3 && [up, now[1] - was[1], now[2] - was[2]].iter().any(|d| d.abs() > 1e-9) { self.lift -= up; self.pitch -= now[1] - was[1]; self.roll -= now[2] - was[2] } }
        // The springs are 9 cm long each way.
        let far = self.pitch.abs() * (k.wheels[1] * 0.5 + k.wheels[2].abs()) + self.roll.abs() * k.wheels[3] + self.lift.abs(); let most = 0.09 - self.twist.abs().min(0.08); if far > most { let q = most / far; self.pitch *= q; self.roll *= q; self.lift *= q }
    }
    /// Cars lean 4.5 degrees and dive 2.5 degrees per g and swing 1.5 times a second, long vehicles 5.5, 1.5 and 1. Both die out in about two swings.
    pub(super) fn step(&mut self, vel: [f64; 2], yaw: f64, heavy: bool, bike: bool, dt: f64) {
        let was = self.was.replace(vel).unwrap_or(vel); let (sn, c) = yaw.sin_cos(); let (ax, ay) = ((vel[0] - was[0]) / dt, (vel[1] - was[1]) / dt); let (ahead, left) = ((ax * c + ay * sn).clamp(-12.0, 12.0), (ay * c - ax * sn).clamp(-12.0, 12.0));
        let (lean, dive, hz) = if bike { (-45.0, 0.0, 1.2) } else if heavy { (5.5, 1.5, 1.0) } else { (4.5, 2.5, 1.5) }; let (lean, dive, w) = (f64::to_radians(lean) / G * left, f64::to_radians(dive) / G * ahead, TAU * hz); let n = (dt / 0.005).ceil().max(1.0); let h = dt / n;
        for _ in 0..n as usize { self.dp += (w * w * (dive - self.pitch) - 0.7 * w * self.dp) * h; self.pitch += self.dp * h; self.dr += (w * w * (lean - self.roll) - 0.7 * w * self.dr) * h; self.roll += self.dr * h; if self.lift != 0.0 || self.dl != 0.0 { self.dl += (-w * w * self.lift - 0.7 * w * self.dl) * h; self.lift += self.dl * h; if self.lift.abs() < 1e-5 && self.dl.abs() < 1e-5 { (self.lift, self.dl) = (0.0, 0.0) } } }
        if [self.pitch, self.roll, self.dp, self.dr].iter().all(|v| v.abs() < 1e-5) { (self.pitch, self.roll, self.dp, self.dr) = (0.0, 0.0, 0.0, 0.0) }
    }
}

/// How a car stands on four wheels: height, slope and bank under its middle, and `Sway::twist`. `ground`: height at so many metres east and north of the middle.
pub(super) fn stand(yaw: f64, k: &Kind, ground: &dyn Fn(f64, f64) -> f64) -> [f64; 4] {
    let (sn, c) = yaw.sin_cos(); let [r, base, mid, half] = k.wheels;
    let h: [f64; 4] = std::array::from_fn(|n| { let (x, y) = (mid + if n < 2 { 0.5 } else { -0.5 } * base, if n & 1 == 0 { half } else { -half }); let at = |d: f64| ground(c * (x + d) - sn * y, sn * (x + d) + c * y);
        // A round tyre meets a step before its middle does, and rolls up over the edge.
        let low = at(0.0); let mut best = low; for side in [1.0, -1.0] { let far = at(side * 0.9 * r); if far > low + 0.03 { let (mut a, mut b) = (0.0, 0.9 * r); for _ in 0..7 { let m = 0.5 * (a + b); if at(side * m) > 0.5 * (low + far) { b = m } else { a = m } } best = best.max(at(side * b) - r + (r * r - b * b).sqrt()) } } best });
    let slope = (h[0] + h[1] - h[2] - h[3]) / (2.0 * base); let twist = (h[0] - h[1] - h[2] + h[3]) * 0.25; let over = (twist.abs() - 0.08).max(0.0); // more than the springs reach: the car stands on two wheels and the others hang
    [h.iter().sum::<f64>() * 0.25 - slope * mid + over, slope, (h[0] - h[1] + h[2] - h[3]) / (4.0 * half), twist.clamp(-0.08, 0.08)]
}

/// The outline of a body seen from above, metres ahead and to the left of its middle: convex, counterclockwise; corners may repeat.
pub type Shape = [[f64; 2]; 24];
pub fn boxed(hx: f64, hy: f64) -> Shape { std::array::from_fn(|i| [[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]][i / 6]) }
/// The outline round some points: the outermost one in each of 24 directions, half of them near the corners and sides of a car.
pub fn outline(p: &[[f64; 2]]) -> Shape {
    if p.is_empty() { return boxed(0.1, 0.1) } std::array::from_fn(|i| { let (s, c) = ((i as f64 + 0.5) * TAU / 24.0).sin_cos(); *p.iter().max_by(|a, b| (a[0] * c + a[1] * s).total_cmp(&(b[0] * c + b[1] * s))).unwrap() })
}
/// How far apart two outlines are (below 0: how deep inside each other) and the direction from the first to the second in which that is so.
fn apart(a: (&Obb, &Shape), b: (&Obb, &Shape), size: f64) -> (f64, [f64; 2], Shape, Shape) {
    let d = [wrap(b.0.x - a.0.x, size), wrap(b.0.y - a.0.y, size)]; let turned = |o: &Obb, s: &Shape, d: [f64; 2]| { let (sn, c) = o.yaw.sin_cos(); s.map(|p| [c * p[0] - sn * p[1] + d[0], sn * p[0] + c * p[1] + d[1]]) }; let (p, q) = (turned(a.0, a.1, [0.0; 2]), turned(b.0, b.1, d));
    let hollow = dents::hollow(&p) || dents::hollow(&q); let (mut n, mut gap) = ([1.0, 0.0], f64::MIN); let far = |s: &Shape, u: [f64; 2]| s.iter().map(|p| p[0] * u[0] + p[1] * u[1]).fold(f64::MIN, f64::max);
    for (s, sign) in [(&p, 1.0), (&q, -1.0)] { for i in 0..24 { let (e, f) = (s[i], s[(i + 1) % 24]); let (x, y) = (f[1] - e[1], e[0] - f[0]); let l = x.hypot(y); if l < 1e-6 { continue } let u = [sign * x / l, sign * y / l]; let mut g = -far(&q, [-u[0], -u[1]]) - far(&p, u); if hollow { if let Some(v) = dents::between(&p, &q, u) { g = v } } if g > gap + 1e-9 { (gap, n) = (g, u) } } }
    (gap, n, p, q)
}
/// Whether two bodies touch.
pub fn meets(a: (&Obb, &Shape), b: (&Obb, &Shape), size: f64) -> bool { let wide = |o: &Obb| Obb { hx: o.hx + 0.2, hy: o.hy + 0.2, ..*o }; overlap(&wide(a.0), &wide(b.0), size) && apart(a, b, size).0 < 0.0 }

/// Something that can be pushed: its box, speed east and north, turning speed, and one over its mass and its inertia (0: a wall).
#[derive(Clone, Copy, Debug)] pub struct Body { pub o: Obb, /** What touches: the outline inside the box. */ pub shape: Shape, pub vel: [f64; 2], pub spin: f64, pub light: f64, pub loose: f64, /** How tall, for a body of metal that can be dented, else 0. */ pub tall: f64, pub dents: Dents, /** The outline without its dents. */ pub whole: Shape }
impl Body {
    pub fn new(o: Obb, shape: Shape, vel: [f64; 2], spin: f64, mass: f64) -> Body { let (l, w) = (2.0 * o.hx, 2.0 * o.hy); Body { o, shape, vel, spin, light: 1.0 / mass, loose: 1.0 / (0.85 * mass * (l * l + w * w) / 12.0), tall: 0.0, dents: Dents::default(), whole: shape } }
    /// One that can be dented and perhaps is.
    fn metal(self, k: &Kind, a: f64, dents: &Dents) -> Body { if k.bike.is_some() || a != 0.0 { return Body { dents: *dents, ..self } } Body { tall: k.h, dents: *dents, shape: dents::outline(dents, &self.whole), ..self } }
    pub fn wall(o: Obb, shape: Shape) -> Body { Body { o, shape, vel: [0.0; 2], spin: 0.0, light: 0.0, loose: 0.0, tall: 0.0, dents: Dents::default(), whole: shape } }
    fn moved(&self, t: f64) -> Obb { Obb { x: self.o.x + self.vel[0] * t, y: self.o.y + self.vel[1] * t, yaw: self.o.yaw + self.spin * t, ..self.o } }
    fn at(&self, r: [f64; 2]) -> [f64; 2] { [self.vel[0] - self.spin * r[1], self.vel[1] + self.spin * r[0]] }
    fn push(&mut self, r: [f64; 2], j: [f64; 2]) { self.vel[0] += j[0] * self.light; self.vel[1] += j[1] * self.light; self.spin += (r[0] * j[1] - r[1] * j[0]) * self.loose }
    /// Slides on four braked wheels. True once it stands.
    pub fn rub(&mut self, grip: f64, dt: f64) -> bool {
        let n = 10; let h = dt / n as f64; let (l, w) = (0.6 * self.o.hx, 0.85 * self.o.hy);
        for _ in 0..n { let (sn, c) = self.o.yaw.sin_cos(); let (mut f, mut t) = ([0.0; 2], 0.0); for (a, b) in [(l, w), (l, -w), (-l, w), (-l, -w)] { let r = [c * a - sn * b, sn * a + c * b]; let v = self.at(r); let k = -0.25 * LOCKED * grip * G / v[0].hypot(v[1]).max(0.2); f = [f[0] + k * v[0], f[1] + k * v[1]]; t += r[0] * k * v[1] - r[1] * k * v[0] }
            self.vel = [self.vel[0] + f[0] * h, self.vel[1] + f[1] * h]; self.spin += t * self.loose / self.light * h; self.o = self.moved(h) }
        let rest = self.vel[0].hypot(self.vel[1]) < 0.05 && self.spin.abs() < 0.05; if rest { (self.vel, self.spin) = ([0.0; 2], 0.0) } rest
    }
}
/// Lets two bodies that overlap after a step of `dt` hit each other where they first touched. Gives how much the speed of the first changed, m/s; None if they do not touch.
pub fn collide(a: &mut Body, b: &mut Body, dt: f64, size: f64) -> Option<f64> {
    let (sa, sb) = (a.shape, b.shape); if !meets((&a.o, &sa), (&b.o, &sb), size) { return None }
    let free = |a: &Body, b: &Body, t: f64| !meets((&a.moved(-t), &sa), (&b.moved(-t), &sb), size);
    // Back to the moment before they touched.
    if free(a, b, dt) { let (mut lo, mut hi) = (0.0, dt); for _ in 0..10 { let t = 0.5 * (lo + hi); if free(a, b, t) { hi = t } else { lo = t } } (a.o, b.o) = (a.moved(-hi), b.moved(-hi)) }
    // The side on which they are furthest apart, or least inside each other.
    let (gap, n, p, q) = apart((&a.o, &sa), (&b.o, &sb), size);
    if gap < 0.01 { let k = (0.01 - gap) / (a.light + b.light).max(1e-12); (a.o.x, a.o.y) = (a.o.x - n[0] * k * a.light, a.o.y - n[1] * k * a.light); (b.o.x, b.o.y) = (b.o.x + n[0] * k * b.light, b.o.y + n[1] * k * b.light) }
    // Where: the middle of the stretch along which the two sides lie against each other, from the centre of the first.
    let d = [wrap(b.o.x - a.o.x, size), wrap(b.o.y - a.o.y, size)]; let side = |s: &Shape, u: [f64; 2]| { let top = s.iter().map(|p| p[0] * u[0] + p[1] * u[1]).fold(f64::MIN, f64::max); let (mut lo, mut hi) = (f64::MAX, f64::MIN); for p in s { if p[0] * u[0] + p[1] * u[1] > top - 0.02 { let t = p[1] * n[0] - p[0] * n[1]; (lo, hi) = (lo.min(t), hi.max(t)) } } (top, lo, hi) };
    let ((top, a0, a1), (_, b0, b1)) = (side(&p, n), side(&q, [-n[0], -n[1]])); let t = 0.5 * (a0.max(b0) + a1.min(b1)); let ra = [n[0] * top - n[1] * t, n[1] * top + n[0] * t]; let rb = [ra[0] - d[0], ra[1] - d[1]];
    let speed = |a: &Body, b: &Body, u: [f64; 2]| { let (p, q) = (a.at(ra), b.at(rb)); (q[0] - p[0]) * u[0] + (q[1] - p[1]) * u[1] }; let gives = |u: [f64; 2]| { let (x, y) = (ra[0] * u[1] - ra[1] * u[0], rb[0] * u[1] - rb[1] * u[0]); a.light + b.light + x * x * a.loose + y * y * b.loose };
    let t = [-n[1], n[0]]; let (kn, kt) = (gives(n), gives(t)); let old = a.vel; let vn = speed(a, b, n); if vn >= 0.0 { return Some(0.0) }
    // Bumpers spring back when parking, 0.3 of the speed at 1 m/s; in a harder crash the metal folds and hooks, and the cars stay together: 0.05 at 6 m/s.
    let back = 0.4 * (vn / 3.0).exp(); let (mut jn, mut jt) = (0.0, 0.0);
    for _ in 0..12 { let j = (jn - (speed(a, b, n) + back * vn) / kn).max(0.0); let e = [(j - jn) * n[0], (j - jn) * n[1]]; jn = j; a.push(ra, [-e[0], -e[1]]); b.push(rb, e); let j = (jt - speed(a, b, t) / kt).clamp(-SCRAPE * jn, SCRAPE * jn); let e = [(j - jt) * t[0], (j - jt) * t[1]]; jt = j; a.push(ra, [-e[0], -e[1]]); b.push(rb, e) }
    if a.tall + b.tall > 0.0 { dents::crush(a, b, n, 0.5 * vn * vn * (1.0 - back * back) / kn, size) } Some((a.vel[0] - old[0]).hypot(a.vel[1] - old[1]))
}

/// How high two vehicles meet.
fn bumper(a: &Kind, b: &Kind) -> f64 { (0.36 * a.h.min(b.h)).clamp(0.45, 1.1) }
/// The roll that a body gets from a hit that changed its speed from `was`.
fn struck(k: &Kind, r: &mut tumble::Roll, b: &Body, was: [f64; 2], high: f64) { if k.bike.is_some() { return } let (sn, c) = b.o.yaw.sin_cos(); tumble::struck(k, r, (b.vel[1] - was[1]) * c - (b.vel[0] - was[0]) * sn, high) }

impl Kind { /// Kilograms, from its size: 108 kg per cubic metre fits cars, vans, trucks and buses within a fifth.
    pub fn mass(&self) -> f64 { if self.bike.is_some() { return [90.0, 185.0, 240.0][self.motor as usize] } 108.0 * self.l * self.w * self.h } }
impl Town {
    /// The outline of what stands beside the road: a parked car of kind `k`, else its box.
    pub(super) fn solid(&self, o: &Obb, k: u8) -> Shape { self.cast.shapes.get(k as usize).copied().unwrap_or(boxed(o.hx, o.hy)) }
    /// The outline of a car as it is now.
    fn now(&self, c: &Car) -> Shape { dents::outline(&c.dents, &self.cast.shapes[c.kind as usize]) }
    pub(super) fn car_body(&self, c: &Car) -> Body { let o = self.car_obb(c); let (sn, cs) = o.yaw.sin_cos(); let d = c.drift.unwrap_or([c.v * cs, c.v * sn, 0.0]); Body::new(o, tumble::shape(&self.kind(c), c.roll.a, self.cast.shapes[c.kind as usize]), [d[0], d[1]], d[2], self.kind(c).mass()).metal(&self.kind(c), c.roll.a, &c.dents) }
    /// Takes a car that was hit off its lane. Its driver stops.
    pub(super) fn knock(&self, c: &mut Car, b: &Body) { c.dents = b.dents; let p = self.car_pose(c); c.free = Some(Pose { x: b.o.x, y: b.o.y, yaw: b.o.yaw, ..p }); (c.drift, c.wreck, c.go) = (Some([b.vel[0], b.vel[1], b.spin]), true, false); (c.swap, c.ask) = (None, None); c.v = (b.vel[0] * b.o.yaw.cos() + b.vel[1] * b.o.yaw.sin()).max(0.0) }
    /// Sets a car that is off the lanes on the ground.
    pub(super) fn put_down(&self, c: &mut Car) { let k = self.kind(c); let Some(p) = &mut c.free else { return }; let z = p.z; let s = stand(p.yaw, &k, &|x, y| self.net.stand(p.x + x, p.y + y, z).filter(|q| (q - z).abs() < 1.5).unwrap_or(z)); (p.z, p.slope, p.bank, c.sway.twist) = (s[0], s[1], s[2], s[3]) }
    /// One step of a car that slides after a crash.
    pub(super) fn drift(&self, w: &World, c: &mut Car, dt: f64) {
        let mut b = self.car_body(c); let z = b.o.z; let k = self.kind(c); let grip = self.grip(w, b.o.x, b.o.y); let rest = if k.bike.is_some() { b.rub(grip * if c.tip == 0.0 { 1.0 } else { 0.05 + 0.5 * drag(c.tip.abs() - LETS_GO) }, dt) } else { self.roll_over(&mut b, &k, &mut c.roll, grip, dt) }; for (o, k) in &self.tiles[tile(b.o.x, b.o.y, self.side)] { collide(&mut b, &mut Body::wall(*o, self.solid(o, *k)), dt, self.size); } b.o.z = z; let v0 = c.v; self.knock(c, &b); self.put_down(c); c.acc = (c.v - v0) / dt; if rest { c.drift = None; c.v = 0.0 }
    }
    /// Cars that ignore others can run into them, whoever was hit can slide into the next, and a driver who cannot stop in time runs into the car ahead.
    pub(super) fn crashes(&self, w: &mut World, dt: f64) {
        for i in 0..w.cars.len() { let c = &w.cars[i]; if c.hidden || c.wreck && c.drift.is_none() { continue } let bound = c.will.ignore[2] <= 0.0 && c.free.is_none(); if bound && c.v < 1.0 { continue }
            for j in 0..w.cars.len() { let (c, d) = (&w.cars[i], &w.cars[j]); if i == j || d.hidden || bound && (c.path != d.path || d.s <= c.s || c.v < d.v + 1.0) || c.free.is_some() && d.free.is_some() && c.drift.is_none() && d.drift.is_none() { continue } let o = self.car_obb(c); let p = self.car_obb(d); if wrap(o.x - p.x, self.size).abs() > 20.0 || !meets((&o, &self.now(c)), (&p, &self.now(d)), self.size) { continue }
                let (mut a, mut b) = (self.car_body(c), self.car_body(d)); let (va, vb) = (a.vel, b.vel); if collide(&mut a, &mut b, dt, self.size).is_some() { let (ka, kb) = (self.kind(&w.cars[i]), self.kind(&w.cars[j])); let high = bumper(&ka, &kb); struck(&ka, &mut w.cars[i].roll, &a, va, high); struck(&kb, &mut w.cars[j].roll, &b, vb, high); self.knock(&mut w.cars[i], &a); self.knock(&mut w.cars[j], &b) } } }
    }
    pub(super) fn ego_vel(&self, g: &Ego) -> [f64; 2] { self.ego_body(g).vel }
    fn ego_body(&self, g: &Ego) -> Body { let k = self.cast.cars[0]; let (sn, c) = g.yaw.sin_cos(); let d = g.crash.unwrap_or([g.v * c - g.vy * sn, g.v * sn + g.vy * c, g.spin]); let o = tumble::offset(&k, g.roll.a); Body::new(Obb { x: g.x + sn * o[0], y: g.y - c * o[0], z: g.z - o[1], yaw: g.yaw, hx: k.l * 0.5, hy: k.w * 0.5 }, tumble::shape(&k, g.roll.a, self.cast.shapes[0]), [d[0], d[1]], d[2], tyres::MASS).metal(&k, g.roll.a, &g.dents) }
    fn set_ego(&self, g: &mut Ego, b: &Body) { g.dents = b.dents; let (sn, c) = b.o.yaw.sin_cos(); let o = tumble::offset(&self.cast.cars[0], g.roll.a); (g.x, g.y, g.z, g.yaw) = (b.o.x - sn * o[0], b.o.y + c * o[0], b.o.z + o[1], b.o.yaw); (g.v, g.vy, g.spin) = ((b.vel[0] * c + b.vel[1] * sn).max(0.0), b.vel[1] * c - b.vel[0] * sn, b.spin) }
    /// The ego slides after a crash, whoever drives.
    pub(super) fn skid(&self, w: &mut World, dt: f64) { let mut b = self.ego_body(&w.ego); let grip = self.grip(w, b.o.x, b.o.y); let rest = self.roll_over(&mut b, &self.cast.cars[0], &mut w.ego.roll, grip, dt); let g = &mut w.ego; let v0 = g.v; self.set_ego(g, &b); g.acc = (g.v - v0) / dt; g.steer *= 0.9; g.crash = if rest { None } else { Some([b.vel[0], b.vel[1], b.spin]) } }
    /// The ego against cars and what stands beside the road. `any`: against every car, else only those that do not drive like the others.
    pub(super) fn bump(&self, w: &mut World, any: bool, dt: f64) -> u32 {
        let (mut f, mut hard, mut met) = (0, 0.0f64, false); let mut a = self.ego_body(&w.ego);
        for i in 0..w.cars.len() { let c = &w.cars[i]; if c.hidden || !meets((&a.o, &a.shape), (&self.car_obb(c), &self.now(c)), self.size) { continue } f |= if self.kind(c).bike.is_some() && !c.alone { HIT_PERSON } else { HIT_CAR }; if !any && c.will.ignore[2] <= 0.0 && c.free.is_none() { continue } let mut b = self.car_body(c); let (va, vb) = (a.vel, b.vel); if let Some(v) = collide(&mut a, &mut b, dt, self.size) { hard = hard.max(v); met = true; let (ka, kb) = (self.cast.cars[0], self.kind(c)); let high = bumper(&ka, &kb); struck(&ka, &mut w.ego.roll, &a, va, high); struck(&kb, &mut w.cars[i].roll, &b, vb, high); self.knock(&mut w.cars[i], &b) } }
        if any { for (o, k) in &self.tiles[tile(a.o.x, a.o.y, self.side)] { if let Some(v) = collide(&mut a, &mut Body::wall(*o, self.solid(o, *k)), dt, self.size) { f |= HIT_STATIC; hard = hard.max(v); met = true } } }
        if met { let g = &mut w.ego; self.set_ego(g, &a); g.dent = true; if hard > 0.5 || g.crash.is_some() { g.crash = Some([a.vel[0], a.vel[1], a.spin]); g.swap = None; g.ask = None } } f
    }
    /// Lets all bodies swing on their springs.
    pub(super) fn swing(&self, w: &mut World, dt: f64) {
        let b = self.ego_body(&w.ego); if !std::mem::take(&mut w.ego.gear.sprung) { w.ego.sway.step(b.vel, b.o.yaw, false, false, dt) } let lock = (w.ego.steer * 0.61).clamp(-0.65, 0.65); w.ego.sway.roll(w.ego.v, b.o.yaw, 2.8, Some(lock), dt); let g = &mut w.ego; g.sway.follow([g.z, g.slope, g.bank], g.v, &self.cast.cars[0], dt);
        for i in 0..w.cars.len() { let c = &w.cars[i]; if c.hidden { continue } let yaw = self.car_pose(c).yaw; let (v, base) = (c.v, self.kind(c).wheels[1]); w.cars[i].sway.roll(v, yaw, base, None, dt); let c = &w.cars[i]; if c.free.is_some() && c.drift.is_none() && !c.wreck { continue } let v = c.drift.map_or([c.v * yaw.cos(), c.v * yaw.sin()], |d| [d[0], d[1]]); let k = self.kind(c); let heavy = k.heavy; let p = c.free.map(|p| [p.z, p.slope, p.bank]); w.cars[i].sway.step(v, yaw, heavy, k.bike.is_some(), dt); let v = w.cars[i].v; let s = &mut w.cars[i].sway; match p { Some(p) => s.follow(p, v, &k, dt), None => s.on = None } }
    }
    /// Where a car's body is seen, swinging.
    pub(super) fn seen(&self, c: &Car) -> Pose { let p = self.car_pose(c); if c.roll.a != 0.0 { return self.lie(p, &self.kind(c), c.roll.a) } Pose { z: p.z + c.sway.lift, slope: p.slope + c.sway.pitch, bank: p.bank + c.sway.roll, ..p } }
}
impl Ego { /// Slope and bank of the body, which swings on its springs.
    pub fn tilt(&self) -> (f64, f64) { if self.roll.a != 0.0 { return (self.slope, tumble::bank_of(tumble::angle_of(self.bank) + self.roll.a)) } (self.slope + self.sway.pitch, self.bank + self.sway.roll) } }

#[cfg(test)] mod tests {
    use super::*;
    fn body(x: f64, y: f64, yaw: f64, v: f64, m: f64) -> Body { Body::new(Obb { x, y, z: 0.0, yaw, hx: 2.3, hy: 0.92 }, boxed(2.3, 0.92), [v * yaw.cos(), v * yaw.sin()], 0.0, m) }
    fn total(b: &[Body; 2]) -> ([f64; 3], f64) { let mut p = [0.0; 3]; let mut e = 0.0; for b in b { let (m, i) = (1.0 / b.light, 1.0 / b.loose); p[0] += m * b.vel[0]; p[1] += m * b.vel[1]; p[2] += m * (b.o.x * b.vel[1] - b.o.y * b.vel[0]) + i * b.spin; e += 0.5 * m * (b.vel[0].powi(2) + b.vel[1].powi(2)) + 0.5 * i * b.spin.powi(2) } (p, e) }
    /// Momentum and turning momentum stay, energy is only lost, from every side and speed.
    #[test] fn crashes_keep_momentum() { let mut r = Rng::new(3); let mut n = 0; for _ in 0..20000 { let mut b = [body(500.0, 500.0, r.range(-3.0, 3.0), r.range(0.0, 30.0), r.range(900.0, 2000.0)), body(500.0 + r.range(-4.0, 4.0), 500.0 + r.range(-4.0, 4.0), r.range(-3.0, 3.0), r.range(0.0, 30.0), r.range(900.0, 12000.0))]; let [a, c] = &mut b; if !overlap(&a.o, &c.o, 1024.0) || overlap(&a.moved(-0.05), &c.moved(-0.05), 1024.0) { continue }
            let mut probe = [*a, *c]; let Some(_) = collide(a, c, 0.05, 1024.0) else { continue }; probe[0].o = b[0].o; probe[1].o = b[1].o; let ((p, e), (q, f)) = (total(&probe), total(&b)); n += 1; for k in 0..3 { assert!((p[k] - q[k]).abs() < 1e-6 * (p[k].abs() + 1e6), "{p:?} {q:?}") } assert!(f <= e * (1.0 + 1e-9), "energy {e} to {f}"); assert!(!overlap(&b[0].o, &b[1].o, 1024.0)) } println!("{n} crashes"); assert!(n > 500) }
    /// A rear-end crash at 15 m/s into an equal car that stands: each half of the speed, and next to no bounce.
    #[test] fn one_car_pushes_another() { let (mut a, mut b) = (body(500.0, 500.0, 0.0, 15.0, 1500.0), body(504.5, 500.0, 0.0, 0.0, 1500.0)); let v = collide(&mut a, &mut b, 0.05, 1024.0).unwrap(); println!("{:?} {:?} change {v:.2}", a.vel, b.vel); assert!((b.vel[0] - 15.0 * 0.5 * 1.003).abs() < 0.05 && (a.vel[0] + b.vel[0] - 15.0).abs() < 1e-6 && a.spin.abs() < 1e-9); let x = b.o.x; let mut t = 0; while !b.rub(1.0, 0.05) { t += 1 } let ideal = 7.52f64.powi(2) / (2.0 * LOCKED * G); println!("slides {:.2} m in {:.2} s, {ideal:.2} expected", b.o.x - x, t as f64 * 0.05); assert!((b.o.x - x - ideal).abs() < 0.15) }
    /// Hit at one corner, a car turns.
    #[test] fn a_hit_beside_the_middle_turns() { let (mut a, mut b) = (body(500.0, 501.2, 0.0, 15.0, 1500.0), body(504.5, 500.0, 0.0, 0.0, 1500.0)); collide(&mut a, &mut b, 0.05, 1024.0).unwrap(); println!("spin {:.2} {:.2}", a.spin, b.spin); assert!(b.spin.abs() > 0.5) }
    #[test] fn who_cannot_stop_runs_into_the_next() { use super::super::orders::op; let mut s = super::super::tests::plain(5); s.order(0, op::CLEAR, 0, &[1.0]).unwrap(); let far = s.order(0, op::CAR_AHEAD, 0, &[26.0, 0.0, 0.0, 0.0]).unwrap(); let near = s.order(0, op::CAR_AHEAD, 0, &[9.0, 0.0, 16.0, 0.0]).unwrap(); s.order(0, op::WILL, far, &[0.0, 0.0]).unwrap();
        println!("{far} {near}"); for _ in 0..60 { s.step(Some(&[-1.0, 0.0])) } let w = &s.worlds[0]; let hit: Vec<_> = w.cars.iter().filter(|c| c.wreck).collect(); assert_eq!(hit.len(), 2); let (a, b) = (s.town.car_obb(hit[0]), s.town.car_obb(hit[1])); let gap = (a.x - b.x).hypot(a.y - b.y); println!("apart {gap:.2}"); assert!(gap > a.hx + b.hx - 1.7) }
    #[test] fn a_wall_stops() { let mut a = body(500.0, 500.0, 0.0, 15.0, 1500.0); let mut w = Body::wall(Obb { x: 502.6, y: 500.0, z: 0.0, yaw: 0.0, hx: 0.5, hy: 5.0 }, boxed(0.5, 5.0)); collide(&mut a, &mut w, 0.05, 1024.0).unwrap(); println!("{:?}", a.vel); assert!(a.vel[0] < 0.0 && a.vel[0] > -0.1 && w.vel == [0.0; 2]) }
    /// Braking at 0.5 g the nose goes down 1.25 degrees, in a left bend at 0.5 g the left side rises 2.25 degrees.
    #[test] fn bodies_lean() { let mut s = Sway::default(); let mut v = 40.0; for _ in 0..80 { v -= 0.5 * G * 0.05; s.step([v, 0.0], 0.0, false, false, 0.05) } println!("{:.2} degrees", s.pitch.to_degrees()); assert!((s.pitch.to_degrees() + 1.25).abs() < 0.05 && s.roll == 0.0); let mut s = Sway::default(); for i in 0..80 { let y = i as f64 * 0.05 * 0.5 * G / 10.0; s.step([10.0 * y.cos(), 10.0 * y.sin()], y, false, false, 0.05) } println!("{:.2} degrees", s.roll.to_degrees()); assert!((s.roll.to_degrees() - 2.25).abs() < 0.1) }
    /// The ego runs into a car that stands, driven or on its own: both move, come to rest, and nothing overlaps.
    #[test] fn the_ego_crashes() { for drives in [false, true] { let mut s = super::super::tests::plain(5); let w = &mut s.worlds[0]; w.cars.clear(); w.peds.clear(); let g = &w.ego; let (path, at) = (g.plan[0], g.s + 7.0); w.ego.v = 14.0; let c = Car { path, s: at, next: NONE, free: Some(Pose { slope: 0.0, bank: 0.0, ..s.town.path(path).pose(at) }), ..s.town.blank_car() }; s.worlds[0].cars.push(c); let x = s.town.car_obb(&s.worlds[0].cars[0]); let mut hit = 0;
            for _ in 0..100 { if drives { s.step(Some(&[0.0, 0.0])) } else { s.step(None) } hit |= s.worlds[0].flags } let w = &s.worlds[0]; let y = s.town.car_obb(&w.cars[0]); let far = wrap(y.x - x.x, s.town.size).hypot(wrap(y.y - x.y, s.town.size)); println!("pushed {far:.1} m, ego {:.2} m/s", w.ego.v); assert!(hit & HIT_CAR != 0 && far > 1.0 && far < 8.0 && w.cars[0].v == 0.0 && w.cars[0].wreck && w.ego.v < 0.1); assert!(w.ego.dents[0].at[3] > 0.1 && w.cars[0].dents[0].at[3] > 0.1 && !meets((&s.town.ego_obb(w), &s.town.ego_body(&w.ego).shape), (&y, &s.town.now(&w.cars[0])), s.town.size)) } }
    /// Round noses come right up to each other, where their boxes would have stopped before.
    #[test] fn round_noses_touch() { let round = outline(&(0..200).map(|i| { let a = i as f64 * TAU / 200.0; [1.7 * a.cos().signum() + 0.6 * a.cos(), 0.42 * a.sin().signum() + 0.5 * a.sin()] }).collect::<Vec<_>>()); let mut a = body(500.0, 500.0, 0.0, 10.0, 1500.0); let mut b = body(504.4, 501.3, 2.4, 0.0, 1500.0); (a.shape, b.shape) = (round, round); let mut t = 0; while collide(&mut a, &mut b, 0.05, 1024.0).is_none() { a.o.x += 0.5; t += 1; assert!(t < 20) } let gap = apart((&a.o, &a.shape), (&b.o, &b.shape), 1024.0).0; println!("gap {gap:.3} m, boxes overlap: {}", overlap(&a.o, &b.o, 1024.0)); assert!(gap > 0.0 && gap < 0.03 && overlap(&a.o, &b.o, 1024.0)) }
}
