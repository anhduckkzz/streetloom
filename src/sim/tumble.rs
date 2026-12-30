//! Cars that roll over. A wreck that slides sideways is held at the ground while its middle is higher up: tyres on asphalt are not enough to tip a car, but a kerb, soft soil,
//! a hit high on the body or the tall body of a lorry are. From then on its section, seen from the front, rolls over its own corners until it lies still on wheels, side or roof.
use super::*; use super::body::{Body, Shape, boxed};

const G: f64 = 9.81; /// Between metal and the road.
const METAL: f64 = 0.45; /// How much of its turning a body keeps when the next corner hits the ground.
const KEEPS: f64 = 0.45; /// Between soil and wheels that dig into it.
const SOIL: f64 = 1.9;

/// How far a body has rolled and how fast, left side up, in radians.
#[derive(Clone, Copy, Debug, Default, PartialEq)] pub struct Roll { pub a: f64, pub da: f64 }
/// An angle as `bank` has it: metres of rise per metre up to 45 degrees, from there on 1 and what is more in radians.
pub fn bank_of(a: f64) -> f64 { let a = wrap(a, TAU); if a.abs() <= PI / 4.0 { a.tan() } else { a.signum() * (1.0 + a.abs() - PI / 4.0) } }
pub fn angle_of(b: f64) -> f64 { if b.abs() <= 1.0 { b.atan() } else { b.signum() * (b.abs() - 1.0 + PI / 4.0) } }

/// The section of a vehicle: its corners from the centre of mass, to the left and up.
#[derive(Clone, Copy)] struct Section { p: [[f64; 2]; 8], h: f64, /** Inertia over mass. */ i: f64 }
impl Section {
    fn new(k: &Kind) -> Section { let h = if k.heavy { 0.55 } else { 0.37 } * k.h; let (w, t, r) = (0.5 * k.w, k.wheels[3] + 0.1, if k.heavy { 0.5 * k.w } else { 0.37 * k.w }); let side = |s: f64| [[s * t, -h], [s * w, 0.3 * k.h - h], [s * w, 0.62 * k.h - h], [s * r, k.h - h]]; let (a, b) = (side(1.0), side(-1.0)); Section { p: std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] }), h, i: 0.85 * (k.w * k.w + k.h * k.h) / 12.0 } }
    /// Where it stands on when rolled by `a`: metres to the left, and how high the centre of mass is above that.
    fn foot(&self, a: f64) -> (f64, f64) { let (s, c) = a.sin_cos(); let mut best = (0.0, f64::MIN); for q in &self.p { let up = -(q[0] * s + q[1] * c); if up > best.1 { best = (q[0] * c - q[1] * s, up) } } best }
}
/// From the middle of the wheels to where the pose of a rolled body belongs: metres to the left and up.
pub(super) fn offset(k: &Kind, a: f64) -> [f64; 2] { if a == 0.0 { return [0.0; 2] } let q = Section::new(k); [q.h * a.sin(), q.foot(a).1 - q.h * a.cos()] }
/// The outline of a rolled body.
pub(super) fn shape(k: &Kind, a: f64, usual: Shape) -> Shape { if a.sin().abs() < 0.35 { return usual } let (s, c) = a.sin_cos(); boxed(0.5 * k.l, 0.5 * (c.abs() * k.w + s.abs() * k.h)) }
/// What a push sideways at bumper height does to a body: metres per second to the left, and how high above the ground it came.
pub(super) fn struck(k: &Kind, r: &mut Roll, push: f64, high: f64) { let q = Section::new(k); let da = -(high - q.h) * push / q.i; if da.abs() > 1.2 || r.a != 0.0 { r.da += da } }

impl Town {
    /// How high the kerb is that the wheels on the side `s` meet within the next `reach` metres to that side, and whether soil lies there.
    fn edge(&self, o: Obb, s: f64, k: &Kind, reach: f64) -> (f64, bool) {
        let (sn, c) = o.yaw.sin_cos(); let half = k.wheels[3] + 0.1; let at = |d: f64, l: f64| self.net.floor(o.x + c * l - sn * d, o.y + sn * l + c * d, o.z).map(|f| f.0); let (mut high, mut soil) = (0.0f64, false);
        for l in [0.5 * k.wheels[1], -0.5 * k.wheels[1]] { soil |= !self.net.grid && at(s * half, l).is_none(); for i in 0..=(reach / 0.15).ceil() as usize { let d = half + 0.15 * i as f64; if let (Some(a), Some(b)) = (at(s * d, l), at(s * (d + 0.3), l)) { if b - a > 0.05 && b - a < 0.5 { high = high.max(b - a) } } } } (high, soil)
    }
    /// Somebody drives, and the car slides sideways into something that throws it over: from here on it is a wreck.
    pub(super) fn trip(&self, w: &mut World, dt: f64) {
        let k = self.cast.cars[0]; let g = &w.ego; if g.vy.abs() < 5.0 || g.crash.is_some() { return }
        let (high, soil) = self.edge(Obb { x: g.x, y: g.y, z: g.z, yaw: g.yaw, hx: 0.5 * k.l, hy: 0.5 * k.w }, g.vy.signum(), &k, g.vy.abs() * dt); if high == 0.0 && (!soil || SOIL * Section::new(&k).h < k.wheels[3] + 0.1) { return }
        let v = self.ego_vel(g); let g = &mut w.ego; g.crash = Some([v[0], v[1], g.spin]); g.dent = true
    }
    /// One step of a wreck on the ground, sliding and perhaps rolling. `grip`: of the ground under it. True once it lies still.
    pub(super) fn roll_over(&self, b: &mut Body, k: &Kind, r: &mut Roll, grip: f64, dt: f64) -> bool {
        let (sn, c) = b.o.yaw.sin_cos(); let left = b.vel[1] * c - b.vel[0] * sn; let q = Section::new(k); let half = k.wheels[3] + 0.1; let mut trips = body::LOCKED * grip;
        if left.abs() > 1.5 && r.a.cos() > 0.7 {
            let (high, soil) = self.edge(b.o, left.signum(), k, left.abs() * dt); if soil { trips = trips.max(SOIL) }
            // A kerb stops the wheels at once. The body turns about them with what it had of momentum: v h = w (i + h² + half²). Low kerbs are climbed in part.
            if high > 0.0 && r.a == 0.0 && r.da == 0.0 { let share = (high / 0.12).min(1.0) * 0.9; let w = left * q.h / (q.i + q.h * q.h + half * half); let lost = share * (left - w * q.h); b.vel[0] += lost * sn; b.vel[1] -= lost * c; r.da = -share * w }
        }
        if r.a == 0.0 && r.da == 0.0 && (left.abs() < 1.0 || trips * q.h < half) { return b.rub(grip, dt) }
        let n = (dt / 0.0025).ceil().max(1.0); let h = dt / n; let mut quiet = r.a == 0.0 && r.da == 0.0; for _ in 0..n as usize {
            let (sn, c) = b.o.yaw.sin_cos(); let (ahead, side) = (b.vel[0] * c + b.vel[1] * sn, b.vel[1] * c - b.vel[0] * sn); let (y, up) = if r.a == 0.0 { (0.0, q.h) } else { q.foot(r.a) }; let mu = if r.a.cos() > 0.7 { trips } else { METAL };
            // Friction where it touches, against the slip there.
            let slip = [ahead, side + r.da * up]; let v = slip[0].hypot(slip[1]).max(0.25); let f = [-mu.min(body::LOCKED * grip.max(0.5)) * G * slip[0] / v, -mu * G * slip[1] / v]; let old = if r.a == 0.0 { None } else { Some(y) };
            // The ground presses harder while the body is on its way up, and then holds harder too.
            let turn = |y: f64, z: f64| { let arm = y + z * f[1] / G; G * arm / (q.i + y * arm).max(0.35 * q.i) }; let mut press = 1.0;
            if r.a == 0.0 && r.da == 0.0 { let dd = if f[1] < 0.0 { turn(half, up).min(0.0) } else { turn(-half, up).max(0.0) }; if dd == 0.0 { quiet = true } else { quiet = false; r.da = dd * h; r.a = r.da * h } }
            else { quiet = false; let y = if r.a == 0.0 { -r.da.signum() * half } else { y }; let dd = turn(y, up); press = (1.0 - y * dd / G).clamp(0.0, 4.0); r.da += dd * h; let was = r.a; r.a += r.da * h; if was != 0.0 && was.signum() != r.a.signum() && was.abs() < 0.5 { r.a = 0.0; r.da *= KEEPS; if r.da.abs() < 0.4 { r.da = 0.0; quiet = true } else { r.a = r.da * h } } else if let Some(o) = old { let y = q.foot(r.a).0; if (y - o).abs() > 0.2 && y * o < 0.0 { r.da *= KEEPS; if r.da.abs() < 0.3 { (r.a, r.da) = (was, 0.0); quiet = true } } } if r.a.abs() > PI { r.a = wrap(r.a, TAU) } }
            let f = f.map(|v| v * press); b.vel[0] += (f[0] * c - f[1] * sn) * h; b.vel[1] += (f[0] * sn + f[1] * c) * h; let slow = 1.5 * mu.min(0.8) * G / b.o.hx * h; b.spin -= b.spin.clamp(-slow, slow); b.o.x += b.vel[0] * h; b.o.y += b.vel[1] * h; b.o.yaw += b.spin * h;
        }
        let rest = quiet && b.vel[0].hypot(b.vel[1]) < 0.12 && b.spin.abs() < 0.05; if rest { (b.vel, b.spin, r.da) = ([0.0; 2], 0.0, 0.0) } rest
    }
    /// How a wreck of kind `k` that stood on its wheels lies on the ground when it has rolled.
    pub(super) fn lie(&self, p: Pose, k: &Kind, a: f64) -> Pose { if a == 0.0 { return p } let d = offset(k, a); let (sn, c) = p.yaw.sin_cos(); Pose { x: p.x - sn * d[0], y: p.y + c * d[0], z: p.z + d[1], bank: bank_of(angle_of(p.bank) + a), ..p } }
}

#[cfg(test)] mod tests {
    use super::*;
    fn kind(s: &Sim, heavy: bool) -> Kind { *s.town.cast.cars.iter().find(|k| k.heavy == heavy && k.bike.is_none()).unwrap() }
    fn slide(s: &Sim, k: &Kind, v: f64, grip: f64, r: &mut Roll) -> (f64, f64, f64) {
        let g = &s.worlds[0].ego; let o = Obb { x: g.x, y: g.y, z: g.z, yaw: g.yaw, hx: 0.5 * k.l, hy: 0.5 * k.w }; let (sn, c) = g.yaw.sin_cos(); let mut b = Body::new(o, boxed(o.hx, o.hy), [-sn * v, c * v], 0.0, k.mass()); let (mut t, mut most) = (0.0, 0.0f64);
        while t < 20.0 { let mut far = b; far.o.x = o.x; far.o.y = o.y; let still = s.town.roll_over(&mut far, k, r, grip, 0.05); (b.o.x, b.o.y) = (b.o.x + wrap(far.o.x - o.x, s.town.size), b.o.y + wrap(far.o.y - o.y, s.town.size)); (b.vel, b.spin) = (far.vel, far.spin); t += 0.05; most = most.max(r.a.abs()); if still { break } } ((b.o.x - o.x).hypot(b.o.y - o.y), t, most)
    }
    #[test] fn banks_and_angles() { for i in -31..=31 { let a = i as f64 * 0.1; assert!((angle_of(bank_of(a)) - a).abs() < 1e-12); let f = frame(0.4, 0.0, bank_of(a)); assert!((f[1][2] - a.sin()).abs() < 1e-9 && (f[2][2] - a.cos()).abs() < 1e-9, "{a} {f:?}") } }
    /// On asphalt a car slides sideways and stays on its wheels; a lorry does not. Where the wheels dig in, the car goes over too.
    #[test] fn who_rolls_over() {
        let s = super::super::tests::plain(1); let (car, lorry) = (kind(&s, false), Kind { h: 3.4, wheels: [0.48, 4.2, 0.0, 0.95], ..kind(&s, true) }); let mut r = Roll::default(); let (d, t, a) = slide(&s, &car, 12.0, 1.0, &mut r); println!("car: {d:.1} m, {t:.1} s, {a:.2} rad"); assert!(a == 0.0 && (d - 144.0 / (1.6 * G)).abs() < 1.0);
        let mut r = Roll::default(); let (d, t, a) = slide(&s, &lorry, 14.0, 1.0, &mut r); println!("lorry: {d:.1} m, {t:.1} s, {a:.2} rad, lies at {:.2}", r.a); assert!(a > 1.0 && t < 12.0 && r.da == 0.0);
        for v in [4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 22.0] { let mut r = Roll::default(); let (d, t, a) = slide(&s, &car, v, 2.2, &mut r); let z = offset(&car, r.a)[1]; println!("dug in at {v}: {d:.1} m, {t:.1} s, {a:.2} rad, lies at {:.2}, {z:.2} m", r.a); assert!(t < 12.0 && r.da == 0.0 && z > -0.1 && z < 2.2); assert!(if v < 5.0 { a < 1.0 } else if v > 11.0 { a > 1.0 } else { true }) }
    }
    /// The ego slides sideways across the street, driver at the wheel: the kerb throws it over, and it lies still, on the ground.
    #[test] fn a_kerb_throws_the_ego_over() {
        let mut s = super::super::tests::plain(1); s.tyres = true; let w = &mut s.worlds[0]; w.cars.clear(); w.peds.clear(); w.aids = false; let g = &mut w.ego; (g.v, g.vy) = (3.0, -14.0); let mut most = 0.0f64;
        for i in 0..200 { s.step(Some(&[0.0, 0.0])); let g = &s.worlds[0].ego; most = most.max(g.roll.a.abs()); if i % 8 == 0 { println!("{i}: v {:.1} vy {:.1} at {:.1} {:.1} {:.2}, rolled {:.2}, wreck {:?}, flags {}", g.v, g.vy, g.x, g.y, g.z, g.roll.a, g.crash, s.worlds[0].flags) } }
        let g = &s.worlds[0].ego; assert!(most > 1.0 && g.crash.is_none() && g.dent && g.z < 2.5 && g.z > -0.2);
    }
}
