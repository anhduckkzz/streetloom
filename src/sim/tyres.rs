//! The ego on real tyres: four wheels that can slide. Forces follow a Magic Formula curve, build up as the tyre rolls, and share one grip limit between
//! steering and braking. Weight moves forward under braking and outward in bends; each wheel has the grip of the ground under it, so braking with one side
//! on ice turns the car, and stability control works against a spin. An engine with six gears drives the front wheels.
use super::*;

pub const MASS: f64 = 1500.0; const INERTIA: f64 = 2400.0; const HALF: f64 = 1.4; const HIGH: f64 = 0.55; const TRACK: f64 = 1.56; const G: f64 = 9.81; const SHAPE: f64 = 1.35; /// Stiffness front and rear: the front gives way first, 1.3 degrees per g.
const STIFF: [f64; 2] = [8.5, 11.5]; /// Metres a tyre rolls until its side force is there.
const ROLLS: f64 = 0.5; /// Gears with the final drive over the wheel radius: 1/m.
const RATIO: [f64; 6] = [45.3, 25.8, 17.1, 13.0, 10.6, 8.8]; const BRAKES: f64 = 9.5;
/// `pedal`: throttle and brake as they have arrived, 0 to 1. `side`: acceleration to the left. `fy`: side forces of the wheels.
#[derive(Clone, Copy, Debug, Default)] pub struct Gear { gear: usize, shift: f64, since: f64, pedal: [f64; 2], side: f64, fy: [f64; 4] }
/// Full torque of a 110 kW petrol engine with a turbocharger, Nm, and what it takes to turn it without fuel.
fn torque(rpm: f64) -> f64 { if rpm < 1750.0 { 250.0 * (0.4 + 0.6 * rpm / 1750.0) } else if rpm < 4200.0 { 250.0 } else if rpm < 6500.0 { 110e3 / (rpm * TAU / 60.0) } else { 0.0 } }
fn drag(rpm: f64) -> f64 { (15.0 + 0.006 * rpm) * ((rpm - 900.0) / 400.0).clamp(0.0, 1.0) }
impl Gear {
    /// Force of the engine on the road at speed `v`, N. An automatic gearbox: 0.2 s without drive when it shifts.
    fn drive(&mut self, v: f64, h: f64) -> f64 {
        let a = self.pedal[0]; let rpm = |g: usize| v * RATIO[g] * 60.0 / TAU; self.since += h; self.shift -= h;
        if self.since > 0.7 { if rpm(self.gear) > 2200.0 + 3700.0 * a && self.gear < 5 { self.gear += 1; (self.since, self.shift) = (0.0, 0.2) } else if self.gear > 0 && rpm(self.gear) < 1000.0 + 1500.0 * a { self.gear -= 1; (self.since, self.shift) = (0.0, 0.2) } }
        if self.shift > 0.0 { return 0.0 } let r = rpm(self.gear); let turns = r.max(900.0 + 900.0 * a); (a * (torque(turns) + drag(r)) - drag(r)) * RATIO[self.gear] * 0.92
    }
}
/// Grip of asphalt: dry, and fully wet with standing water in heavy rain.
pub fn road_grip(wet: f64, rain: f64) -> f64 { 1.0 - 0.3 * wet.clamp(0.0, 1.0) - 0.15 * rain.clamp(0.0, 1.0) }

impl Town {
    pub(super) fn grip(&self, w: &World, x: f64, y: f64) -> f64 { let mut g = w.grip; for p in &w.patches { if wrap(p.x - x, self.size).hypot(wrap(p.y - y, self.size)) < p.r { g = g.min(p.grip) } } g }
    /// One step under `a` (-1 full brake to 1 full throttle) and the wheels turned by `turn` radians. Position is the car's centre.
    pub(super) fn slide(&self, w: &mut World, a: f64, turn: f64, dt: f64) {
        // Low-speed bicycle model in parking gear. Keep collision and route handling in Town::step.
        if w.ego.reverse && w.ego.v <= 0.0 {
            let grip = self.grip(w, w.ego.x, w.ego.y).max(0.0) * G;
            let g = &mut w.ego;
            let v0 = g.v;
            let accel = if a < 0.0 { 2.4 * a - G * g.slope } else { 1.6 + 6.0 * a };
            g.v = (v0 + accel.clamp(-grip, grip) * dt).clamp(-4.0, 0.0);
            let distance = (v0 + g.v) * 0.5 * dt;
            let curvature = turn.tan() / (2.0 * HALF);
            let angle = distance * curvature;
            let mid = g.yaw + angle * 0.5;
            g.x += distance * mid.cos() + HALF * ((g.yaw + angle).cos() - g.yaw.cos());
            g.y += distance * mid.sin() + HALF * ((g.yaw + angle).sin() - g.yaw.sin());
            g.yaw += angle;
            g.acc = (g.v - v0) / dt;
            g.spin = g.v * curvature;
            g.vy = HALF * g.spin;
            g.gear = Gear::default();
            return;
        }
        let n = (dt / 0.002).ceil() as usize; let h = dt / n as f64; let v0 = w.ego.v; if v0 > 1.0 && w.ego.gear.since == 0.0 { w.ego.gear.gear = (0..5).find(|g| v0 * RATIO[*g] * 60.0 / TAU < 2200.0).unwrap_or(5) }
        for _ in 0..n { let g = &w.ego; let (sn, c) = g.yaw.sin_cos(); let mu: [f64; 4] = if w.patches.is_empty() { [w.grip; 4] } else { std::array::from_fn(|i| { let (l, m) = ([HALF, HALF, -HALF, -HALF][i], [TRACK, -TRACK, TRACK, -TRACK][i] * 0.5); self.grip(w, g.x + c * l - sn * m, g.y + sn * l + c * m) }) };
            let mut k = g.gear; for (p, want, lag) in [(0, a.max(0.0), 0.1), (1, (-a).max(0.0), 0.06)] { k.pedal[p] += (want - k.pedal[p]) * h / lag } let (vx, vy, r) = (g.v, g.vy, g.spin); let brake = k.pedal[1] * BRAKES * MASS; let engine = k.drive(vx, h); let air = 0.39 * vx * vx + 0.012 * MASS * G; // and rolling
            // Weight on each wheel, and the grip it gives: a tyre pressed twice as hard holds a little less than twice as much.
            let rest = 0.25 * MASS * G; let (lean, side) = ((g.acc * HIGH * MASS / (4.0 * HALF)).clamp(-0.6 * rest, 0.6 * rest), (k.side * HIGH * MASS / TRACK).clamp(-1.5 * rest, 1.5 * rest)); let load: [f64; 4] = std::array::from_fn(|i| { let f = i < 2; (rest + if f { -lean } else { lean } + if i % 2 == 0 { -side } else { side } * if f { 0.6 } else { 0.4 }).max(0.05 * rest) }); let hold: [f64; 4] = std::array::from_fn(|i| mu[i] * load[i] * (1.08 - 0.08 * load[i] / rest) * if i < 2 { 0.97 } else { 1.0 });
            // Stability control: a car that turns faster than it is steered, or than the road can hold, gets its outer front wheel braked.
            let sure = mu.iter().sum::<f64>() * 0.25 * 0.95 * G / vx.max(1.0); let aim = (vx * turn / (2.0 * HALF + 0.0023 * vx * vx)).clamp(-sure, sure); let more = if vx < 4.0 { 0.0 } else if r > aim.max(0.0) { (r - aim.max(0.0) - 0.05).max(0.0) } else { (r - aim.min(0.0) + 0.05).min(0.0) }; let steady = [(-more * 4e4).max(0.0), (more * 4e4).max(0.0), 0.0, 0.0];
            // The front wheels drive; the brakes are shared by load and never lock (ABS), and the wheels do not spin (traction control).
            let mut fx = [0.0; 4]; for i in 0..4 { let want = if i < 2 { engine * 0.5 } else { 0.0 } - brake * load[i] / (MASS * G) - steady[i]; let most = hold[i] * 0.97; fx[i] = want.clamp(-most, most) } if vx < 0.3 && a <= 0.0 { fx = [0.0; 4] }
            let (sd, cd) = turn.sin_cos(); for i in 0..4 { let f = i / 2; let m = [-0.5, 0.5][i % 2] * TRACK; let angle = (vy + [HALF, -HALF][f] * r).atan2((vx + m * r).max(0.5)) - if f == 0 { turn } else { 0.0 }; let left = (1.0 - (fx[i] / hold[i].max(1.0)).powi(2)).max(0.04).sqrt(); let want = -hold[i] * left * (SHAPE * (STIFF[f] / mu[i].max(0.2).sqrt() * angle).atan()).sin(); k.fy[i] += (want - k.fy[i]) * (h * vx.max(2.0) / ROLLS).min(1.0) } let fy = k.fy;
            let (ff, fr) = ((fx[0] + fx[1], fy[0] + fy[1]), (fx[2] + fx[3], fy[2] + fy[3])); let hill = if vx > 0.05 || a > 0.0 { G * g.slope } else { 0.0 };
            let ax = (ff.0 * cd - ff.1 * sd + fr.0 - air) / MASS - hill; let push = (ff.0 * sd + ff.1 * cd + fr.1) / MASS; let ay = push - if vx > 0.5 { G * g.bank } else { 0.0 }; let spin = (HALF * (ff.0 * sd + ff.1 * cd) - HALF * fr.1 + 0.5 * TRACK * ((fx[1] - fx[0]) * cd + (fy[0] - fy[1]) * sd + fx[3] - fx[2])) / INERTIA; k.side += (push - k.side) * (h / 0.08);
            let mut v = vx + (ax + vy * r) * h; if v < 0.0 || a <= 0.0 && vx < 0.3 { v = (vx - (brake / MASS).max(0.12) * h).max(0.0) }
            // At a crawl a tyre rolls where it points; this fades into the forces between 1 and 3 m/s, forwards or sideways.
            let t = ((v.hypot(vy) - 1.0) / 2.0).clamp(0.0, 1.0); let roll = v * turn.tan() / (2.0 * HALF); let (vy, r) = (t * (vy + (ay - vx * r) * h) + (1.0 - t) * roll * HALF, t * (r + spin * h) + (1.0 - t) * roll);
            let g = &mut w.ego; let yaw = g.yaw + 0.5 * r * h; let (sn, c) = yaw.sin_cos(); g.x += (v * c - vy * sn) * h; g.y += (v * sn + vy * c) * h; g.yaw += r * h; g.acc += (((v - vx) / h) - g.acc) * (h / 0.05).min(1.0); (g.v, g.vy, g.spin, g.gear) = (v, vy, r, k) }
        w.ego.acc = (w.ego.v - v0) / dt
    }
}

#[cfg(test)] mod tests {
    use super::*;
    fn sim(grip: f64, v: f64) -> Sim { let mut s = super::super::tests::plain(1); s.tyres = true; s.worlds[0].grip = grip; s.worlds[0].ego.v = v; s }
    #[test]
    fn parking_gear_is_opt_in_and_brakes_before_forward_drive() {
        let mut s = sim(1., 0.);
        s.worlds[0].cars.clear();
        s.worlds[0].peds.clear();
        for _ in 0..12 { s.step(Some(&[-1., 0.])); }
        assert_eq!(s.worlds[0].ego.v, 0.);
        let start = s.worlds[0].ego.clone();
        s.worlds[0].ego.reverse = true;
        for _ in 0..20 { s.step(Some(&[-1., 0.3])); }
        let g = &s.worlds[0].ego;
        let back = wrap(g.x-start.x,s.town.size)*start.yaw.cos() + wrap(g.y-start.y,s.town.size)*start.yaw.sin();
        assert!(back < -0.9 && g.v < -1. && wrap(g.yaw-start.yaw,TAU) < 0.);
        for _ in 0..12 { s.step(Some(&[1., 0.])); }
        assert_eq!(s.worlds[0].ego.v, 0.);
        s.worlds[0].ego.reverse = false;
        for _ in 0..10 { s.step(Some(&[1., 0.])); }
        assert!(s.worlds[0].ego.v > 0.);
    }
    /// Metres and seconds to a stop, and how far the car turned.
    fn brake(s: &mut Sim) -> (f64, f64, f64) { let (x, y, yaw) = { let g = &s.worlds[0].ego; (g.x, g.y, g.yaw) }; let mut n = 0; while s.worlds[0].ego.v > 0.0 && n < 2000 { s.step(Some(&[-1.0, 0.0])); n += 1 } let g = &s.worlds[0].ego; (wrap(g.x - x, s.town.size).hypot(wrap(g.y - y, s.town.size)), n as f64 * 0.05, (g.yaw - yaw).abs()) }
    #[test] fn stopping_distance_follows_the_grip() { let v: f64 = 25.0; let mut last = 0.0; for mu in [1.0, 0.7, 0.4, 0.15] { let (d, t, turned) = brake(&mut sim(mu, v)); let ideal = { let (mut u, mut x) = (v, 0.0); while u > 0.0 { x += u * 1e-3; u -= (G * mu.min(BRAKES / G) + 0.12 + 2.6e-4 * u * u) * 1e-3 } x + v * 0.06 }; println!("grip {mu}: {d:.1} m in {t:.1} s, physics allows {ideal:.1} m"); assert!(d > ideal * 0.98 && d < ideal * 1.1 && d > last && turned < 0.01); last = d } }
    #[test] fn ice_under_one_side_turns_the_car() { let mut s = sim(1.0, 15.0); let g = s.worlds[0].ego.clone(); let (sn, c) = g.yaw.sin_cos(); s.worlds[0].patches.push(Patch { x: g.x + 500.0 * sn, y: g.y - 500.0 * c, r: 499.9, grip: 0.1 }); for _ in 0..12 { s.step(Some(&[-1.0, 0.0])) } let turned = wrap(s.worlds[0].ego.yaw - g.yaw, TAU); println!("turned {turned:.2} rad to the side that grips"); assert!(turned > 0.05) }
    /// Slowly, both models drive the same circle. Fast on a wet road, the front slides and the circle grows.
    #[test] fn corners() { let radius = |tyres: bool, mu: f64, v: f64, st: f32| { let mut s = sim(mu, v); s.tyres = tyres; let mut sum = (0.0, 0.0); for i in 0..200 { let a = ((v - s.worlds[0].ego.v) * 0.8).clamp(-1.0, 1.0) as f32; let y = s.worlds[0].ego.yaw; s.step(Some(&[a, st])); s.worlds[0].flags = 0; if i > 100 { let g = &s.worlds[0].ego; sum.0 += g.v.hypot(g.vy) * 0.05; sum.1 += wrap(g.yaw - y, TAU).abs() } } sum.0 / sum.1 };
        let (a, b) = (radius(false, 1.0, 4.0, 0.3), radius(true, 1.0, 4.0, 0.3)); let (dry, ice) = (radius(true, 1.0, 10.0, 0.3), radius(true, 0.2, 10.0, 0.3)); println!("radius at 4 m/s: {a:.1} m simple, {b:.1} m on tyres; at 10 m/s: {dry:.1} m dry, {ice:.1} m on ice, physics allows {:.1} m", 100.0 / (0.2 * G)); assert!((a - b).abs() < 0.15 * a && dry < 25.0 && ice > 100.0 / (0.2 * G) * 0.95) }
    /// A 110 kW car of 1500 kg: about 9 s to 100 km/h, a bit over 200 km/h, and it slows down by itself when nobody pushes a pedal.
    #[test] fn engine() { let mut g = Gear::default(); let (mut v, mut t, mut hundred) = (0.0, 0.0, 0.0); g.pedal[0] = 1.0; while t < 120.0 { let f = g.drive(v, 0.002).min(0.45 * MASS * G); v += (f - 0.39 * v * v - 0.012 * MASS * G) / MASS * 0.002; t += 0.002; if v > 27.78 && hundred == 0.0 { hundred = t } } println!("100 km/h after {hundred:.1} s, top {:.0} km/h in gear {}", v * 3.6, g.gear + 1); assert!((7.5..10.5).contains(&hundred) && (190.0..230.0).contains(&(v * 3.6)));
        let mut s = sim(1.0, 20.0); for _ in 0..40 { s.step(Some(&[0.0, 0.0])); s.worlds[0].flags = 0 } let slow = (20.0 - s.worlds[0].ego.v) / 2.0; println!("coasting loses {slow:.2} m/s each second"); assert!((0.2..1.0).contains(&slow)) }
    /// How hard the car can corner: 0.8 to 1 g on dry asphalt, like a family car on the skid pad.
    #[test] fn skid_pad() { let mut best = 0.0f64; for st in [0.05, 0.1, 0.15, 0.2, 0.3] { let mut s = sim(1.0, 20.0); s.worlds[0].cars.clear(); s.worlds[0].peds.clear(); for i in 0..60 { let a = ((20.0 - s.worlds[0].ego.v) * 0.5).clamp(0.0, 1.0) as f32; s.step(Some(&[a, st])); s.worlds[0].flags = 0; let g = &s.worlds[0].ego; if st == 0.3 && i % 10 == 9 { println!("{i}: v {:.1} vy {:.2} turning {:.2} at {:.2} g", g.v, g.vy, g.spin, g.gear.side / G) } if i > 30 { best = best.max(g.v.hypot(g.vy) * g.spin.abs() / G) } } } println!("{best:.2} g"); assert!((0.8..1.02).contains(&best)) }
}
