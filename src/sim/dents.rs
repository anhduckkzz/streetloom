//! What a crash leaves on a body: up to four places where it was pushed in. A place is kept as the plane that pushed, not as moved corners: the same few numbers bend the picture (`bent` in
//! dents.glsl), the shape that LiDAR sees and the outline that collides next, so all three agree, and a kept moment of a world has them too.
use super::{body::{Body, Shape}, *};
use bytemuck::{Pod, Zeroable};

/// Pushed in here. `at`: where the plane touched first, metres ahead and to the left of the middle of the car, a number that makes the folds differ, and how deep it went. `to`: the way it went, half its width, and up to which height.
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)] pub struct Dent { pub at: [f32; 4], pub to: [f32; 4] }
pub type Dents = [Dent; 4];
/// The dents of an actor as the shaders have them. `base`: its own entries in the tables of the triangles that rays meet, see `Rare` in lidar.rs. `reach`: no point has moved farther, 0 for an actor without dents.
#[repr(C)] #[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)] pub struct Damage { pub dents: Dents, pub base: [u32; 2], pub own: u32, pub reach: f32 }
const _: () = assert!(size_of::<Damage>() == 144);
impl Damage { pub fn of(d: &Dents) -> Damage { let deep: f32 = d.iter().map(|d| d.at[3]).sum(); Damage { dents: *d, base: [0; 2], own: 0, reach: if deep > 0.0 { 1.5 * deep + 0.02 } else { 0.0 } } } }

/// So fast a car may hit a wall and keep its shape, m/s, and what every metre of crushing takes on top: at 15.6 m/s (56 km/h) a front gives half a metre, as in the tests of the authorities.
const KEEPS: f64 = 2.2; const PER_METRE: f64 = 27.0;

fn fade(a: f64, b: f64, x: f64) -> f64 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); 1.0 - t * t * (3.0 - 2.0 * t) }
/// Where a point of the body is now. Must do what `bent` in dents.glsl does.
pub fn bent(d: &Dents, p: [f64; 3]) -> [f64; 3] { pushed(d, p, true) }
fn pushed(d: &Dents, p: [f64; 3], folds: bool) -> [f64; 3] {
    let mut out = p; for d in d.iter().filter(|d| d.at[3] > 0.0) { let [x, y, own, deep] = d.at.map(f64::from); let [nx, ny, half, top] = d.to.map(f64::from); let (rx, ry) = (p[0] - x, p[1] - y); let (s, t) = (rx * nx + ry * ny, ry * nx - rx * ny);
        let far = 2.5 * deep + 0.45; let k = (1.0 - s / far).clamp(0.0, 1.2); let here = fade(0.0, 0.25 + 0.9 * deep, t.abs() - half) * fade(top, top + 0.35 + 0.6 * deep, p[2]); if k * here <= 0.0 { continue }
        let fold = if folds { (0.2 * deep).min(0.07) * here * k.min(1.0) } else { 0.0 }; let ridge = 1.0 - (7.0 * s + 2.3 * (3.1 * t + own).sin() + 4.0 * p[2]).sin().abs(); let fine = 1.0 - (17.0 * t + 11.0 * p[2] + 3.0 * (5.0 * s + own).sin()).sin().abs();
        let ahead = deep * k * here + fold * (0.6 * ridge + 0.35 * fine); let aside = 0.4 * fold * (9.0 * p[2] + 5.0 * s + own).sin(); let up = 0.3 * deep * here * (PI * k.min(1.0)).sin() * (1.0 - fade(0.45, 0.8, p[2]));
        out[0] += ahead * nx - aside * ny; out[1] += ahead * ny + aside * nx; out[2] += up } out
}
/// The outline at bumper height, without the folds: bent at every 10 cm, then the 24 corners that matter most.
pub fn outline(d: &Dents, whole: &Shape) -> Shape {
    if d.iter().all(|d| d.at[3] <= 0.0) { return *whole } let mut v: Vec<[f64; 2]> = vec![];
    for i in 0..24 { let (a, b) = (whole[i], whole[(i + 1) % 24]); let n = ((b[0] - a[0]).hypot(b[1] - a[1]) / 0.1).ceil() as usize; for k in 0..n { let f = k as f64 / n as f64; let q = pushed(d, [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, 0.5], false); v.push([q[0], q[1]]) } }
    let area = |v: &[[f64; 2]], i: usize| { let (a, b, c) = (v[(i + v.len() - 1) % v.len()], v[i], v[(i + 1) % v.len()]); ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() };
    let mut w: Vec<f64> = (0..v.len()).map(|i| area(&v, i)).collect(); while v.len() > 24 { let i = (0..w.len()).min_by(|a, b| w[*a].total_cmp(&w[*b])).unwrap(); v.remove(i); w.remove(i); let n = v.len(); for k in [(i + n - 1) % n, i % n] { w[k] = area(&v, k) } }
    std::array::from_fn(|i| v[i.min(v.len() - 1)])
}

/// How far a shape reaches in the direction `u` at `t` metres to the left of it.
pub fn front(s: &Shape, u: [f64; 2], t: f64) -> f64 {
    let at = |p: [f64; 2]| (p[0] * u[0] + p[1] * u[1], p[1] * u[0] - p[0] * u[1]); let mut far = f64::MIN;
    for i in 0..24 { let ((a, b), (c, d)) = (at(s[i]), at(s[(i + 1) % 24])); if t < b.min(d) - 1e-9 || t > b.max(d) + 1e-9 { continue } far = far.max(if (d - b).abs() < 1e-9 { a.max(c) } else { a + (c - a) * ((t - b) / (d - b)).clamp(0.0, 1.0) }) } far
}
/// Where two shapes lie side by side, seen along `u`: the places to the left at which the distance between them can be smallest.
pub fn across(p: &Shape, q: &Shape, u: [f64; 2]) -> Option<([f64; 48], f64, f64)> {
    let t = |p: &[f64; 2]| p[1] * u[0] - p[0] * u[1]; let ends = |s: &Shape| s.iter().map(t).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(v), a.1.max(v))); let ((a, b), (c, d)) = (ends(p), ends(q)); let (lo, hi) = (a.max(c), b.min(d));
    (hi > lo).then(|| (std::array::from_fn(|i| t(if i < 24 { &p[i] } else { &q[i - 24] }).clamp(lo, hi)), lo, hi))
}
/// The distance between two shapes along `u`, for shapes with hollows. None if they would pass each other.
pub fn between(p: &Shape, q: &Shape, u: [f64; 2]) -> Option<f64> { across(p, q, u).map(|(at, ..)| at.iter().map(|t| -front(q, [-u[0], -u[1]], -t) - front(p, u, *t)).fold(f64::MAX, f64::min)) }
/// Has it a hollow of more than a few millimetres?
pub fn hollow(s: &Shape) -> bool { (0..24).any(|i| { let (a, b) = (s[i], s[(i + 1) % 24]); let l = (b[0] - a[0]).hypot(b[1] - a[1]); l > 1e-6 && s.iter().any(|p| { let out = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); out < -0.005 * l }) }) }

/// The bodies met along `n`, from the first to the second, and `lost` joules went into the metal. Each takes its share, and they come as much closer as they gave way.
pub fn crush(a: &mut Body, b: &mut Body, n: [f64; 2], lost: f64, size: f64) {
    let firm = |b: &Body| if b.light == 0.0 { 1e12 } else { 1.0 / b.light }; let (ka, kb) = (firm(a), firm(b)); let d = [wrap(b.o.x - a.o.x, size), wrap(b.o.y - a.o.y, size)];
    let deep = |b: &Body, share: f64| if b.tall <= 0.0 { 0.0 } else { (((2.0 * lost * share * b.light).sqrt() - KEEPS) / PER_METRE).max(0.0) }; let (mut ca, mut cb) = (deep(a, kb / (ka + kb)), deep(b, ka / (ka + kb))); if ca + cb < 0.004 { return }
    let world = |b: &Body, s: &Shape, d: [f64; 2]| -> Shape { let (sn, c) = b.o.yaw.sin_cos(); s.map(|p| [c * p[0] - sn * p[1] + d[0], sn * p[0] + c * p[1] + d[1]]) }; let (p, q) = (world(a, &a.shape, [0.0; 2]), world(b, &b.shape, d)); let back = [-n[0], -n[1]];
    // Where they press on each other once they are that deep in.
    let Some((_, lo, hi)) = across(&p, &q, n) else { return }; let gap = |t: f64| -front(&q, back, -t) - front(&p, n, t); let steps: [f64; 33] = std::array::from_fn(|i| lo + (hi - lo) * i as f64 / 32.0); let least = steps.iter().map(|t| gap(*t)).fold(f64::MAX, f64::min);
    let (mut x, mut y) = (f64::MAX, f64::MIN); for t in steps { if gap(t) < least + ca + cb { (x, y) = (x.min(t), y.max(t)) } } let (mid, half) = (0.5 * (x + y), (0.5 * (y - x)).max(0.1));
    let top = 0.62 * match (a.tall > 0.0, b.tall > 0.0) { (true, true) => a.tall.min(b.tall), (true, false) => a.tall, _ => b.tall };
    for (body, c, n, mid) in [(&mut *a, &mut ca, back, -mid), (&mut *b, &mut cb, n, mid - (d[1] * n[0] - d[0] * n[1]))] { if *c <= 0.0 { continue }
        let (sn, cs) = body.o.yaw.sin_cos(); let u = [n[0] * cs + n[1] * sn, n[1] * cs - n[0] * sn]; let out = [-u[0], -u[1]];
        // A narrow hit goes deeper than a wide one with the same force. Sides have less to give than fronts.
        let wide = body.o.hy * u[0].abs() + body.o.hx * u[1].abs(); *c *= (wide / half.min(wide)).sqrt().min(1.7); let most = 0.8 * u[0].abs() + 0.45 * u[1].abs(); let reach = |s: &Shape| (0..9).map(|i| front(s, out, -(mid + half * (i as f64 / 4.0 - 1.0)))).fold(f64::MIN, f64::max);
        let (was, now) = (reach(&body.whole), reach(&body.shape)); if was == f64::MIN || now == f64::MIN { *c = 0.0; continue } let at = [out[0] * was - u[1] * mid, out[1] * was + u[0] * mid];
        let old = body.dents.iter().position(|d| d.at[3] > 0.0 && (d.to[0] as f64 * u[0] + d.to[1] as f64 * u[1]) > 0.85 && (d.at[0] as f64 - at[0]).hypot(d.at[1] as f64 - at[1]) < 0.7); let before = (was - now).max(0.0); let whole = (if old.is_some() { before } else { 0.0 } + *c).min(most);
        let i = old.or_else(|| body.dents.iter().position(|d| d.at[3] <= 0.0)).unwrap_or_else(|| (0..4).min_by(|i, j| body.dents[*i].at[3].total_cmp(&body.dents[*j].at[3])).unwrap()); let last = body.dents[i]; let half = if old.is_some() { half.max(last.to[2] as f64) } else { half };
        body.dents[i] = Dent { at: [at[0] as f32, at[1] as f32, ((at[0] * 17.0 + at[1] * 31.0).rem_euclid(TAU)) as f32, whole.max(if old.is_some() { last.at[3] as f64 } else { 0.0 }) as f32], to: [u[0] as f32, u[1] as f32, half as f32, top as f32] }; body.shape = outline(&body.dents, &body.whole) }
    let (p, q) = (world(a, &a.shape, [0.0; 2]), world(b, &b.shape, d)); let Some(g) = between(&p, &q, n) else { return }; let k = ((g - 0.01).clamp(0.0, ca + cb)) / (a.light + b.light).max(1e-12);
    (a.o.x, a.o.y) = (a.o.x + n[0] * k * a.light, a.o.y + n[1] * k * a.light); (b.o.x, b.o.y) = (b.o.x - n[0] * k * b.light, b.o.y - n[1] * k * b.light)
}

#[cfg(test)] mod tests {
    use super::{super::body::{boxed, collide, meets}, *};
    fn car(x: f64, y: f64, yaw: f64, v: f64) -> Body { let mut b = Body::new(Obb { x, y, z: 0.0, yaw, hx: 2.3, hy: 0.92 }, boxed(2.3, 0.92), [v * yaw.cos(), v * yaw.sin()], 0.0, 1500.0); b.tall = 1.45; b }
    fn near(a: &Body, b: &Body) -> f64 { let mut least = f64::MAX; let w = |b: &Body| -> Vec<[f64; 2]> { let (s, c) = b.o.yaw.sin_cos(); (0..24).flat_map(|i| (0..8).map(move |k| (i, k as f64 / 8.0))).map(|(i, f)| { let (p, q) = (b.shape[i], b.shape[(i + 1) % 24]); let v = [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f]; [b.o.x + c * v[0] - s * v[1], b.o.y + s * v[0] + c * v[1]] }).collect() }; for p in w(a) { for q in w(b) { least = least.min((p[0] - q[0]).hypot(p[1] - q[1])) } } least }
    /// The authorities' test: 56 km/h into a wall crushes a front by about half a metre, and parking leaves nothing.
    #[test] fn a_front_gives_half_a_metre() { for (v, least, most) in [(1.5, 0.0, 0.0), (6.0, 0.1, 0.2), (15.6, 0.42, 0.56), (40.0, 0.7, 0.81)] { let mut a = car(500.0, 500.0, 0.0, v); let mut w = Body::wall(Obb { x: 502.79, y: 500.0, z: 0.0, yaw: 0.0, hx: 0.5, hy: 5.0 }, boxed(0.5, 5.0)); collide(&mut a, &mut w, 0.05, 1024.0).unwrap(); let d = a.dents[0].at[3]; println!("{v} m/s: {d:.2} m"); assert!((least..=most).contains(&d)); let nose = a.o.x + a.shape.iter().map(|p| p[0]).fold(f64::MIN, f64::max); assert!((nose - 502.29).abs() < 0.03, "{nose}") } }
    /// From every side: both are dented where they met, they touch, and do not overlap.
    #[test] fn dented_cars_touch() { let mut r = Rng::new(8); let (mut n, mut worst) = (0, 0.0f64); for _ in 0..4000 { let (y, w) = (r.range(-3.0, 3.0), r.range(-3.0, 3.0)); let mut a = car(500.0, 500.0, y, r.range(5.0, 25.0)); let mut b = car(500.0 + r.range(-4.5, 4.5), 500.0 + r.range(-4.5, 4.5), w, r.range(0.0, 20.0)); if !meets((&a.o, &a.shape), (&b.o, &b.shape), 1024.0) { continue }
            let old = [a.o, b.o]; let back = |o: &Obb, v: [f64; 2]| Obb { x: o.x - v[0] * 0.05, y: o.y - v[1] * 0.05, ..*o }; if meets((&back(&old[0], a.vel), &a.shape), (&back(&old[1], b.vel), &b.shape), 1024.0) { continue } if collide(&mut a, &mut b, 0.05, 1024.0).is_none() || a.dents[0].at[3] <= 0.05 { continue } n += 1; assert!(!meets((&a.o, &a.shape), (&b.o, &b.shape), 1024.0)); worst = worst.max(near(&a, &b)) }
        println!("{n} crashes, at most {worst:.3} m between them"); assert!(n > 60 && worst < 0.12) }
    /// Nothing turns inside out: along the push the order of the points stays.
    #[test] fn metal_keeps_its_order() { for deep in [0.05f32, 0.2, 0.5, 0.8] { let d = [Dent { at: [2.3, 0.2, 1.0, deep], to: [-1.0, 0.0, 0.5, 0.9] }, Dent::default(), Dent::default(), Dent::default()]; for y in -8..9 { for z in 0..12 { let at = |i: i32| bent(&d, [2.3 - i as f64 * 0.01, y as f64 * 0.1, 0.2 + z as f64 * 0.1])[0]; for i in 0..400 { assert!(at(i + 1) < at(i) + 0.004, "{deep} {y} {z} {i}") } } } } }
}
