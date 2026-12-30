//! What flies about for a moment: water that tyres throw up, smoke of tyres that slide, sparks, and pieces that break off in a crash. Specks change nothing that drives: they are there to be seen,
//! by the cameras (specks.glsl) and by LiDAR, which gets echoes from spray and smoke. They follow from the seed and the steps alone, so a run repeats exactly.
use super::{dents::Dents, tyres, *};
use bytemuck::{Pod, Zeroable};

pub const SPRAY: u8 = 0; pub const SMOKE: u8 = 1; pub const SPARK: u8 = 2; pub const SHARD: u8 = 3;
/// Clouds and solid pieces that one world has at most, and its entries for the shaders: the first one holds how many follow.
const CLOUDS: usize = 192; const PIECES: usize = 127; pub const SPECKS: usize = 1 + CLOUDS + PIECES;
/// So far from the ego there are any, metres.
const FAR: f64 = 75.0;

#[derive(Clone, Copy, Debug)] pub struct Speck { at: [f64; 3], vel: [f64; 3], kind: u8, age: f64, life: f64, size: f64, grow: f64, thick: f64, seed: u32, still: bool }
/// As the shaders have it. `at`: metres in its tile, `size`: of a cloud how far it spreads (one sigma), of a piece half its length. `way`: which way a cloud is drawn out and by how much, the tail of a spark, or the face of a shard.
#[repr(C)] #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)] pub struct Seen { pub at: [f32; 3], pub size: f32, pub way: [f32; 3], pub thick: f32, pub tile: u32, pub seed: u32, pub kind: u32, pub age: f32 }

fn hash(mut n: u32) -> u32 { n = (n ^ 61) ^ (n >> 16); n = n.wrapping_mul(9); n ^= n >> 4; n = n.wrapping_mul(0x27d4_eb2d); n ^ (n >> 15) }
fn noise(x: f64, y: f64) -> f64 {
    let (i, j) = (x.floor(), y.floor()); let f = |t: f64| t * t * (3.0 - 2.0 * t); let (a, b) = (f(x - i), f(y - j)); let h = |k: i64, l: i64| (hash((((i as i64 + k) & 1023) as u32).wrapping_mul(1973).wrapping_add((((j as i64 + l) & 1023) as u32).wrapping_mul(9277))) & 1023) as f64 / 1023.0;
    (h(0, 0) * (1.0 - a) + h(1, 0) * a) * (1.0 - b) + (h(0, 1) * (1.0 - a) + h(1, 1) * a) * b
}
/// How deep the puddle is here, 0 to 1, on a road that is wet all over. The same places as in the picture, see `puddle` in shade.comp.
pub fn puddle(x: f64, y: f64) -> f64 { let (x, y) = (x.rem_euclid(1024.0), y.rem_euclid(1024.0)); let t = ((noise(x * 0.31, y * 0.31) * 0.7 + noise(x * 1.3, y * 1.3) * 0.3 - 0.56) / 0.08).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// How much water a tyre throws up, 0 to 1, by the film on the road, the puddle under it and its speed: hardly any below 20 km/h, then more and more.
fn thrown(damp: f64, pool: f64, v: f64) -> f64 { ((0.30 * damp + 0.70 * damp * pool) * ((v - 5.0) / 22.0).clamp(0.0, 1.2).powf(1.3)).min(1.0) }

/// A vehicle as far as specks go: middle, heading, way of its middle over the ground, half length, half width, height, lies on its side or roof.
struct Mover { at: [f64; 3], yaw: f64, vel: [f64; 2], half: [f64; 2], tall: f64, over: bool, /** How hard its tyres slide, m/s. */ slides: f64, dents: Dents }
impl Mover { fn on(&self, x: f64, y: f64, z: f64) -> [f64; 3] { let (s, c) = self.yaw.sin_cos(); [self.at[0] + c * x - s * y, self.at[1] + s * x + c * y, self.at[2] + z] } }

impl Town {
    fn movers(&self, w: &World, tyres: bool) -> Vec<Option<Mover>> {
        let g = &w.ego; let k = self.cast.cars[0]; let v = self.ego_vel(g); let mut slides: f64 = 0.0;
        if g.crash.is_some() { slides = v[0].hypot(v[1]) } else if tyres && g.v > 2.0 { let u = g.gear.turn.map(|t| t * tyres::WHEEL); if g.gear.on() { slides = u.iter().map(|u| (u - g.v).abs() - 0.12 * g.v).fold(0.0, f64::max) } let (sn, _) = (g.vy.abs() / g.v.max(1.0)).atan().sin_cos(); slides = slides.max(g.v * sn - 0.10 * g.v) }
        let mut all = vec![Some(Mover { at: [g.x, g.y, g.z], yaw: g.yaw, vel: v, half: [0.5 * k.l, 0.5 * k.w], tall: k.h, over: g.roll.a != 0.0, slides, dents: g.dents })];
        for c in &w.cars { all.push(if c.hidden { None } else { let (k, p) = (self.kind(c), self.car_pose(c)); if k.bike.is_some() || self.near(w, p.x, p.y) > FAR { None } else {
            let v = c.drift.map_or([c.v * p.yaw.cos(), c.v * p.yaw.sin()], |d| [d[0], d[1]]); let slides = if c.drift.is_some() { v[0].hypot(v[1]) } else if c.acc < -6.5 { 0.25 * c.v } else { 0.0 };
            Some(Mover { at: [p.x, p.y, p.z], yaw: p.yaw, vel: v, half: [0.5 * k.l, 0.5 * k.w], tall: k.h, over: c.roll.a != 0.0, slides, dents: c.dents }) } }) }
        all
    }
    /// One step of everything that flies, and what this step adds.
    pub(super) fn specks(&self, w: &mut World, dt: f64, tyres: bool) {
        let mut r = Rng::new(w.seed ^ (w.steps as u64) << 32 ^ 0x5BEC); let movers = self.movers(w, tyres); let mut all = std::mem::take(&mut w.specks);
        for s in &mut all { s.age += dt; if s.still { continue } let cloud = s.kind <= SMOKE;
            if cloud { let hold = (-if s.kind == SPRAY { 1.9 } else { 1.4 } * dt).exp(); s.vel[0] *= hold; s.vel[1] *= hold; s.vel[2] = s.vel[2] * hold + if s.kind == SPRAY { -0.9 } else { 0.35 } * dt; s.size += s.grow * dt; s.grow *= (-1.2 * dt).exp(); for k in 0..3 { s.at[k] += s.vel[k] * dt } continue }
            s.vel[2] -= 9.81 * dt; for k in 0..3 { s.at[k] += s.vel[k] * dt } let floor = self.net.stand(s.at[0], s.at[1], s.at[2] + 0.5).unwrap_or(0.0) + 0.004;
            if s.at[2] < floor { s.at[2] = floor; let give = 0.25 + 0.2 * r.f(); s.vel = [s.vel[0] * 0.62, s.vel[1] * 0.62, s.vel[2].abs() * give]; s.seed = s.seed.wrapping_mul(0x9E37_79B1).rotate_left(7); if s.vel[2] < 0.5 && s.vel[0].hypot(s.vel[1]) < 0.5 { s.still = true; s.vel = [0.0; 3] } } }
        all.retain(|s| s.age < s.life && self.near(w, s.at[0], s.at[1]) < FAR + 30.0);
        // Nearest first: where there is no room for more, it is missing far away.
        let mut order: Vec<usize> = (0..movers.len()).filter(|i| movers[*i].is_some()).collect(); order.sort_by(|a, b| { let d = |i: usize| { let m = movers[i].as_ref().unwrap(); self.near(w, m.at[0], m.at[1]) }; d(*a).total_cmp(&d(*b)).then(a.cmp(b)) }); let mut clouds = all.iter().filter(|s| s.kind <= SMOKE).count(); let mut fresh = vec![];
        for i in order { let m = movers[i].as_ref().unwrap(); let v = m.vel[0].hypot(m.vel[1]); let heavy = (m.tall / 1.5).clamp(1.0, 1.9);
            if !m.over && w.damp > 0.05 && v > 5.0 {
                // The wheels behind leave a trail of mist, one cloud for every so many metres; each wheel that goes through a puddle throws up a sheet beside it.
                let every = ((1.5 / (v * dt)).ceil() as u32).max(1); for (j, y) in [(0u32, 1.0), (1, -1.0)] { if (w.steps + i as u32 * 7 + j * every / 2) % every == 0 && clouds < CLOUDS { let p = m.on(-0.62 * m.half[0], y * (m.half[1] - 0.15), 0.25); let s = thrown(w.damp, puddle(p[0], p[1]), v); if s < 0.02 { continue }
                    let back = 0.35 + 0.25 * r.f(); let out = y * r.range(0.1, 0.9); let (sn, c) = m.yaw.sin_cos(); clouds += 1;
                    fresh.push(Speck { at: [p[0], p[1], p[2] + 0.15 * r.f()], vel: [m.vel[0] * back - sn * out, m.vel[1] * back + c * out, r.range(0.5, 1.5) * (0.6 + 0.02 * v) * heavy], kind: SPRAY, age: 0.0, life: r.range(0.9, 1.5), size: 0.20 * heavy, grow: r.range(0.55, 0.85) * heavy, thick: 0.58 * s, seed: r.next() as u32 >> 1 << 1, still: false }) } }
                for (x, y) in [(0.6, 1.0), (0.6, -1.0), (-0.6, 1.0), (-0.6, -1.0)] { let p = m.on(x * m.half[0], y * m.half[1], 0.12); let s = thrown(w.damp, puddle(p[0], p[1]), v); if s < 0.22 || clouds >= CLOUDS || r.f() > 0.75 { continue } let out = y * r.range(1.5, 3.4) * (0.5 + 0.05 * v); let (sn, c) = m.yaw.sin_cos(); clouds += 1;
                    fresh.push(Speck { at: p, vel: [m.vel[0] * 0.55 - sn * out, m.vel[1] * 0.55 + c * out, r.range(1.2, 2.8) * (0.5 + 0.04 * v)], kind: SPRAY, age: 0.0, life: r.range(0.35, 0.6), size: 0.12, grow: 0.9, thick: 1.4 * s, seed: r.next() as u32 | 1, still: false }) } }
            // Rubber burns only on a dry road.
            if !m.over && w.damp < 0.3 && m.slides > 1.0 { for (x, y) in [(0.6, 1.0), (0.6, -1.0), (-0.6, 1.0), (-0.6, -1.0)] { if clouds >= CLOUDS || r.f() > 0.5 { continue } let hot = (m.slides / 9.0).min(1.0); clouds += 1; fresh.push(Speck { at: m.on(x * m.half[0], y * (m.half[1] - 0.12), 0.08), vel: [m.vel[0] * 0.25 + r.range(-0.4, 0.4), m.vel[1] * 0.25 + r.range(-0.4, 0.4), r.range(0.2, 0.7)], kind: SMOKE, age: 0.0, life: r.range(1.3, 2.4), size: 0.13, grow: r.range(0.5, 0.8), thick: 0.55 * hot, seed: r.next() as u32, still: false }) } }
            // Metal on the road.
            if m.over && v > 2.0 { for _ in 0..(1.2 * v).min(14.0) as usize { let p = m.on(r.range(-0.8, 0.8) * m.half[0], r.range(-0.8, 0.8) * m.half[1], 0.05); fresh.push(spark(&mut r, p, m.vel, [0.0, 0.0])) } }
            // A crash: whatever was pushed in since the last step breaks, bends and tears.
            let was = w.marks.get(i).copied().unwrap_or_default(); let deep = |d: &Dents| d.iter().map(|d| d.at[3] as f64).sum::<f64>(); let more = deep(&m.dents) - deep(&was);
            if more > 0.03 { let Some(d) = m.dents.iter().filter(|d| !was.contains(d)).max_by(|a, b| a.at[3].total_cmp(&b.at[3])) else { continue }; let (sn, c) = m.yaw.sin_cos(); let away = [-(c * d.to[0] as f64 - sn * d.to[1] as f64), -(sn * d.to[0] as f64 + c * d.to[1] as f64)]; let wide = (d.to[2] as f64).min(1.0);
                let place = |r: &mut Rng| { let (a, b) = (r.range(-0.9, 0.9) * wide, 0.1 + d.at[3] as f64); m.on(d.at[0] as f64 + d.to[0] as f64 * b - d.to[1] as f64 * a, d.at[1] as f64 + d.to[1] as f64 * b + d.to[0] as f64 * a, r.range(0.35, 0.95)) };
                for k in 0..(18.0 + 130.0 * more).min(64.0) as usize { let p = place(&mut r); let glass = k % 4 != 0; let side = r.range(-2.2, 2.2); let on = r.range(-0.6, 2.4); let keep = r.range(0.35, 1.05); fresh.push(Speck { at: p, vel: [m.vel[0] * keep + away[0] * on - away[1] * side, m.vel[1] * keep + away[1] * on + away[0] * side, r.range(0.3, 3.6)], kind: SHARD, age: 0.0, life: 1e9, size: if glass { r.range(0.005, 0.016) } else { let a = r.f(); 0.012 + 0.06 * a * a * a }, grow: 0.0, thick: if glass { 0.0 } else { 1.0 }, seed: r.next() as u32, still: false }) }
                if more > 0.08 { for _ in 0..(90.0 * more).min(36.0) as usize { let p = place(&mut r); fresh.push(spark(&mut r, p, m.vel, away)) } }
                for _ in 0..(3.0 + 9.0 * more) as usize { if clouds < CLOUDS { clouds += 1; let p = place(&mut r); fresh.push(Speck { at: p, vel: [m.vel[0] * 0.4 + r.range(-0.8, 0.8), m.vel[1] * 0.4 + r.range(-0.8, 0.8), r.range(0.1, 0.9)], kind: SMOKE, age: 0.0, life: r.range(0.8, 1.7), size: 0.16, grow: 0.7, thick: 0.35, seed: r.next() as u32, still: false }) } } }
        }
        all.extend(fresh); let n = all.iter().filter(|s| s.kind > SMOKE).count(); if n > PIECES { let mut drop = n - PIECES; all.retain(|s| { let go = s.kind > SMOKE && drop > 0; drop -= go as usize; !go }) }
        w.specks = all; w.marks.clear(); w.marks.extend(movers.iter().map(|m| m.as_ref().map_or(Default::default(), |m| m.dents)));
    }
}
/// `away`: from the place that was hit.
fn spark(r: &mut Rng, at: [f64; 3], vel: [f64; 2], away: [f64; 2]) -> Speck { let a = r.range(-PI, PI); let v = r.range(1.0, 6.0); Speck { at, vel: [vel[0] * 0.6 + a.cos() * v + away[0] * 2.0, vel[1] * 0.6 + a.sin() * v + away[1] * 2.0, r.range(0.3, 4.2)], kind: SPARK, age: 0.0, life: r.range(0.15, 0.7), size: r.range(0.0012, 0.0026), grow: 0.0, thick: 1.0, seed: r.next() as u32, still: false } }

impl Sim {
    /// What flies in each world, `SPECKS` entries for every one. False if there is nothing anywhere.
    pub fn flying(&self, out: &mut [Seen]) -> bool {
        let size = self.town.size; let mut any = false;
        for (w, out) in self.worlds.iter().zip(out.chunks_exact_mut(SPECKS)) { out[0] = Seen { kind: w.specks.len() as u32, ..Default::default() }; any |= !w.specks.is_empty();
            for (o, s) in out[1..].iter_mut().zip(&w.specks) { let turn = |a: f64| a.rem_euclid(size).min(size - 1e-6); let (x, y) = (turn(s.at[0]), turn(s.at[1])); let (t, u) = ((x / TILE).floor(), (y / TILE).floor()); let v = s.vel; let fast = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt(); let q = s.age / s.life;
                let (way, thick) = match s.kind {
                    SPRAY | SMOKE => { let long = 1.0 + (0.05 * fast).min(0.9); let come = (s.age / 0.10).min(1.0); let d = if fast > 0.1 { v.map(|v| (v / fast * long) as f32) } else { [1.0, 0.0, 0.0] }; (d, s.thick * come * (1.0 - q).powf(1.4)) }
                    SPARK => (v.map(|v| (-v * 0.02) as f32), 1.0 - q * q),
                    // A piece tumbles while it flies and lies flat in the end.
                    _ => { let h = |k: u32| hash(s.seed.wrapping_add(k)) as f64 / u32::MAX as f64; if s.still { ([(0.35 * (h(1) - 0.5)) as f32, (0.35 * (h(2) - 0.5)) as f32, 1.0], s.thick) } else { let a = s.age * (6.0 + 18.0 * h(3)) + TAU * h(1); let b = TAU * h(2); ([(a.sin() * b.cos()) as f32, (a.sin() * b.sin()) as f32, a.cos() as f32], s.thick) } } };
                *o = Seen { at: [(x - t * TILE) as f32, (y - u * TILE) as f32, s.at[2] as f32], size: s.size as f32, way, thick: thick as f32, tile: t as u32 | (u as u32) << 16, seed: s.seed, kind: s.kind as u32, age: s.age as f32 } } }
        any
    }
}

#[cfg(test)] mod tests {
    use super::*;
    fn count(w: &World, k: u8) -> usize { w.specks.iter().filter(|s| s.kind == k).count() }
    /// Nothing flies on a dry road; on a wet one the more the faster, and it settles after the car has stopped.
    #[test] fn spray_needs_water_and_speed() {
        let run = |damp: f64, v: f64| { let mut s = super::super::tests::plain(1); let w = &mut s.worlds[0]; w.cars.clear(); w.peds.clear(); w.damp = damp; let mut most = 0.0f64; for _ in 0..40 { s.worlds[0].ego.v = v; s.step(Some(&[0.0, 0.0])); most = most.max(s.worlds[0].specks.iter().map(|s| s.thick).sum()) } for _ in 0..60 { s.worlds[0].ego.v = 0.0; s.step(Some(&[-1.0, 0.0])) } assert_eq!(count(&s.worlds[0], SPRAY), 0); most };
        let v = [run(0.0, 20.0), run(1.0, 4.0), run(1.0, 12.0), run(1.0, 25.0)]; println!("{v:?}"); assert!(v[0] == 0.0 && v[1] == 0.0 && v[2] > 0.3 && v[3] > 2.0 * v[2]);
    }
    /// A crash leaves pieces that come to rest on the road, and the same ones every time. Traffic does not notice.
    #[test] fn a_crash_leaves_pieces() {
        let run = || { let mut s = super::super::tests::plain(5); let w = &mut s.worlds[0]; w.cars.clear(); w.peds.clear(); let g = &w.ego; let (path, at) = (g.plan[0], g.s + 7.0); w.ego.v = 14.0; let c = Car { path, s: at, next: NONE, free: Some(Pose { slope: 0.0, bank: 0.0, ..s.town.path(path).pose(at) }), ..s.town.blank_car() }; s.worlds[0].cars.push(c); let mut sparks = 0; for _ in 0..100 { s.step(Some(&[0.0, 0.0])); sparks = sparks.max(count(&s.worlds[0], SPARK)) } let w = &s.worlds[0]; let p: Vec<_> = w.specks.iter().filter(|s| s.kind == SHARD).map(|s| (s.at, s.still)).collect(); (sparks, p) };
        let (a, b) = (run(), run()); println!("{} sparks, {} pieces", a.0, a.1.len()); assert!(a.0 > 5 && a.1.len() > 40 && a.1.iter().all(|p| p.1 && p.0[2].abs() < 0.2)); assert!(a == b);
    }
}
