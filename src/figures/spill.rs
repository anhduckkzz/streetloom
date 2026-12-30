//! How people fall, off a bicycle that goes over or on foot: a body of 16 joints with weight, muscles and a road under it, followed once for everybody when the pack is opened. All fall to the left; a fall to the right is its mirror image.
use super::*;

/// Seconds a bicycle has been going over when its rider lets go of it, and until it lies.
pub const LETS_GO: f64 = 0.16; const LANDS: f64 = 0.68;
/// How far over a bicycle is that rests on handlebar and pedal, and how far it is after `t` seconds: slowly at first, like a pole, with a small bounce.
const LAID: f64 = 1.28;
pub fn tip(t: f64) -> f64 { let k = t / LANDS; if k < 1.0 { return LAID * (0.25 * k + 0.75 * k * k) * k } let b = t - LANDS; LAID - 0.13 * (b * 16.0).sin().max(0.0) * (-7.0 * b).exp() * ((b * 16.0) < std::f64::consts::PI) as u32 as f64 }
/// The slide everybody on the ground makes: how much of the full friction there is, `t` seconds after letting go.
pub fn drag(t: f64) -> f64 { ((t - 0.22) / 0.25).clamp(0.0, 1.0) }
/// Where the trunk is at one time, seen from the place on the road that slides along: ahead, left, up. `lo`, `hi`: the room the whole body takes.
#[derive(Clone, Copy, Debug)] pub struct Frame { pub t: f64, pub at: V3, pub r: M3, pub lo: V3, pub hi: V3 }

const HL: usize = 0; const SL: usize = 2; const NK: usize = 4; const HD: usize = 5; const EL: usize = 6; const WL: usize = 8; const KL: usize = 10; const AL: usize = 12; const TL: usize = 14;
const TOP: V3 = [0.03, 0.0, 1.66]; const TOE: V3 = [0.12, 0.13, 0.035];
/// Half the thickness of the body at each joint, and one over its weight.
const ROUND: [f32; 16] = [0.135, 0.135, 0.10, 0.10, 0.06, 0.115, 0.05, 0.05, 0.045, 0.045, 0.065, 0.065, 0.06, 0.06, 0.035, 0.035];
const LIGHT: [f32; 16] = [0.09, 0.09, 0.1, 0.1, 0.2, 0.2, 0.5, 0.5, 0.9, 0.9, 0.22, 0.22, 0.4, 0.4, 0.9, 0.9];
fn mid(a: V3, b: V3) -> V3 { mul(add(a, b), 0.5) }
/// The axes of the trunk: ahead, left, up, as columns.
fn axes(p: &[V3; 16]) -> M3 { let y = unit(add(sub(p[HL], p[HL + 1]), sub(p[SL], p[SL + 1]))); let x = unit(cross(y, sub(mid(p[SL], p[SL + 1]), mid(p[HL], p[HL + 1])))); let z = cross(x, y); std::array::from_fn(|i| [x[i], y[i], z[i]]) }
fn back(m: &M3, v: V3) -> V3 { std::array::from_fn(|j| (0..3).map(|i| m[i][j] * v[i]).sum()) }

/// Seconds after somebody on foot was knocked over or tripped until the road slows them.
const DRAG: f64 = 0.5;
/// The same as `drag` for somebody on foot.
pub fn scrape(t: f64) -> f64 { ((t - DRAG) / 0.2).clamp(0.0, 1.0) }
/// When the frames are taken, for a rider and on foot: close together until the body lies.
fn times(ride: bool) -> Vec<f32> { let (n, step, rest): (usize, f32, &[f32]) = if ride { (19, 0.04, &[0.80, 0.88, 0.98, 1.1, 1.3, 1.55, 1.88]) } else { (19, 0.048, &[0.95, 1.05, 1.2, 1.4, 1.7, 2.1]) }; (0..n).map(|i| i as f32 * step).chain(rest.iter().copied()).collect() }
/// Follows the fall over the left side from the moment of letting go of the bicycle or of losing one's feet. Every frame: the trunk, and all joints seen from it.
fn follow(base: &dyn Fn(V3) -> V3, mount: Option<usize>) -> Vec<(Frame, [V3; 16])> {
    let side = 1f32; let ride = mount.is_some();
    let j = |v: V3| [base(v), base([v[0], -v[1], v[2]])]; let rest: [V3; 16] = { let [a, b, c, d, e, f, g] = [HIP, SHOULDER, ELBOW, WRIST, KNEE, ANKLE, TOE].map(j); [a[0], a[1], b[0], b[1], base(NECK), base(TOP), c[0], c[1], d[0], d[1], e[0], e[1], f[0], f[1], g[0], g[1]] };
    let (pose, _) = riding(mount.unwrap_or(BICYCLE), 1); let b = bones(&pose, base); let mut p: [V3; 16] = std::array::from_fn(|i| { let s = i & 1; match i { NK => b.trunk.at(rest[i]), HD => b.skull.at(rest[i]), 0..=3 => b.trunk.at(rest[i]), EL | 7 => b.arms[s].0.at(rest[i]), WL | 9 => b.arms[s].1.at(rest[i]), KL | 11 => b.legs[s].0.at(rest[i]), AL | 13 => b.legs[s].1.at(rest[i]), _ => b.legs[s].2.at(rest[i]) } });
    // Seen from the bicycle, as it goes over about the line under its wheels.
    let roll = |v: V3, a: f32| { let (s, c) = (a * side).sin_cos(); [v[0], c * v[1] + s * v[2], c * v[2] - s * v[1]] }; let (seat, chest0, grips) = (mid(p[HL], p[HL + 1]), mid(p[SL], p[SL + 1]), [p[WL], p[WL + 1]]); let feet = [p[AL], p[AL + 1]];
    let near = (side < 0.0) as usize; let far = 1 - near; const H: f32 = 1.0 / 480.0; let a0 = tip(LETS_GO) as f32; let turn0 = ((tip(LETS_GO + 0.01) - tip(LETS_GO)) / 0.01) as f32;
    let mut v: [V3; 16] = std::array::from_fn(|i| { let q = roll(p[i], a0); p[i] = q; [0.0, turn0 * side * q[2], -turn0 * side * q[1]] });
    // On foot: the feet are held back and the body goes on over them, sideways and a little ahead.
    if !ride { p = rest; v = p.map(|q| { let k = (q[2] - 0.1).max(0.0); [0.62 * k, 1.15 * k, 0.0] }) }
    let gap = |a: usize, b: usize| len(sub(rest[a], rest[b])); let mut fixed: Vec<(usize, usize, f32)> = vec![]; for a in 0..5 { for b in 0..a { fixed.push((a, b, gap(a, b))) } }
    fixed.push((NK, HD, gap(NK, HD))); for s in 0..2 { for (a, b) in [(SL, EL), (EL, WL), (HL, KL), (KL, AL), (AL, TL)] { fixed.push((a + s, b + s, gap(a + s, b + s))) } }
    // How far apart joints stay that are not bones: necks, ankles, knees and elbows bend only so far, and limbs do not pass through the body.
    let mut range: Vec<(usize, usize, f32, f32)> = vec![(KL, KL + 1, 0.15, 0.95), (AL, AL + 1, 0.13, 1.3), (EL, EL + 1, 0.30, 1.5), (KL, AL + 1, 0.13, 9.0), (KL + 1, AL, 0.13, 9.0), (TL, TL + 1, 0.12, 9.0)];
    for s in 0..2 { let leg = gap(HL, KL) + gap(KL, AL); let arm = gap(SL, EL) + gap(EL, WL); range.extend([(SL + s, HD, 0.88 * gap(SL, HD), 1.14 * gap(SL, HD)), (HL + s, HD, 0.84 * gap(HL, HD), 9.0), (HL + s, AL + s, 0.42 * leg, 0.985 * leg), (SL + s, WL + s, 0.38 * arm, 0.98 * arm), (KL + s, TL + s, 0.86 * gap(KL, TL), 1.14 * gap(KL, TL)), (SL + s, KL + s, 0.36, 9.0), (HL + s, EL + s, 0.17, 0.60), (HL + s, WL + s, 0.17, 9.0), (HD, WL + s, 0.17, 9.0), (HD, EL + s, 0.2, 9.0), (HL + s, KL + 1 - s, 0.27, 9.0)]) }
    let pull = |p: &mut [V3; 16], a: usize, b: usize, want: f32| { let d = sub(p[b], p[a]); let l = len(d).max(1e-6); let k = (l - want) / (l * (LIGHT[a] + LIGHT[b])); p[a] = add(p[a], mul(d, k * LIGHT[a])); p[b] = sub(p[b], mul(d, k * LIGHT[b])) };
    let (mut speed, mut t) = (if ride { 4.5f32 } else { 2.0 }, 0.0f32); let way: [f32; 2] = if ride { [1.0, 0.0] } else { [0.45, 0.89] }; let mut out = vec![]; let times = times(ride); let mut landed = f32::MAX;
    loop {
        if t >= times[out.len()] - 1e-4 {
            let r = axes(&p); let at = mid(p[HL], p[HL + 1]); let mut f = Frame { t: t as f64, at, r, lo: [9.0; 3], hi: [-9.0; 3] }; for (q, w) in p.iter().zip(ROUND) { for a in 0..3 { f.lo[a] = f.lo[a].min(q[a] - w); f.hi[a] = f.hi[a].max(q[a] + w) } } f.lo[2] = 0.0;
            out.push((f, p.map(|q| back(&r, sub(q, at))))); if out.len() == times.len() { return out }
        }
        let slow = (0.6 * 9.81 * if ride { drag(t as f64) } else { scrape(t as f64) } as f32 * H).min(speed); speed -= slow; let old = p; let fall = tip(LETS_GO + t as f64) as f32;
        for i in 0..16 { v[i][0] += slow * way[0]; v[i][1] += slow * way[1]; v[i][2] -= 9.81 * H; p[i] = add(p[i], mul(v[i], H)) }
        // Muscles: they draw a joint towards a place, by a part of the way in each step.
        let mut go = |i: usize, to: V3, k: f32| { let d = sub(to, p[i]); let far = len(d); let k = k * (0.25 / far.max(0.25)); p[i] = add(p[i], mul(d, k)); };
        let fade = |x: f32, from: f32, to: f32| 1.0 - over(x, from, to); let stay = fade(fall, 0.55, 0.95) * ride as u32 as f32;
        if stay > 0.0 { let s = roll(seat, fall); let m = mid(old[HL], old[HL + 1]); for i in [HL, HL + 1] { go(i, add(old[i], sub(s, m)), 0.5 * stay) } let s = roll(chest0, fall * 1.05); let m = mid(old[SL], old[SL + 1]); for i in [SL, SL + 1] { go(i, add(old[i], sub(s, m)), 0.2 * stay) } }
        let hold = fade(fall, 0.25, 0.5) * ride as u32 as f32; if hold > 0.0 { go(WL + far, roll(grips[far], fall), 0.4 * hold); go(AL + far, roll(feet[far], fall), 0.4 * hold) } let hold = fade(t, 0.03, 0.12) * ride as u32 as f32; if hold > 0.0 { go(WL + near, roll(grips[near], fall), 0.4 * hold); go(AL + near, roll(feet[near], fall), 0.4 * hold) }
        let since = t - landed; let brace = if ride { over(t, 0.06, 0.16) } else { over(t, 0.12, 0.35) } * fade(since, 0.0, 0.15); let hips = mid(old[HL], old[HL + 1]); let chest = mid(old[SL], old[SL + 1]);
        if brace > 0.0 { go(WL + near, [chest[0] + 0.22, chest[1] + 0.42 * side, 0.05], 0.045 * brace); if ride { go(AL + near, [hips[0] + 0.12, hips[1] + 0.38 * side, 0.07], 0.02 * brace * fade(fall, 0.4, 0.8)) } }
        // From here on a muscle that moves one part pushes the trunk the other way, and no harder than a muscle can.
        let mut go = |i: usize, to: V3, k: f32| { let d = sub(to, p[i]); let k = k.min(2e-4 / len(d).max(1e-6)); let d = mul(d, k); p[i] = add(p[i], d); let whole: f32 = (0..5).map(|j| 1.0 / LIGHT[j]).sum(); for q in &mut p[..5] { *q = sub(*q, mul(d, 1.0 / (LIGHT[i] * whole))) } };
        // On foot the legs give way only after a moment, and the free arm swings up for balance.
        if !ride { let a = axes(&old); let firm = fade(t, 0.08, 0.28); let down = over(since, 0.0, 0.08) * fade(since, 0.35, 0.8); for s in 0..2 { for (j, k) in [(KL, 0.02), (AL, 0.01)] { let q = add(old[HL + s], turn(&a, sub(rest[j + s], rest[HL + s]))); go(j + s, q, k * firm) } if down > 0.0 { for (j, z) in [(KL, 0.16), (AL, 0.08)] { let q = old[j + s]; if q[2] > z { go(j + s, [q[0], q[1], z], 0.02 * down) } } } let up = over(t, 0.02, 0.15) * fade(t, 0.35, 0.6); if s == far { go(WL + s, add(old[SL + s], turn(&a, [0.24, 0.36 * (1.0 - 2.0 * s as f32), -0.16])), 0.010 * up); go(EL + s, add(old[SL + s], turn(&a, [0.02, 0.25 * (1.0 - 2.0 * s as f32), -0.17])), 0.010 * up) } } }
        // The head is kept off the road until the slide is over; then it goes down on the arm.
        let up = fade(t, 1.0, 1.5); let a = axes(&old); let along = [a[0][2], a[1][2], a[2][2]]; let neck = old[NK]; let want = add(neck, mul(unit(add(along, [0.12, 0.0, 0.55 * up])), 0.17)); go(HD, want, 0.02 * (0.25 + 0.75 * up));
        // Drawn up a little and holding the arm that took the blow.
        let ahead = [a[0][0], a[1][0], a[2][0]]; let curl = over(t, 0.45, 1.0) * over(ahead[2], -0.75, -0.15) * if ride { 1.0 } else { fade(t, 1.0, 1.35) }; if curl > 0.0 { for (s, x, z, k) in [(far, 0.34, -0.22, 0.010), (near, 0.20, -0.36, 0.006)] { let h = old[HL + s]; go(KL + s, add(h, add(mul(ahead, x), mul(along, z))), k * curl) } let hurt = add(old[EL + near], [0.03, -0.05 * side, 0.05]); go(WL + far, hurt, 0.012 * over(t, 0.7, 1.2)) }
        let mut hit = [false; 16];
        for _ in 0..10 {
            for &(a, b, l) in &fixed { pull(&mut p, a, b, l) } for &(a, b, lo, hi) in &range { let l = len(sub(p[a], p[b])); if l < lo { pull(&mut p, a, b, lo) } else if l > hi { pull(&mut p, a, b, hi) } }
            // Knees bend ahead of the leg and elbows behind the arm.
            let m = axes(&p); let ahead = [m[0][0], m[1][0], m[2][0]]; for (a, b, c, sign, least) in [(HL, KL, AL, 1.0, 0.03), (SL, EL, WL, -1.0, 0.01)] { for s in 0..2 { let (a, b, c) = (a + s, b + s, c + s); let d = sign * dot(sub(p[b], mid(p[a], p[c])), ahead); if d < least { let e = mul(ahead, sign * 0.3 * (least - d)); p[b] = add(p[b], e); p[a] = sub(p[a], mul(e, 0.3)); p[c] = sub(p[c], mul(e, 0.5)) } } }
            for i in 0..16 { let deep = ROUND[i] - p[i][2]; if deep > 0.0 { hit[i] = true; if i < 4 && landed > t { landed = t } p[i][2] += deep; let d = [p[i][0] - old[i][0] + speed * H, p[i][1] - old[i][1]]; let l = d[0].hypot(d[1]); let k = (0.6 * deep / l.max(1e-9)).min(1.0); p[i][0] -= d[0] * k; p[i][1] -= d[1] * k } }
        }
        let calm = 1.0 - H * (0.6 + 3.0 * over(since, 0.0, 0.1) + if ride { 7.0 } else { 14.0 } * over(since, 0.35, 0.8) + if ride { 0.0 } else { 120.0 } * over(since, 0.9, 1.1)); for i in 0..16 { v[i] = mul(sub(p[i], old[i]), calm / H); if since > 0.0 { v[i][2] = v[i][2].min(0.5) } if hit[i] { v[i][2] = v[i][2].min(0.05) } let l = len(v[i]); if l > 9.0 { v[i] = mul(v[i], 9.0 / l) } } t += H;
    }
}
/// The frames of one fall for somebody whose body `base` shapes and who is `size` times as large as usual, off a bicycle or on foot.
pub fn frames(child: bool, size: f32, mount: Option<usize>) -> Vec<Frame> { let base: &dyn Fn(V3) -> V3 = if child { &young } else { &|p| p }; follow(base, mount).into_iter().map(|(f, _)| Frame { at: mul(f.at, size), lo: mul(f.lo, size), hi: mul(f.hi, size), ..f }).collect() }
impl Figure {
    /// The body in every frame, seen from its trunk.
    pub(super) fn spilt(&self, base: &dyn Fn(V3) -> V3, mount: Option<usize>) -> Vec<Figure> {
        let j = |v: V3, s: usize| base(if s == 0 { v } else { [v[0], -v[1], v[2]] }); let hips = [HIP[0], 0.0, base(HIP)[2]];
        follow(base, mount).into_iter().map(|(_, p)| {
            let x = [1.0, 0.0, 0.0]; let limb = |a: V3, b: V3, c: V3, k: [V3; 3], old: V3| { let bend = sub(k[1], mid(k[0], k[2])); let bend = if len(bend) < 0.02 { old } else { bend }; (Bone::between(a, b, old, k[0], k[1], bend), Bone::between(b, c, old, k[1], k[2], bend)) };
            let legs = std::array::from_fn(|s| { let (a, b, c) = (j(HIP, s), j(KNEE, s), j(ANKLE, s)); let (up, low) = limb(a, b, c, [p[HL + s], p[KL + s], p[AL + s]], x); (up, low, Bone::between(c, j(TOE, s), sub(b, c), p[AL + s], p[TL + s], sub(p[KL + s], p[AL + s]))) });
            let arms = std::array::from_fn(|s| limb(j(SHOULDER, s), j(ELBOW, s), j(WRIST, s), [p[SL + s], p[EL + s], p[WL + s]], mul(x, -1.0)));
            self.clone().skinned(&Bones { trunk: Bone { r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], from: hips, to: [0.0; 3] }, skull: Bone::between(base(NECK), base(TOP), x, p[NK], p[HD], x), legs, arms }, base)
        }).collect()
    }
}
#[cfg(test)] mod tests {
    use super::*;
    /// Everybody ends on the road, lying, at rest and in one piece, over the side they fell to.
    #[test] fn they_end_on_the_road() { for (_, child) in [(0, false), (1, true)] { for ride in [Some(MOTORBIKE), Some(SCOOTER), Some(BICYCLE), None].into_iter().filter(|r| !child || matches!(r, Some(BICYCLE) | None)) {
        let base: &dyn Fn(V3) -> V3 = if child { &young } else { &|p| p }; let f = follow(base, ride); let world = |k: usize| -> [V3; 16] { f[k].1.map(|q| add(turn(&f[k].0.r, q), f[k].0.at)) }; let n = f.len() - 1; let (a, b) = (world(n - 1), world(n));
        let still = (0..16).map(|i| len(sub(a[i], b[i]))).fold(0.0, f32::max); let high = b.iter().map(|q| q[2]).fold(0.0, f32::max); let low = f.iter().enumerate().flat_map(|(k, _)| { let w = world(k); (0..16).map(move |i| w[i][2] - ROUND[i]) }).fold(9.0, f32::min); println!("child {child} ride {ride:?}: moves {still:.3} m in the last frame, top {high:.2} m, lowest {low:.3}, hips {:.2?}, {:.2?}..{:.2?}", f[n].0.at, f[n].0.lo, f[n].0.hi);
        assert!(still < 0.03 && high < 0.55 && low > -0.02 && f[n].0.at[1] > 0.3); assert!((len(sub(b[HL], b[KL])) - len(sub(base(HIP), base(KNEE)))).abs() < 0.02);
    } } }
}
