//! What fills the space round the car, drawn as cubes. On the CPU: it is a look at the data, not a picture of the city.
use streetloom::lidar::Voxels;

pub const GRID: Voxels = Voxels { lo: [-32.0, -32.0, -1.0], size: 0.2, n: [320, 320, 32], own: false };
const SKY: [f32; 3] = [30.0, 34.0, 40.0];
/// The car itself is not in the data: a white box in its place.
fn own(p: [i32; 3]) -> bool { let at = |a: usize| GRID.lo[a] + (p[a] as f32 + 0.5) * GRID.size; at(0).abs() < 2.3 && at(1).abs() < 0.95 && at(2) > 0.2 && at(2) < if at(0) > -1.9 && at(0) < 0.9 { 1.5 } else { 0.9 } }
/// The colour of what a ray meets, with darker edges so that the cubes can be told apart.
fn trace(v: &[u8], from: [f32; 3], d: [f32; 3], colour: fn(u8) -> u32) -> [f32; 3] {
    let n = GRID.n.map(|n| n as i32); let (mut near, mut far, mut side) = (0f32, f32::MAX, 2usize); let o: [f32; 3] = std::array::from_fn(|a| (from[a] - GRID.lo[a]) / GRID.size);
    for a in 0..3 { let (p, q) = ((0.0 - o[a]) / d[a], (n[a] as f32 - o[a]) / d[a]); let (p, q) = (p.min(q), p.max(q)); if p > near { (near, side) = (p, a) } far = far.min(q) } if near >= far { return SKY }
    let at: [f32; 3] = std::array::from_fn(|a| o[a] + d[a] * near); let mut c: [i32; 3] = std::array::from_fn(|a| (at[a] as i32).clamp(0, n[a] - 1)); let step = d.map(|v| if v > 0.0 { 1 } else { -1 }); let gap = d.map(|v| (1.0 / v).abs());
    let mut next: [f32; 3] = std::array::from_fn(|a| (c[a] as f32 + if step[a] > 0 { 1.0 } else { 0.0 } - o[a]) / d[a]); let mut t = near;
    loop {
        let k = v[((c[0] * n[1] + c[1]) * n[2] + c[2]) as usize]; let mine = own(c);
        if k != 0 || mine { let rgb = if mine { 0xf0f0f0 } else { colour(k) }; let on = |a: usize| { let f = o[a] + d[a] * t - c[a] as f32; f.min(1.0 - f) }; let edge = on((side + 1) % 3).min(on((side + 2) % 3));
            let light = [0.8, 0.65, 1.0][side] * if edge < 0.06 && t < 260.0 { 0.75 } else { 1.0 } * (0.85 + 0.3 * c[2] as f32 / n[2] as f32); return [16, 8, 0].map(|s| ((rgb >> s & 255) as f32 * light + 14.0).min(255.0)) }
        side = if next[0] < next[1] && next[0] < next[2] { 0 } else if next[1] < next[2] { 1 } else { 2 }; t = next[side]; next[side] += gap[side]; c[side] += step[side]; if c[side] < 0 || c[side] >= n[side] { return SKY }
    }
}
/// `yaw`, `pitch`: where the eye looks, in the car's frame; `away`: how far it is from the car, in metres. Every second pixel is traced.
pub fn draw(v: &[u8], px: &mut [u32], wide: usize, yaw: f64, pitch: f64, away: f64, colour: fn(u8) -> u32) {
    if v.len() < GRID.count() as usize { px.fill(0); return } let ((s, c), (z, l)) = (yaw.sin_cos(), pitch.sin_cos()); let ahead = [c * l, s * l, z]; let right = [s, -c, 0.0]; let up = [-c * z, -s * z, l]; let high = px.len() / wide;
    let from: [f32; 3] = std::array::from_fn(|a| (-ahead[a] * away) as f32 + [0.0, 0.0, 1.0][a]); let lanes = std::thread::available_parallelism().map_or(4, |n| n.get()); let rows = (high.div_ceil(2 * lanes) * 2).max(2);
    std::thread::scope(|job| for (k, part) in px.chunks_mut(rows * wide).enumerate() { job.spawn(move || for (j, two) in part.chunks_mut(2 * wide).enumerate() {
        let y = (high as f64 * 0.5 - (k * rows + 2 * j + 1) as f64) / wide as f64 * 1.2; let (a, b) = two.split_at_mut(wide.min(two.len()));
        for x in (0..wide).step_by(2) { let u = ((x + 1) as f64 / wide as f64 - 0.5) * 1.2; let d: [f32; 3] = std::array::from_fn(|i| { let v = (ahead[i] + right[i] * u + up[i] * y) as f32; if v.abs() < 1e-6 { 1e-6 } else { v } });
            let q = trace(v, from, d, colour).map(|v| v as u32); let q = q[0] << 16 | q[1] << 8 | q[2]; a[x..(x + 2).min(wide)].fill(q); if !b.is_empty() { b[x..(x + 2).min(wide)].fill(q) } }
    }); });
}
