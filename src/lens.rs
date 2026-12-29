//! Lenses that are not a plain pinhole. The angle a ray makes with the axis is a function of the distance from the picture's centre, kept as a table, so every
//! model costs the same. Such a picture is put together from one or five ordinary views; `faces` finds a set that covers it without losing detail.
use crate::gpu::R;

pub const N: usize = 2048;
/// `kind`: 1 equidistant, 2 Kannala-Brandt (OpenCV's fisheye model), 3 f-theta (angle as a polynomial in pixels), 4 radial distortion of a pinhole (k1, k2, k3), 5 stereographic, 6 equisolid.
/// `f`, `c`: focal lengths and centre in pixels, f = 0 to derive it from the field of view. `fov`: full field of view in degrees; outside it the picture is black.
#[derive(Clone, Copy, Debug)] pub struct LensCfg { pub kind: u32, pub f: [f64; 2], pub c: [f64; 2], pub k: [f64; 6], pub fov: f64 }
/// One ordinary view: axes in the camera's frame (x right, y down, z forward), half its size as a slope, and its pixels.
#[derive(Clone, Debug)] pub struct Face { pub right: [f64; 3], pub down: [f64; 3], pub fwd: [f64; 3], pub tan: [f64; 2], pub px: [u32; 2] }
#[derive(Clone, Debug)] pub struct Lens { pub f: [f64; 2], pub c: [f64; 2], /** Largest distance in the picture and largest angle, both in the units of the tables. */ pub far: f64, pub most: f64, /** Where the tables end, a little past `most`. */ pub end: f64, pub angle: Vec<f32>, pub radius: Vec<f32>, pub faces: Vec<Face> }

fn forward(l: &LensCfg, a: f64) -> f64 { let (k, a2) = (l.k, a * a); match l.kind { 1 => a, 2 => a * (1.0 + a2 * (k[0] + a2 * (k[1] + a2 * (k[2] + a2 * k[3])))), 4 => { let t = a.tan(); let t2 = t * t; t * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * k[2]))) } 5 => 2.0 * (a * 0.5).tan(), _ => 2.0 * (a * 0.5).sin() } }
/// A little past the edge, but not where the curve of a narrow lens has already turned back.
fn end(l: &LensCfg) -> f64 { let most = l.fov.to_radians() * 0.5; let last = (most + 0.15).min(if l.kind == 4 { 1.55 } else { 3.1 }); if l.kind == 3 { return last } let at = |i: usize| most + (last - most) * i as f64 / 400.0; (1..=400).find(|i| forward(l, at(*i)) <= forward(l, at(*i - 1))).map_or(last, |i| at(i - 1).max(most + 1e-6)) }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

impl Lens {
    pub fn new(l: &LensCfg, w: u32, h: u32) -> R<Lens> {
        if !(1..=6).contains(&l.kind) { return Err("unknown lens model".into()) } let limit = if l.kind == 4 { 170.0 } else { 220.0 }; if !(l.fov > 1.0 && l.fov <= limit) { return Err(format!("this lens needs a field of view up to {limit} degrees").into()) }
        let most = l.fov.to_radians() * 0.5; let c = if l.c == [0.0; 2] { [w as f64 * 0.5, h as f64 * 0.5] } else { l.c };
        let mut f = l.f; if l.kind == 3 { f = [1.0; 2] } else if f[0] <= 0.0 { f = [w as f64 * 0.5 / forward(l, most); 2] } else if f[1] <= 0.0 { f[1] = f[0] } if !(f[0].is_finite() && f[0] > 0.0) { return Err("this lens cannot have such a field of view".into()) }
        let far = [[0.0, 0.0], [w as f64, 0.0], [0.0, h as f64], [w as f64, h as f64]].iter().map(|p| ((p[0] - c[0]) / f[0]).hypot((p[1] - c[1]) / f[1])).fold(0.0, f64::max) * 1.01 + 2.0 / f[0].min(f[1]);
        // The angle for each distance and the other way round. A little past the edge both go on, so that differences between neighbours stay sensible there.
        let end = end(l); let poly = |r: f64| l.k.iter().rev().fold(0.0, |s, k| s * r + k); let angle_at = |r: f64| -> f64 { if l.kind == 3 { return poly(r) } let (mut a, mut b) = (0.0, end); if forward(l, b) <= r { return end } for _ in 0..60 { let m = 0.5 * (a + b); if forward(l, m) < r { a = m } else { b = m } } 0.5 * (a + b) };
        let angle: Vec<f64> = (0..N).map(|i| angle_at(far * i as f64 / (N - 1) as f64)).collect(); for (i, v) in angle.windows(2).enumerate() { if v[0] < most && v[1] <= v[0] { return Err(format!("this lens folds back on itself {:.0} pixels from the centre; give it a smaller field of view", far * i as f64 / (N - 1) as f64 * f[0]).into()) } }
        let radius = (0..N).map(|i| { let a = end * i as f64 / (N - 1) as f64; if l.kind != 3 { return forward(l, a) as f32 } let j = angle.partition_point(|v| *v < a).clamp(1, N - 1); let (p, q) = (angle[j - 1], angle[j]); ((j as f64 - 1.0 + ((a - p) / (q - p).max(1e-12)).clamp(0.0, 4.0)) * far / (N - 1) as f64) as f32 }).collect();
        let mut o = Lens { f, c, far, most, end, angle: angle.iter().map(|v| *v as f32).collect(), radius, faces: vec![] }; o.faces = o.cover(w, h)?; Ok(o)
    }
    /// Direction in the camera's frame of a point of the picture, and whether the lens sees it.
    pub fn ray(&self, x: f64, y: f64) -> ([f64; 3], bool) {
        let u = [(x - self.c[0]) / self.f[0], (y - self.c[1]) / self.f[1]]; let r = u[0].hypot(u[1]); let t = r / self.far * (N - 1) as f64; let i = (t as usize).min(N - 2); let a = self.angle[i] as f64 + (self.angle[i + 1] - self.angle[i]) as f64 * (t - i as f64); let s = if r > 1e-9 { a.sin() / r } else { 1.0 }; ([u[0] * s, u[1] * s, a.cos()], a <= self.most)
    }
    /// Where a direction lands in the picture.
    pub fn point(&self, d: [f64; 3], end: f64) -> [f64; 2] { let s = d[0].hypot(d[1]); let a = s.atan2(d[2]); let t = (a / end * (N - 1) as f64).min((N - 1) as f64); let i = (t as usize).min(N - 2); let r = self.radius[i] as f64 + (self.radius[i + 1] - self.radius[i]) as f64 * (t - i as f64); let k = if s > 1e-12 { r / s } else { 0.0 }; [self.c[0] + self.f[0] * d[0] * k, self.c[1] + self.f[1] * d[1] * k] }
    /// Every pixel belongs to the face whose axis is nearest to its ray.
    pub fn owner(faces: &[Face], d: [f64; 3]) -> usize { let mut b = 0; for i in 1..faces.len() { if dot(d, faces[i].fwd) > dot(d, faces[b].fwd) { b = i } } b }
    fn cover(&self, w: u32, h: u32) -> R<Vec<Face>> {
        let face = |right, down, fwd| Face { right, down, fwd, tan: [0.0; 2], px: [0; 2] }; let front = face([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]); let mut sets = vec![vec![front.clone()]];
        for t in (50..=90).step_by(5) { let (s, c) = (t as f64).to_radians().sin_cos(); sets.push(vec![front.clone(), face([c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]), face([c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]), face([1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]), face([1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c])]) }
        let (nx, ny) = ((w / 4).clamp(1, 160), (h / 4).clamp(1, 160)); let mut best: Option<(f64, Vec<Face>)> = None;
        'set: for mut s in sets { let mut fine = vec![0f64; s.len()];
            for j in 0..=ny { for i in 0..=nx { let (x, y) = ((i as f64 / nx as f64 * w as f64).clamp(0.5, w as f64 - 0.5), (j as f64 / ny as f64 * h as f64).clamp(0.5, h as f64 - 0.5)); let (d, ok) = self.ray(x, y); if !ok { continue } let k = Lens::owner(&s, d); let o = &mut s[k];
                let at = |d: [f64; 3]| { let z = dot(d, o.fwd); if z < 0.15 { None } else { Some([dot(d, o.right) / z, dot(d, o.down) / z]) } }; let (Some(p), Some(a), Some(b)) = (at(d), at(self.ray(x + 1.0, y).0), at(self.ray(x, y + 1.0).0)) else { continue 'set };
                let step = (a[0] - p[0]).hypot(a[1] - p[1]).min((b[0] - p[0]).hypot(b[1] - p[1])).max(1e-9); fine[k] = fine[k].max(1.0 / step); for q in 0..2 { o.tan[q] = o.tan[q].max(p[q].abs() + step) } } }
            // A margin for the pixels between those looked at, for the samples within a pixel, and for occlusion near the edge.
            for (o, d) in s.iter_mut().zip(&fine) { for q in 0..2 { o.tan[q] = o.tan[q] * 1.03 + 3.0 / d.max(1.0); o.px[q] = ((2.0 * o.tan[q] * d / 8.0).ceil() as u32 * 8).max(8) } } s.retain(|o| o.tan[0] > 0.0 && o.px[0] > 0); let keep: Vec<Face> = s.iter().zip(&fine).filter(|(_, d)| **d > 0.0).map(|x| x.0.clone()).collect(); if keep.len() < s.len() && !keep.is_empty() { s = keep }
            let cost = s.iter().map(|o| o.px[0] as f64 * o.px[1] as f64).sum::<f64>() * (1.0 + 0.02 * s.len() as f64); if best.as_ref().map_or(true, |b| cost < b.0) { best = Some((cost, s)) } }
        best.map(|b| b.1).ok_or_else(|| "no set of views covers this lens".into())
    }
}

#[cfg(test)] mod tests {
    use super::*;
    fn cases() -> Vec<(LensCfg, u32, u32)> { let l = |kind, fov, k: [f64; 6], f| LensCfg { kind, f: [f; 2], c: [0.0; 2], k, fov };
        vec![(l(1, 190.0, [0.0; 6], 0.0), 1280, 960), (l(1, 180.0, [0.0; 6], 0.0), 800, 800), (l(2, 185.0, [-0.02, 0.004, -0.002, 0.0002, 0.0, 0.0], 330.0), 1280, 966), (l(3, 120.0, [0.0, 0.0011, 0.0, 2e-11, 0.0, 0.0], 0.0), 1920, 1208), (l(4, 100.0, [-0.05, 0.004, 0.0, 0.0, 0.0, 0.0], 0.0), 1600, 900), (l(5, 200.0, [0.0; 6], 0.0), 600, 600), (l(6, 180.0, [0.0; 6], 0.0), 700, 500), (l(1, 70.0, [0.0; 6], 0.0), 640, 360), (l(2, 34.8, [0.231523, -8.797345, 159.221568, -1036.335972, 0.0, 0.0], 3682.88), 1920, 1080)] }
    #[test] fn a_point_comes_back() { for (c, w, h) in cases() { let l = Lens::new(&c, w, h).unwrap(); let mut worst = 0f64; for y in (0..h).step_by(37) { for x in (0..w).step_by(31) { let p = [x as f64 + 0.5, y as f64 + 0.5]; let (d, ok) = l.ray(p[0], p[1]); if !ok { continue } let q = l.point(d, l.end); worst = worst.max((q[0] - p[0]).hypot(q[1] - p[1])) } } assert!(worst < 0.02, "lens {} is off by {worst} px", c.kind) } }
    /// No sample of any pixel may fall outside the view it is looked up in, and views must be at least as fine as the picture.
    #[test] fn views_cover_the_picture() { for (c, w, h) in cases() { let l = Lens::new(&c, w, h).unwrap(); let n: u64 = l.faces.iter().map(|f| f.px[0] as u64 * f.px[1] as u64).sum(); println!("lens {} fov {}: {} views, {:.2} pixels drawn per pixel, {:?}", c.kind, c.fov, l.faces.len(), n as f64 / (w * h) as f64, l.faces.iter().map(|f| f.px).collect::<Vec<_>>());
        for y in 0..h { for x in (y % 3..w).step_by(3) { let (d, ok) = l.ray(x as f64 + 0.5, y as f64 + 0.5); if !ok { continue } let f = &l.faces[Lens::owner(&l.faces, d)]; let at = |x: f64, y: f64| { let d = l.ray(x, y).0; let z = dot(d, f.fwd); assert!(z > 0.05); [dot(d, f.right) / z / f.tan[0], dot(d, f.down) / z / f.tan[1]] };
            for (a, b) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] { let q = at(x as f64 + a, y as f64 + b); assert!(q[0].abs() < 1.0 && q[1].abs() < 1.0, "lens {}: pixel {x},{y} falls outside at {q:?}", c.kind) }
            let (p, q) = (at(x as f64 + 0.5, y as f64 + 0.5), at(x as f64 + 1.5, y as f64 + 0.5)); let step = ((q[0] - p[0]) * 0.5 * f.px[0] as f64).hypot((q[1] - p[1]) * 0.5 * f.px[1] as f64); assert!(step > 0.97, "lens {}: pixel {x},{y} is only {step} wide", c.kind) } } } }
}
