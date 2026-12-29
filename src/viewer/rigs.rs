//! The cameras of known datasets, for looking at them side by side. The numbers are those of the Python package.
use streetloom::{engine::Camera, lens::LensCfg};

const TABLE: &str = include_str!("../../python/streetloom/rigs.py");
/// From the middle of the car to its rear axle, where most datasets have their origin.
const AXLE: f64 = -1.4;
pub const NAMES: [(&str, &str); 9] = [("nuplan", "nuPlan"), ("argoverse2", "Argoverse 2"), ("waymo", "Waymo"), ("ncore", "NCore"), ("nuscenes", "nuScenes"), ("kitti360", "KITTI-360"), ("pandaset", "PandaSet"), ("pccr_r1", "PCCR rig 1"), ("pccr_r9", "PCCR rig 9")];
/// Where the picture of a camera is in the window, in pixels.
#[derive(Clone, Debug)] pub struct Tile { pub cam: usize, pub x: usize, pub y: usize, pub w: usize, pub h: usize, pub name: String }

struct Eye { name: String, pos: [f64; 3], turn: [f64; 3], size: [f64; 2], f: f64, c: [f64; 2], k: Vec<f64>, /** Full view in degrees, if it does not fill the picture. */ full: Option<f64> }
fn read(rig: usize) -> Vec<Eye> {
    let text = TABLE.split_once(&format!("\"{}\": \"\"\"", NAMES[rig].0)).and_then(|t| t.1.split_once("\"\"\"")).map_or("", |t| t.0); let axle = if NAMES[rig].0.starts_with("pccr") { 0.0 } else { AXLE };
    text.lines().filter_map(|l| { let mut w = l.split_whitespace(); let name = w.next()?.to_string(); let v = w.map(|a| a.parse::<f64>()).collect::<Result<Vec<_>, _>>().ok()?; // other sensors end with a word
        Some(Eye { name, pos: [v[0] + axle, v[1], v[2]], turn: [v[3], v[4], v[5]], size: [v[6], v[7]], f: v[8], c: [v[9], v[10]], k: v[11..].iter().take(4).copied().collect(), full: v.get(15).copied() }) }).collect()
}
impl Eye {
    /// Full angle, in degrees, that fills the picture up to its farthest corner.
    fn reach(&self) -> f64 {
        let far = [[0.0, 0.0], [self.size[0], 0.0], [0.0, self.size[1]], self.size].iter().map(|p| (p[0] - self.c[0]).hypot(p[1] - self.c[1]) / self.f).fold(0.0, f64::max) * 1.001; let fish = self.k.len() == 4;
        let out = |a: f64| { let t = if fish { a } else { a.tan() }; let q = t * t; t * (1.0 + self.k.iter().rev().fold(0.0, |s, k| (s + k) * q)) }; let mut a = 0.0; while a < if fish { 1.9 } else { 1.48 } && out(a) < far { a += 1e-4 } 2.0 * a.to_degrees()
    }
    fn camera(&self, w: usize, h: usize) -> Camera {
        let s = [w as f64 / self.size[0], h as f64 / self.size[1]]; let plain = self.k.is_empty() && self.c == [self.size[0] * 0.5, self.size[1] * 0.5]; let mut k = [0.0; 6]; k[..self.k.len()].copy_from_slice(&self.k);
        let fov = if plain { 2.0 * (self.size[0] * 0.5 / self.f).atan().to_degrees() } else { self.full.unwrap_or_else(|| self.reach()) };
        Camera { pos: self.pos, yaw: self.turn[0], pitch: self.turn[1], roll: self.turn[2], fov, size: [w as u32, h as u32], lens: (!plain).then(|| LensCfg { kind: if self.k.len() == 4 { 2 } else { 4 }, f: [self.f * s[0], self.f * s[1]], c: [self.c[0] * s[0], self.c[1] * s[1]], k, fov }), ..Default::default() }
    }
}
/// The cameras of a rig and their places in a window: those that look ahead above, the others below, each from left to right as a driver would see them.
pub fn cameras(rig: usize, wide: usize, high: usize) -> (Vec<Camera>, Vec<Tile>) {
    let eyes = read(rig); let mut rows: [Vec<usize>; 2] = Default::default(); for (i, e) in eyes.iter().enumerate() { rows[(e.turn[0].abs() > 75.0) as usize].push(i) }
    let order = |a: &f64, b: &f64| a.partial_cmp(b).unwrap(); rows[0].sort_by(|a, b| order(&eyes[*b].turn[0], &eyes[*a].turn[0])); rows[1].sort_by(|a, b| order(&eyes[*a].turn[0].rem_euclid(360.0), &eyes[*b].turn[0].rem_euclid(360.0)));
    // As many side by side as makes the smallest picture largest.
    let split = |n: usize| -> Vec<Vec<usize>> { rows.iter().flat_map(|r| { let parts = r.len().div_ceil(n).max(1); r.chunks(r.len().div_ceil(parts).max(1)).map(<[usize]>::to_vec).collect::<Vec<_>>() }).collect() };
    let room = |g: &[Vec<usize>]| (wide / g.iter().map(Vec::len).max().unwrap_or(1) - 2, high / g.len() - 2); let scale = |i: usize, c: (usize, usize)| (c.0 as f64 / eyes[i].size[0]).min(c.1 as f64 / eyes[i].size[1]);
    let grid = (1..=eyes.len()).map(split).max_by(|a, b| { let s = |g: &Vec<Vec<usize>>| (0..eyes.len()).map(|i| scale(i, room(g))).sum::<f64>(); order(&s(a), &s(b)) }).unwrap(); let cell = room(&grid);
    let mut size = vec![(0, 0); eyes.len()]; let mut tiles = vec![];
    let tall: Vec<usize> = grid.iter().map(|r| r.iter().map(|&i| (eyes[i].size[1] * scale(i, cell)) as usize & !1).max().unwrap()).collect(); let mut y = (high - tall.iter().sum::<usize>() - 2 * (grid.len() - 1)) / 2;
    for (r, t) in grid.iter().zip(&tall) { let left = (wide - r.len() * (cell.0 + 2)) / 2; for (n, &i) in r.iter().enumerate() { let s = scale(i, cell); let (w, h) = ((eyes[i].size[0] * s) as usize & !1, (eyes[i].size[1] * s) as usize & !1); size[i] = (w, h);
        tiles.push(Tile { cam: i, x: left + n * (cell.0 + 2) + (cell.0 - w) / 2, y: y + (t - h) / 2, w, h, name: eyes[i].name.clone() }) } y += t + 2 }
    (eyes.iter().zip(size).map(|(e, s)| e.camera(s.0, s.1)).collect(), tiles)
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn every_rig_fits_every_window() {
        for (rig, n) in [8, 9, 5, 7, 6, 4, 6, 8, 7].into_iter().enumerate() { for (w, h) in [(320, 180), (1600, 900), (1080, 1920), (3840, 2160)] { let (c, t) = cameras(rig, w, h); assert_eq!((c.len(), t.len()), (n, n), "{}", NAMES[rig].1);
            for (i, a) in t.iter().enumerate() { assert!(a.x + a.w <= w && a.y + a.h <= h && a.w > 30); assert_eq!(c[a.cam].size, [a.w as u32, a.h as u32]); for b in &t[..i] { assert!(a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y) } }
            for a in &c { if let Some(l) = &a.lens { streetloom::lens::Lens::new(l, a.size[0], a.size[1]).unwrap(); } } } }
    }
}
