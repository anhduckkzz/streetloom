//! World state: one shared static city plus per-world dynamic actors and cameras.
//! Every position is stored relative to a 128 m tile, so precision does not depend on map size.
use bytemuck::{Pod, Zeroable};

pub const TILE: f64 = 128.0;
pub const NEAR: f32 = 0.1;

#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Instance { pub rows: [[f32; 4]; 3], pub tile: u32, pub mesh: u32, pub material: u32, pub object_id: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct View {
    pub vp: [[f32; 4]; 4], pub cam: [f32; 4], pub cam_tile: [i32; 4], pub rect: [f32; 4],
    pub planes: [[f32; 4]; 4], pub fwd: [f32; 4], pub ray_x: [f32; 4], pub ray_y: [f32; 4],
}
const _: () = assert!(size_of::<Instance>() == 64 && size_of::<View>() == 224);

#[derive(Clone)] pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed) }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn f(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }
    pub fn range(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.f() }
    pub fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

/// A box: world centre, size and yaw, split into tile + local offset.
pub fn make_box(c: [f64; 3], s: [f64; 3], yaw: f64, object_id: u32) -> Instance {
    let (tx, ty) = ((c[0] / TILE).floor(), (c[1] / TILE).floor());
    let (sn, cs) = yaw.sin_cos();
    Instance {
        rows: [
            [(cs * s[0]) as f32, (-sn * s[1]) as f32, 0.0, (c[0] - tx * TILE) as f32],
            [(sn * s[0]) as f32, (cs * s[1]) as f32, 0.0, (c[1] - ty * TILE) as f32],
            [0.0, 0.0, s[2] as f32, c[2] as f32],
        ],
        tile: tx as u32 | (ty as u32) << 16, mesh: 0, material: 0, object_id,
    }
}

/// A mesh at a world position with uniform scale and yaw. `material` holds the colour seed.
pub fn place(p: [f64; 3], scale: f64, yaw: f64, mesh: u32, object_id: u32) -> Instance {
    let mut i = make_box(p, [scale; 3], yaw, object_id);
    (i.mesh, i.material) = (mesh, object_id);
    i
}

pub const ROAD: f64 = 18.0;
