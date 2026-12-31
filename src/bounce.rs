//! Light that reaches a place indirectly: how much of the sky the buildings leave open, and the sun that streets and walls throw back.
//! Worked out once at start on a grid of points over the static scene, from its heights alone, for every sky that has a sun.
use crate::{city::Scene, gpu::{Buf, Gpu, R}, pack::{Lod, Meshlet, Pack, Vertex}, scene::TILE};
use ash::vk;
use bytemuck::{Pod, Zeroable};

/// Points above each other; `GI_Z` in bounce.glsl has their heights.
const LEVELS: usize = 6;
/// Height cells along one side of a grid cell, and the most columns of points.
const FINE: usize = 4; const COLUMNS: f64 = 131072.0;
const NOTHING: f32 = -1e6; pub const SUNS: usize = 4;
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Head { base: u64, data: u64, ground: u64, top: u64, shade: u64, origin: [f32; 2], cell: f32, nx: u32, ny: u32, wrap: u32, slot: [u32; 8], suns: u32, pad: u32, sun: [[f32; 4]; SUNS] }

/// Heights of the ground and of the buildings, in cells of `cell / FINE` metres.
pub struct Field { origin: [f64; 2], cell: f64, n: [usize; 2], wrap: bool, ground: Vec<f32>, top: Vec<f32> }
impl Field {
    pub fn new(pack: &Pack, city: &Scene) -> Field {
        let mats = pack.materials(); let name = |m: u32| &pack.meshes[m as usize].name; let boxy = |m: u32| name(m).starts_with(b"box_") || name(m).starts_with(b"tower_"); let land = |m: u32| name(m).starts_with(b"map_");
        let place = |i: &crate::scene::Instance, p: [f64; 3]| -> [f64; 3] { let r = |k: usize| i.rows[k][0] as f64 * p[0] + i.rows[k][1] as f64 * p[1] + i.rows[k][2] as f64 * p[2] + i.rows[k][3] as f64; [r(0) + (i.tile & 0xffff) as f64 * TILE, r(1) + (i.tile >> 16) as f64 * TILE, r(2)] };
        let (lo, hi) = if city.wrap { ([0.0; 2], [city.side as f64 * TILE; 2]) } else {
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]); for i in city.instances.iter().filter(|i| land(i.mesh) || boxy(i.mesh)) { let m = &pack.meshes[i.mesh as usize]; for c in 0..8 { let p = place(i, std::array::from_fn(|k| (m.lo[k] + if c >> k & 1 == 1 { m.ext[k] } else { 0.0 }) as f64)); for k in 0..2 { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]) } } }
            if lo[0] > hi[0] { ([0.0; 2], [TILE; 2]) } else { (lo, hi) } };
        // A repeating city needs a whole number of cells per tile.
        let cell = if city.wrap { let mut c = 4.0; while (hi[0] / c) * (hi[1] / c) > COLUMNS { c *= 2.0 } c } else { ((hi[0] - lo[0]) * (hi[1] - lo[1]) / COLUMNS).sqrt().max(4.0) };
        let n = [0, 1].map(|k| ((hi[k] - lo[k]) / cell).ceil().max(1.0) as usize); let (w, h, s) = (n[0] * FINE, n[1] * FINE, cell / FINE as f64);
        let (mut ground, mut top) = (vec![NOTHING; w * h], vec![NOTHING; w * h]);
        let (lets, verts, tris): (&[Meshlet], &[Vertex], &[u32]) = (bytemuck::cast_slice(pack.section(1)), bytemuck::cast_slice(pack.section(2)), bytemuck::cast_slice(pack.section(3)));
        // The highest point of a triangle in every cell whose centre it covers.
        let fill = |to: &mut Vec<f32>, t: [[f64; 3]; 3]| { let t = t.map(|p| [(p[0] - lo[0]) / s - 0.5, (p[1] - lo[1]) / s - 0.5, p[2]]); let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]); if area.abs() < 1e-9 { return }
            let r = |k: usize, m: usize| { let v = t.map(|p| p[k]); (v[0].min(v[1]).min(v[2]).ceil() as i64, (v[0].max(v[1]).max(v[2]).floor() as i64).min(if city.wrap { i64::MAX } else { m as i64 - 1 })) }; let ((x0, x1), (y0, y1)) = (r(0, w), r(1, h));
            for y in y0..=y1 { for x in x0..=x1 { if !city.wrap && (x < 0 || y < 0) { continue } let (px, py) = (x as f64, y as f64); let e = |a: usize, b: usize| ((t[b][0] - t[a][0]) * (py - t[a][1]) - (px - t[a][0]) * (t[b][1] - t[a][1])) / area; let (a, b, c) = (e(1, 2), e(2, 0), e(0, 1)); if a.min(b).min(c) < -1e-9 { continue }
                let i = y.rem_euclid(h as i64) as usize * w + x.rem_euclid(w as i64) as usize; to[i] = to[i].max((a * t[0][2] + b * t[1][2] + c * t[2][2]) as f32) } } };
        for i in &city.instances {
            if land(i.mesh) || name(i.mesh).starts_with(b"house_") { let to = if land(i.mesh) { &mut ground } else { &mut top }; let m = &pack.meshes[i.mesh as usize]; let l: Lod = m.lods[0]; for q in &lets[l.first as usize..][..l.count as usize] { for t in &tris[q.tris as usize..][..(q.counts >> 8) as usize] { fill(to, std::array::from_fn(|k| place(i, m.at(verts[(q.verts + (t >> (8 * k) & 255)) as usize].p).map(|v| v as f64)))) } } }
            else if boxy(i.mesh) { let to = if mats[pack.material(i.mesh) as usize].class == 3 { &mut top } else { &mut ground }; let c = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(|c| place(i, [c[0], c[1], 0.5])); fill(to, [c[0], c[1], c[2]]); fill(to, [c[0], c[2], c[3]]) }
        }
        // Cells without ground take that of their nearest neighbour.
        let mut line: std::collections::VecDeque<usize> = (0..w * h).filter(|i| ground[*i] > NOTHING).collect(); if line.is_empty() { ground.fill(0.0) }
        while let Some(i) = line.pop_front() { let (x, y) = (i % w, i / w); for j in [(x > 0).then(|| i - 1), (x + 1 < w).then_some(i + 1), (y > 0).then(|| i - w), (y + 1 < h).then_some(i + w)].into_iter().flatten() { if ground[j] <= NOTHING { ground[j] = ground[i]; line.push_back(j) } } }
        Field { origin: lo, cell, n, wrap: city.wrap, ground, top }
    }
    /// Bytes that stay on the GPU: header, ground height per column, and the light at every point.
    pub fn sizes(&self, suns: usize) -> [u64; 3] { let c = (self.n[0] * self.n[1]) as u64; [size_of::<Head>() as u64, c * 4, c * (LEVELS * (1 + suns)) as u64 * 4] }
    /// `sky`: for every sky the direction to its sun, if there is one. `keep`: buffers of `sizes`. `run` records commands and waits until they are done.
    pub unsafe fn bake(&self, g: &Gpu, layout: vk::PipelineLayout, sky: &[Option<[f64; 3]>], keep: [&Buf; 3], run: &dyn Fn(&dyn Fn(vk::CommandBuffer)) -> R<()>) -> R<()> {
        use vk::{BufferUsageFlags as U, MemoryPropertyFlags as M}; let d = &g.dev; let [head, base, data] = keep; let (w, h) = (self.n[0] * FINE, self.n[1] * FINE);
        let suns: Vec<[f64; 3]> = sky.iter().flatten().copied().collect(); let work = g.buffer((w * h * (2 + suns.len()) * 4) as u64, U::STORAGE_BUFFER | U::TRANSFER_DST, &[M::DEVICE_LOCAL])?; let mut next = 0; let mut slot = [u32::MAX; 8]; for (k, s) in sky.iter().enumerate().take(8) { if s.is_some() { slot[k] = next; next += 1 } }
        let field = (w * h * 4) as u64; let mut hd = Head { base: base.addr, data: data.addr, ground: work.addr, top: work.addr + field, shade: work.addr + 2 * field, origin: self.origin.map(|v| v as f32), cell: self.cell as f32, nx: self.n[0] as u32, ny: self.n[1] as u32, wrap: self.wrap as u32, slot, suns: suns.len() as u32, ..Default::default() };
        for (to, s) in hd.sun.iter_mut().zip(&suns) { *to = [s[0] as f32, s[1] as f32, s[2] as f32, 0.0] }
        let columns: Vec<f32> = (0..self.n[0] * self.n[1]).map(|i| { let (x, y) = (i % self.n[0] * FINE, i / self.n[0] * FINE); (0..FINE * FINE).map(|k| self.ground[(y + k / FINE) * w + x + k % FINE]).sum::<f32>() / (FINE * FINE) as f32 }).collect();
        let up = |to: vk::Buffer, at: u64, v: &[u8]| -> R<()> { let s = g.buffer(v.len() as u64, U::TRANSFER_SRC, &[M::HOST_VISIBLE | M::HOST_COHERENT])?; s.slice::<u8>(v.len()).copy_from_slice(v); run(&|cb| d.cmd_copy_buffer(cb, s.raw, to, &[vk::BufferCopy { src_offset: 0, dst_offset: at, size: v.len() as u64 }]))?; g.free(&s); Ok(()) };
        up(head.raw, 0, bytemuck::bytes_of(&hd))?; up(base.raw, 0, bytemuck::cast_slice(&columns))?; up(work.raw, 0, bytemuck::cast_slice(&self.ground))?; up(work.raw, field, bytemuck::cast_slice(&self.top))?;
        let m = g.shader(include_bytes!("../shaders/street/bounce.comp.spv"))?; let entry = [vk::SpecializationMapEntry { constant_id: 0, offset: 0, size: 4 }];
        for step in 0..2u32 { let v = step.to_ne_bytes(); let sp = vk::SpecializationInfo::default().map_entries(&entry).data(&v); let p = d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&sp))], None).map_err(|e| e.1)?[0];
            let (nx, ny, times) = if step == 0 { (w, h, suns.len()) } else { (self.n[0], self.n[1], LEVELS) };
            // Short pieces, so that no other program on this GPU has to wait long.
            for k in 0..times { run(&|cb| { d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p); let mut pc = [0u8; 24]; pc[..8].copy_from_slice(&head.addr.to_ne_bytes()); pc[8..12].copy_from_slice(&(k as u32).to_ne_bytes()); d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT, 0, &pc); d.cmd_dispatch(cb, nx.div_ceil(8) as u32, ny.div_ceil(8) as u32, 1) })? }
            d.destroy_pipeline(p, None) }
        d.destroy_shader_module(m, None); g.free(&work); Ok(())
    }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn heights_of_the_grid_city() {
        let Ok(p) = Pack::open(std::path::Path::new("assets/city.lsp")) else { return }; let c = crate::city::build(&p, 2, 3).unwrap(); let f = Field::new(&p, &c);
        assert_eq!((f.n, f.cell), ([64, 64], 4.0)); assert!(f.ground.iter().all(|z| z.abs() < 1.0));
        // The middle of every building body is as high as the body.
        let mats = p.materials(); let mut n = 0; for i in &c.instances { let name = &p.meshes[i.mesh as usize].name; if !name.starts_with(b"box_wall") || mats[p.material(i.mesh) as usize].class != 3 { continue }
            let (x, y) = (i.rows[0][3] as f64 + (i.tile & 0xffff) as f64 * TILE, i.rows[1][3] as f64 + (i.tile >> 16) as f64 * TILE); let up = i.rows[2][3] + 0.5 * i.rows[2][2].abs(); n += 1; assert!(f.top[y as usize * f.n[0] * FINE + x as usize] >= up - 0.01) } assert!(n > 10);
        // Every street is free: roads run along the edges of the tiles.
        assert!((0..f.n[0] * FINE).all(|x| f.top[2 * f.n[0] * FINE + x] < 1.0));
    }
}
