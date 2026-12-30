//! LiDAR and radar by hardware ray queries: one structure for the city, built once, and one for the moving actors, rebuilt every step.
use crate::{city::Scene, gpu::*, pack::*, scene::{Instance, TILE}, sim::dents::{self, Damage, Dents}};
use ash::vk; use bytemuck::{Pod, Zeroable};

/// Traits of a sensor, one bit each. MATERIAL: intensity and chance of a return depend on the surface and the angle. AIR: rain and fog weaken returns and make
/// false ones. SWEEP: the columns are measured one after the other during the step, while everything moves. OWN: a LiDAR sees the car it stands on. BOUNCE: smooth surfaces throw the
/// signal on, so things appear a second time behind them. WAVE: a LiDAR sends cones of light and not rays, and a radar has the errors of a real one.
pub const MATERIAL: u32 = 1; pub const AIR: u32 = 2; pub const SWEEP: u32 = 4; pub const OWN: u32 = 8; pub const BOUNCE: u32 = 16; pub const WAVE: u32 = 32;
/// A LiDAR or radar on the ego. Angles in degrees, yaw and `start` to the left. LiDAR: `beams` are the elevations, from the first row to the last; the columns run
/// clockwise from `start` over `fov`. Radar: `steps` rays in random directions within an elliptical cone, `fov` wide and `tall` high; `beams`: angles off the axis, then as many ranges in metres, for one that sees less far to the sides, or empty.
#[derive(Clone, Debug)] pub struct Ranger { pub radar: bool, pub pos: [f64; 3], pub yaw: f64, pub pitch: f64, pub roll: f64, pub beams: Vec<f32>, pub steps: u32, pub start: f32, pub fov: f32, pub tall: f32, pub range: f32, /** Standard deviation of the range, in metres. */ pub noise: f32, /** Share of returns lost at random. */ pub drop: f32, /** Distance at which half the pulses on a surface that reflects a tenth of the light come back. */ pub reach: f32, pub traits: u32, /** LiDAR: how far each beam points to the right of its column, degrees; empty: not at all. */ pub aside: Vec<f32>, /** Nothing closer is reported, metres. */ pub near: f32, /** Width and height of the cone of light, in thousandths of a radian. */ pub cone: [f32; 2], /** Points per pulse: 1, or 2 for the strongest echo and the last one. */ pub returns: u32, /** Share of the pulses without an echo that report one all the same. */ pub stray: f32, /** Steps in which distances are counted, metres. */ pub grain: f32, /** Error of the direction, degrees. */ pub jitter: f32 }
impl Default for Ranger { fn default() -> Self { Ranger::lidar(1, 1, 0.0, 0.0) } }
impl Ranger {
    pub fn lidar(beams: u32, steps: u32, lower: f32, upper: f32) -> Ranger { Ranger { radar: false, pos: [0.0, 0.0, 1.9], yaw: 0.0, pitch: 0.0, roll: 0.0, beams: (0..beams).map(|b| if beams > 1 { upper + (lower - upper) * b as f32 / (beams - 1) as f32 } else { upper }).collect(), steps, start: 0.0, fov: 360.0, tall: 0.0, range: 100.0, noise: 0.0, drop: 0.0, reach: 100.0, traits: 0, aside: vec![], near: 0.0, cone: [0.0; 2], returns: 1, stray: 0.0, grain: 0.0, jitter: 0.0 } }
    pub fn rays(&self) -> u32 { if self.radar { self.steps } else { self.beams.len() as u32 * self.steps } }
    /// Points of one measurement: of all pulses the first echo, then of all the second.
    pub fn points(&self) -> u32 { self.rays() * self.returns.clamp(1, 2) }
}
/// A grid of cubes round the ego, `size` metres wide, from the corner `lo` in its frame (forward, left, up): what class and object is in each.
#[derive(Clone, Copy, Debug)] pub struct Voxels { pub lo: [f32; 3], pub size: f32, pub n: [u32; 3] }
impl Voxels {
    pub fn count(&self) -> u64 { self.n.iter().map(|n| *n as u64).product() }
    /// Rays per voxel along each axis: 10 cm apart or closer.
    fn sub(&self) -> u32 { (self.size / 0.1 - 1e-3).ceil().max(1.0) as u32 }
    fn rays(&self) -> u64 { let m = self.n.map(|n| n as u64 * self.sub() as u64); m[0] * m[1] + m[0] * m[2] + m[1] * m[2] }
}
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] struct Grid { spots: u64, keys: u64, lo: [f32; 3], size: f32, n: [u32; 3], sub: u32, total: u32, pad: u32 }
/// Where a sensor is in one world: in the city, relative to the world's anchor (what `Pose` holds for that world), its axes, and the same one step ago.
#[derive(Clone, Copy)] pub struct Place { pub at: [f64; 3], pub from: [f64; 3], pub rows: [[f32; 3]; 3], /** Now minus before, and the axes before. */ pub moved: [f32; 3], pub old: [[f32; 3]; 3], /** Extinction per metre, rain, wetness. */ pub air: [f32; 3], pub seed: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] struct Spot { rows: [[f32; 4]; 3], origin: [f32; 4], moving: [f32; 4], old: [[f32; 4]; 3], air: [f32; 3], seed: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] struct Sensor { spots: u64, beams: u64, kind: u32, rays: u32, steps: u32, first: u32, start: f32, fov: f32, tall: f32, range: f32, noise: f32, drop: f32, reach: f32, traits: u32, near: f32, wide: f32, high: f32, stray: f32, grain: f32, jitter: f32, returns: u32, pad: u32 }
/// The moving actors at so many moments of the step, for sensors that sweep.
const SLICES: usize = 6;
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Pose { pub rows: [[f32; 4]; 3], pub origin: [f32; 4], pub moving: [f32; 4] }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] struct Params { still: u64, moving: u64, poses: u64, mats: u64, prims: u64, bases: u64, points: u64, tags: u64, sensors: u64, dt: f32, size: f32, top: f32, slices: f32, grid: u64, tints: u64 }
struct Accel { raw: vk::AccelerationStructureKHR, addr: u64 }
/// Structures share big buffers: hundreds of small allocations cost far more memory than what is in them.
const BLOCK: u64 = 4 << 20;
/// For LiDAR alone, and for sun shadows, which are seen from farther away.
const REACH: [f64; 2] = [230.0, 450.0]; const SPACING: [f64; 2] = [512.0, 1024.0]; // actors this far from the ego take part; distance between worlds in the shared structure
/// Error allowed in the shapes LiDAR sees, in metres.
pub const SHAPE_ERROR: f32 = 0.021;

/// Shapes that are rarely seen and many: riders and people who fall, one mesh for each moment. Their structures are built when they are first needed and take the place of the one that was not needed for the longest time.
struct Rare { shapes: std::collections::HashMap<u32, (Mesh, Vec<Meshlet>, Vec<Vertex>)>, tris: Vec<u32>, clear: Vec<bool>, /** The first entry for them in the tables of solid and of cut-out triangles, and the most triangles of each kind one of them has. */ first: [u32; 2], most: [u32; 2], limit: usize, bytes: u64, slots: Vec<Place3>, stage: Option<Buf>, scratch: Option<Buf>, /** What to build before the next picture. */ todo: Vec<Job>, clock: u64, /** The tables of solid and of cut-out triangles of all meshes, with room for so many rare ones at the end; and the smaller ones they replaced, until their contents are copied. */ tables: [Buf; 2], room: usize, old: Vec<Buf> }
struct Place3 { mesh: u32, /** What crashes did to it. */ dents: Dents, accel: Accel, buf: Buf, used: u64 }
struct Job { slot: usize, at: u64, tris: [u32; 2] }
/// So many of them are kept before one gives way to another.
const KEPT: usize = 8;
const TABLE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw());
impl Rare {
    fn is(name: &[u8]) -> bool { Self::bends(name) || Self::only(name) }
    /// Cars: rare are only those with dents, each of its own.
    fn bends(name: &[u8]) -> bool { name.starts_with(b"car_") }
    fn only(name: &[u8]) -> bool { [&b"fall_"[..], b"spill_", b"ride_"].iter().any(|n| name.starts_with(n)) }
    /// Bytes of one in the staging buffer: corners, solid and cut-out triangles, and where these are.
    fn staged(&self) -> u64 { let (a, b) = (self.most[0] as u64, self.most[1] as u64); ((a + b) * 36 + a * 4 + b * 16 + 8).next_multiple_of(256) }
    /// The structure of a mesh; notes what has to be built. The GPU must be idle.
    unsafe fn slot(&mut self, g: &Gpu, mesh: u32, dents: &Dents) -> R<Option<(u64, [u32; 2])>> {
        if !self.shapes.contains_key(&mesh) { return Ok(None) } if let Some(s) = self.slots.iter_mut().enumerate().find(|(_, s)| s.mesh == mesh && s.dents == *dents) { let (i, s) = s; s.used = self.clock; return Ok(Some((s.accel.addr, [0, 1].map(|p| self.first[p] + i as u32 * self.most[p])))) }
        let old = (0..self.slots.len()).filter(|i| self.slots[*i].used < self.clock).min_by_key(|i| self.slots[*i].used); let i = match old { Some(i) if self.slots.len() >= KEPT.min(self.limit) => i, _ => {
            let buf = g.buffer(self.bytes, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?; let accel = bottom(g.ray.as_ref().unwrap(), &buf, self.bytes)?; self.slots.push(Place3 { mesh, dents: *dents, accel, buf, used: 0 }); self.slots.len() - 1 } };
        (self.slots[i].mesh, self.slots[i].dents, self.slots[i].used) = (mesh, *dents, self.clock); self.todo.push(Job { slot: i, at: 0, tris: [0; 2] }); Ok(Some((self.slots[i].accel.addr, [0, 1].map(|p| self.first[p] + i as u32 * self.most[p]))))
    }
    /// Lays out in host memory what the next picture builds.
    fn prepare(&mut self, g: &Gpu, params: &Buf) -> R<()> {
        for b in self.old.drain(..) { g.free(&b) }
        if self.slots.len() > self.room { self.room = (self.slots.len() * 3 / 2).min(self.limit); let mut size = [4u64, 16]; for p in 0..2 { size[p] *= self.first[p] as u64 + self.room as u64 * self.most[p] as u64 }
            let more = [g.buffer(size[0], TABLE, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?, g.buffer(size[1], TABLE, &[vk::MemoryPropertyFlags::DEVICE_LOCAL])?]; self.old.extend(std::mem::replace(&mut self.tables, more)); let p = &mut params.slice::<Params>(1)[0]; (p.mats, p.prims) = (self.tables[0].addr, self.tables[1].addr) }
        if self.todo.is_empty() { return Ok(()) } let one = self.staged(); let size = one * self.todo.len() as u64;
        if self.stage.as_ref().is_none_or(|b| b.size < size) { if let Some(b) = self.stage.take() { g.free(&b) } self.stage = Some(g.buffer(size.max(4 * one), vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::TRANSFER_SRC, &[vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT])?) }
        let (a, b) = (self.most[0] as usize, self.most[1] as usize); let stage = self.stage.as_ref().unwrap(); let all = stage.slice::<u8>(stage.size as usize);
        for (k, j) in self.todo.iter_mut().enumerate() {
            let (m, lets, verts) = &self.shapes[&self.slots[j.slot].mesh]; let mut t = Soup::default(); t.add(m, lets, verts, &self.tris, &self.clear, &self.slots[j.slot].dents); j.at = k as u64 * one; j.tris = [t.solid.len() as u32, t.prims.len() as u32]; let to = &mut all[j.at as usize..][..one as usize];
            let mut put = |at: usize, d: &[u8]| to[at..at + d.len()].copy_from_slice(d); let n = t.solid.len() * 3; put(0, bytemuck::cast_slice(&t.pos[..n])); put(a * 36, bytemuck::cast_slice(&t.pos[n..])); put((a + b) * 36, bytemuck::cast_slice(&t.solid)); put((a + b) * 36 + a * 4, bytemuck::cast_slice(&t.prims));
            let base = [0, 1].map(|p| self.first[p] + j.slot as u32 * self.most[p]); put((a + b) * 36 + a * 4 + b * 16, bytemuck::cast_slice(&base)) } Ok(())
    }
    /// `tables`: solid triangles, cut-out triangles, and where those of each mesh begin.
    unsafe fn record(&self, g: &Gpu, cb: vk::CommandBuffer, bases: &Buf) {
        let (Some(stage), false) = (&self.stage, self.todo.is_empty()) else { return }; use vk::{AccessFlags2 as A, PipelineStageFlags2 as S}; let (a, b) = (self.most[0] as u64, self.most[1] as u64); let ray = g.ray.as_ref().unwrap();
        let wait = |s: S, x: A| g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2 { src_stage_mask: s, src_access_mask: x, dst_stage_mask: S::ACCELERATION_STRUCTURE_BUILD_KHR | S::COMPUTE_SHADER, dst_access_mask: A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_STORAGE_READ, ..Default::default() }]));
        let tables = [&self.tables[0], &self.tables[1], bases]; for (a, b) in self.old.iter().zip(&self.tables) { g.dev.cmd_copy_buffer(cb, a.raw, b.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: a.size }]) }
        if !self.old.is_empty() { g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2 { src_stage_mask: S::COPY, src_access_mask: A::TRANSFER_WRITE, dst_stage_mask: S::COPY, dst_access_mask: A::TRANSFER_WRITE, ..Default::default() }])) }
        for j in &self.todo { let s = &self.slots[j.slot]; let copy = |from: u64, to: &Buf, at: u64, size: u64| if size > 0 { g.dev.cmd_copy_buffer(cb, stage.raw, to.raw, &[vk::BufferCopy { src_offset: j.at + from, dst_offset: at, size }]) };
            copy((a + b) * 36, tables[0], (self.first[0] as u64 + j.slot as u64 * a) * 4, j.tris[0] as u64 * 4); copy((a + b) * 36 + a * 4, tables[1], (self.first[1] as u64 + j.slot as u64 * b) * 16, j.tris[1] as u64 * 16); if s.dents[0].at[3] <= 0.0 { copy((a + b) * 36 + a * 4 + b * 16, tables[2], s.mesh as u64 * 8, 8) } }
        wait(S::COPY, A::TRANSFER_WRITE);
        for j in &self.todo { let gs = triangles([stage.addr + j.at, stage.addr + j.at + a * 36], j.tris); let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL).flags(flags(true)).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&gs).dst_acceleration_structure(self.slots[j.slot].accel.raw).scratch_data(vk::DeviceOrHostAddressKHR { device_address: self.scratch.as_ref().unwrap().addr.next_multiple_of(g.scratch_align) });
            let rg = j.tris.map(|n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)); ray.cmd_build_acceleration_structures(cb, &[bi], &[&rg]); wait(S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_WRITE_KHR) }
    }
}
/// Triangles for ray tracing: three corners each, the opaque ones of a mesh before those with holes; of each opaque one the material and the way it faces, of each other one texture coordinates too.
#[derive(Default)] struct Soup { pos: Vec<[f32; 3]>, solid: Vec<u32>, prims: Vec<[u32; 4]> }
impl Soup {
    /// Adds some clusters of a mesh, bent by `dents`. `clear`: materials whose texture cuts holes. Returns where its two kinds of triangles begin in the tables, and in `pos` with their number.
    fn add(&mut self, m: &Mesh, lets: &[Meshlet], vs: &[Vertex], ts: &[u32], clear: &[bool], dents: &Dents) -> ([u32; 2], [(u32, u32); 2]) {
        let half = |f: f32| -> u32 { let b = f.to_bits(); let (s, e, m) = (b >> 16 & 0x8000, (b >> 23 & 255) as i32 - 112, b >> 13 & 1023); if e <= 0 { s } else if e >= 31 { s | 0x7bff } else { s | (e as u32) << 10 | m } }; let mut parts = [(0u32, 0u32); 2]; let mut base = [0; 2];
        for pass in 0..2usize { (base[pass], parts[pass].0) = (if pass == 0 { self.solid.len() } else { self.prims.len() } as u32, self.pos.len() as u32);
            for t in lets { if clear[t.material as usize] as usize != pass { continue }
                for tri in &ts[t.tris as usize..][..(t.counts >> 8) as usize] { let v = [0, 1, 2].map(|k| &vs[(t.verts + (tri >> (8 * k) & 255)) as usize]); let mut c = v.map(|v| m.at(v.p)); if dents[0].at[3] > 0.0 { let to = |p: [f32; 3]| dents::bent(dents, p.map(f64::from)).map(|v| v as f32); if t.uv[3] < 0.0 { let mid = [t.uv[0], t.uv[1], t.uv[2]]; let now = to(mid); c = c.map(|p| std::array::from_fn(|k| p[k] + 0.8 * (now[k] - mid[k]))) } else { c = c.map(to) } } self.pos.extend(c); let mut p = [t.material | facing(c) << 12, 0, 0, 0];
                    for k in 0..3 { let uv: [f32; 2] = std::array::from_fn(|a| t.uv[a] + t.uv[a + 2] * v[k].uv[a] as f32 / 65535.0); p[k + 1] = half(uv[0]) | half(uv[1]) << 16 } if pass == 0 { self.solid.push(p[0]) } else { self.prims.push(p) } parts[pass].1 += 1 } } }
        (base, parts)
    }
}
/// The opaque and the cut-out triangles of a shape, whose corners are at these addresses.
fn triangles(at: [u64; 2], n: [u32; 2]) -> [vk::AccelerationStructureGeometryKHR<'static>; 2] { std::array::from_fn(|p| vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::TRIANGLES).flags(if p == 0 { vk::GeometryFlagsKHR::OPAQUE } else { vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION }).geometry(vk::AccelerationStructureGeometryDataKHR { triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default().vertex_format(vk::Format::R32G32B32_SFLOAT).vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: at[p] }).vertex_stride(12).max_vertex((n[p] * 3).max(1) - 1).index_type(vk::IndexType::NONE_KHR) })) }
unsafe fn bottom(ray: &ash::khr::acceleration_structure::Device, buf: &Buf, size: u64) -> R<Accel> { let raw = ray.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buf.raw).size(size).ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL), None)?; Ok(Accel { raw, addr: ray.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw)) }) }

pub struct Lidar { rare: std::cell::RefCell<Rare>, pub sensors: Vec<Ranger>, pub voxels: Option<Voxels>, mark: vk::Pipeline, sweeps: bool, /** Some sensor sees the ego. */ own: bool, spots: Buf, blas: Vec<Option<Accel>>, like: Vec<usize>, still: Accel, moving: Accel, bufs: Vec<Buf>, blocks: Vec<Buf>, inst: Buf, pub poses: Buf, params: Buf, scratch: Buf, /** Points and tags of the sensors, then the voxels if there are any. */ pub out: Vec<Buf>, pub read: Vec<Buf>, pub pipe: vk::Pipeline, actors: u32, worlds: u32, statics: u32, size: f64, shade: bool, active: std::cell::Cell<u32> }

impl Lidar {
    /// `error`: how far the shapes may be from the real ones, in metres.
    pub fn new(g: &Gpu, sensors: &[Ranger], voxels: Option<Voxels>, dt: f64, pack: &Pack, city: &Scene, worlds: u32, actors: u32, export: bool, shade: bool, error: f32, pl: vk::PipelineLayout, run: &dyn Fn(&dyn Fn(vk::CommandBuffer)) -> R<()>) -> R<Lidar> { unsafe {
        use vk::{AccelerationStructureTypeKHR as T, BufferUsageFlags as U, MemoryPropertyFlags as M};
        let ray = g.ray.as_ref().ok_or("LiDAR needs a GPU with ray tracing (VK_KHR_ray_query)")?; let (local, host) = ([M::DEVICE_LOCAL], [M::HOST_VISIBLE | M::HOST_COHERENT]);
        let input = U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | U::STORAGE_BUFFER;
        let (mts, vs, ts, mats): (&[Meshlet], &[Vertex], &[u32], &[Material]) = (bytemuck::cast_slice(pack.section(1)), bytemuck::cast_slice(pack.section(2)), bytemuck::cast_slice(pack.section(3)), bytemuck::cast_slice(pack.section(4)));
        if mats.len() > 4096 { return Err("more than 4096 materials".into()) }
        // Triangles of the finest level that is close enough, opaque ones first, with the material and, where the texture cuts holes, texture coordinates per triangle.
        let clear: Vec<bool> = mats.iter().map(|m| m.flags & 1 != 0).collect(); let mut soup = Soup::default(); let (mut bases, mut geo): (Vec<[u32; 2]>, Vec<[(u32, u32); 2]>) = (vec![], vec![]); let mut shapes = std::collections::HashMap::new(); let mut most = [1u32; 2];
        for (k, m) in pack.meshes.iter().enumerate() { let n = m.lo[3] as usize; let l = (0..n).rev().find(|i| m.lods[*i].err <= error && m.lods[*i].tris > 0).unwrap_or(0); let lets = &mts[m.lods[l].first as usize..][..m.lods[l].count as usize];
            if Rare::is(&m.name) { let (mut own, mut verts, mut n) = (lets.to_vec(), vec![], [0u32; 2]); for t in &mut own { let c = (t.counts & 255) as usize; let from = t.verts as usize; t.verts = verts.len() as u32; verts.extend_from_slice(&vs[from..][..c]); n[clear[t.material as usize] as usize] += t.counts >> 8 } for p in 0..2 { most[p] = most[p].max(n[p]) } shapes.insert(k as u32, (*m, own, verts)); if Rare::only(&m.name) { bases.push([0; 2]); geo.push([(0, 0); 2]); continue } }
            let (base, parts) = soup.add(m, lets, vs, ts, &clear, &Dents::default()); bases.push(base); geo.push(parts) }
        let Soup { pos, mut solid, mut prims } = soup; let limit = if shapes.is_empty() { 0 } else { (worlds * actors) as usize }; let first = [solid.len() as u32, prims.len() as u32]; let room = limit.min(KEPT); solid.resize(solid.len() + room * most[0] as usize, 0); prims.resize(prims.len() + room * most[1] as usize, [0; 4]);
        let up = |data: &[u8], usage: U| -> R<Buf> { let s = g.buffer(data.len() as u64, U::TRANSFER_SRC, &host)?; s.slice::<u8>(data.len()).copy_from_slice(data); let b = g.buffer(data.len() as u64, usage | U::TRANSFER_DST, &local)?; run(&|cb| g.dev.cmd_copy_buffer(cb, s.raw, b.raw, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: data.len() as u64 }]))?; g.free(&s); Ok(b) };
        if prims.is_empty() { prims.push([0; 4]) } if solid.is_empty() { solid.push(0) }
        let (vb, sb, pb, bb) = (up(bytemuck::cast_slice(&pos), input)?, up(bytemuck::cast_slice(&solid), TABLE)?, up(bytemuck::cast_slice(&prims), TABLE)?, up(bytemuck::cast_slice(&bases), U::STORAGE_BUFFER)?);
        let (bytes, work) = { let gs = triangles([0; 2], most); let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(T::BOTTOM_LEVEL).flags(flags(true)).geometries(&gs); let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default(); ray.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &bi, &most, &mut sz); (sz.acceleration_structure_size, sz.build_scratch_size) };
        let rare = Rare { tris: if limit > 0 { ts.to_vec() } else { vec![] }, scratch: if limit > 0 { Some(g.buffer(work + g.scratch_align, U::STORAGE_BUFFER, &local)?) } else { None }, shapes, clear, first, most, limit, bytes, slots: vec![], stage: None, todo: vec![], clock: 0, tables: [sb, pb], room, old: vec![] };
        let al = g.scratch_align; let barrier = |cb| { let m = [vk::MemoryBarrier2 { src_stage_mask: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR, src_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR, dst_stage_mask: vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::COMPUTE_SHADER, dst_access_mask: vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR, ..Default::default() }]; g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&m)) };
        let place = |ty: T, buf: &Buf, at: u64, size: u64| -> R<Accel> { let raw = ray.create_acceleration_structure(&vk::AccelerationStructureCreateInfoKHR::default().buffer(buf.raw).offset(at).size(size).ty(ty), None)?; let addr = ray.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw)); Ok(Accel { raw, addr }) };
        let store = |size: u64| g.buffer(size, U::ACCELERATION_STRUCTURE_STORAGE_KHR, &local); let mut blocks: Vec<Buf> = vec![]; let mut used_up = 0u64;
        // The compacted copy of a structure, in a block with others or, if large, on its own.
        let mut compact = |ty: T, big: &Accel, blocks: &mut Vec<Buf>| -> R<Accel> {
            let qp = g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(1), None)?; run(&|cb| { g.dev.cmd_reset_query_pool(cb, qp, 0, 1); ray.cmd_write_acceleration_structures_properties(cb, &[big.raw], vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qp, 0) })?;
            let mut c = [0u64]; g.dev.get_query_pool_results(qp, 0, &mut c, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?; g.dev.destroy_query_pool(qp, None); let size = c[0].next_multiple_of(256);
            let small = if size > BLOCK / 4 { blocks.insert(0, store(size)?); if blocks.len() == 1 { used_up = BLOCK } place(ty, &blocks[0], 0, c[0])? } else { if blocks.is_empty() || used_up + size > BLOCK { blocks.push(store(BLOCK)?); used_up = 0 } used_up += size; place(ty, blocks.last().unwrap(), used_up - size, c[0])? };
            run(&|cb| { ray.cmd_copy_acceleration_structure(cb, &vk::CopyAccelerationStructureInfoKHR::default().src(big.raw).dst(small.raw).mode(vk::CopyAccelerationStructureModeKHR::COMPACT)); barrier(cb) })?; Ok(small) };
        // One bottom-level structure per mesh, compacted.
        let mut used = vec![false; pack.meshes.len()]; for i in &city.instances { used[i.mesh as usize] = true } for (i, m) in pack.meshes.iter().enumerate() { let n = &m.name; used[i] |= n.starts_with(b"car_") || n.starts_with(b"ped_") || n.starts_with(b"half_") || n.starts_with(b"tl_") || n.starts_with(b"bike_") || n.starts_with(b"boat_") }
        // Meshes that differ only in their materials share one structure.
        let mut same = std::collections::HashMap::new(); let like: Vec<usize> = pack.meshes.iter().enumerate().map(|(k, m)| if !used[k] || m.lods[0].tris == 0 { k } else { let l = &mts[m.lods[0].first as usize]; *same.entry((l.verts, l.tris, m.lods[0].tris, geo[k][0].1, geo[k][1].1)).or_insert(k) }).collect();
        let mut blas: Vec<Option<Accel>> = vec![]; for (k, parts) in geo.iter().enumerate() { if like[k] != k || !used[k] || parts[0].1 + parts[1].1 == 0 { blas.push(None); continue }
            let gs = triangles([vb.addr + parts[0].0 as u64 * 12, vb.addr + parts[1].0 as u64 * 12], [parts[0].1, parts[1].1]);
            let mut bi = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(T::BOTTOM_LEVEL).flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::LOW_MEMORY | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&gs);
            let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default(); ray.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &bi, &[parts[0].1, parts[1].1], &mut sz);
            let bb = store(sz.acceleration_structure_size)?; let big = place(T::BOTTOM_LEVEL, &bb, 0, sz.acceleration_structure_size)?; let sc = g.buffer(sz.build_scratch_size + al, U::STORAGE_BUFFER, &local)?; bi = bi.dst_acceleration_structure(big.raw).scratch_data(vk::DeviceOrHostAddressKHR { device_address: sc.addr.next_multiple_of(al) });
            let rg: Vec<_> = (0..2).map(|p| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(parts[p].1)).collect(); run(&|cb| { ray.cmd_build_acceleration_structures(cb, &[bi], &[&rg]); barrier(cb) })?;
            blas.push(Some(compact(T::BOTTOM_LEVEL, &big, &mut blocks)?)); ray.destroy_acceleration_structure(big.raw, None); g.free(&bb); g.free(&sc) }
        let top = city.instances.iter().map(|o| { let m = &pack.meshes[o.mesh as usize]; let r = o.rows[2]; r[3] + (0..3).map(|a| (r[a] * m.lo[a]).max(r[a] * (m.lo[a] + m.ext[a]))).sum::<f32>() }).fold(10.0, f32::max) + 0.1;
        let list: Vec<_> = city.instances.iter().enumerate().filter_map(|(i, o)| blas[like[o.mesh as usize]].as_ref().map(|b| instance(o, [(o.tile & 0xffff) as f64 * TILE, (o.tile >> 16) as f64 * TILE], i as u32, b.addr))).collect();
        let bytes = |v: &[vk::AccelerationStructureInstanceKHR]| std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 64).to_vec(); let ib = up(&bytes(&list), input)?;
        let sizes = |n: u32, fast: bool| { let gs = [tlas_geometry(0)]; let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(T::TOP_LEVEL).flags(flags(fast)).geometries(&gs); let mut sz = vk::AccelerationStructureBuildSizesInfoKHR::default(); ray.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &bi, &[n], &mut sz); (sz.acceleration_structure_size, sz.build_scratch_size) };
        let n = list.len() as u32; let (a, s) = sizes(n, false); let bb2 = store(a)?; let big = place(T::TOP_LEVEL, &bb2, 0, a)?; let sc = g.buffer(s + al, U::STORAGE_BUFFER, &local)?; run(&|cb| { build_tlas(ray, cb, big.raw, ib.addr, n, sc.addr.next_multiple_of(al), false); barrier(cb) })?; let still = compact(T::TOP_LEVEL, &big, &mut blocks)?; ray.destroy_acceleration_structure(big.raw, None); g.free(&bb2); g.free(&sc); g.free(&ib); g.free(&vb);
        let sweeps = sensors.iter().any(|s| s.traits & SWEEP != 0); let total = (worlds * actors).max(1) * if sweeps { 1 + SLICES as u32 } else { 1 }; let (a, s) = sizes(total, true); let mb = store(a)?; let moving = place(T::TOP_LEVEL, &mb, 0, a)?; blocks.push(mb); let scratch = g.buffer(s + al, U::STORAGE_BUFFER, &local)?; let inst = g.buffer(total as u64 * 64, input, &host)?;
        let poses = g.buffer(worlds as u64 * 80, U::STORAGE_BUFFER, &host)?; let rays = worlds as u64 * sensors.iter().map(|s| s.points() as u64).sum::<u64>(); if rays > 1 << 28 { return Err("too many LiDAR and radar rays".into()) }
        let angles: Vec<f32> = sensors.iter().flat_map(|s| s.beams.iter().enumerate().map(|(i, a)| if s.radar && i >= s.beams.len() / 2 { *a } else { a.to_radians() }).chain((0..if s.radar { 0 } else { s.beams.len() }).map(|i| s.aside.get(i).map_or(0.0, |a| a.to_radians())))).collect(); let spots = g.buffer((worlds as usize * (sensors.len() + 1) * size_of::<Spot>()) as u64, U::STORAGE_BUFFER, &host)?; let ab = up(bytemuck::cast_slice(if angles.is_empty() { &[0f32][..] } else { &angles }), U::STORAGE_BUFFER)?;
        let (mut row, mut first) = (0u64, 0u32); let table: Vec<Sensor> = sensors.iter().enumerate().map(|(k, s)| { let o = Sensor { spots: spots.addr + (k * worlds as usize * size_of::<Spot>()) as u64, beams: ab.addr + row * 4, kind: s.radar as u32, rays: s.rays(), steps: s.steps, first, start: if s.radar { (s.beams.len() / 2) as f32 } else { s.start.to_radians() }, fov: s.fov.to_radians(), tall: s.tall.to_radians(), range: s.range, noise: s.noise, drop: s.drop, reach: s.reach, traits: s.traits, near: s.near, wide: s.cone[0] * 1e-3, high: s.cone[1] * 1e-3, stray: s.stray, grain: s.grain, jitter: s.jitter.to_radians(), returns: s.points() / s.rays().max(1), pad: 0 }; row += s.beams.len() as u64 * if s.radar { 1 } else { 2 }; first += worlds * s.points(); o }).collect(); let tb = up(if table.is_empty() { &[0u8; 96] } else { bytemuck::cast_slice(&table) }, U::STORAGE_BUFFER)?; let ou = U::STORAGE_BUFFER | U::TRANSFER_SRC; let mk = |s: u64| if export { g.buffer_shared(s, ou) } else { g.buffer(s, ou, &local) }; let mut out = vec![mk(rays * 16)?, mk(rays * 8)?];
        let cached = [M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED, M::HOST_VISIBLE | M::HOST_COHERENT]; let mut read = vec![g.buffer(rays * 16, U::TRANSFER_DST, &cached)?, g.buffer(rays * 8, U::TRANSFER_DST, &cached)?]; let tints = up(bytemuck::cast_slice(&pack.means()), U::STORAGE_BUFFER)?; let tints_at = tints.addr; let mut bufs = vec![bb, ab, tb, tints];
        let grid = if let Some(v) = &voxels { if !(v.size > 0.0 && v.size.is_finite()) || v.count() == 0 || v.count() * worlds as u64 > 1 << 28 || v.rays() > 1 << 28 { return Err("that many voxels do not work: at most 268 million in all worlds together".into()) }
            let total = v.count() * worlds as u64; let size = total * 4 + total.next_multiple_of(4); let ou = ou | U::TRANSFER_DST; out.push(if export { g.buffer_shared(size, ou)? } else { g.buffer(size, ou, &local)? }); read.push(g.buffer(size, U::TRANSFER_DST, &cached)?);
            let b = up(bytemuck::bytes_of(&Grid { spots: spots.addr + (sensors.len() * worlds as usize * size_of::<Spot>()) as u64, keys: out[2].addr, lo: v.lo, size: v.size, n: v.n, sub: v.sub(), total: total as u32, pad: 0 }), U::STORAGE_BUFFER)?; bufs.push(b); bufs.last().unwrap().addr } else { 0 };
        let params = g.buffer(size_of::<Params>() as u64, U::STORAGE_BUFFER, &host)?; params.slice::<Params>(1)[0] = Params { still: still.addr, moving: moving.addr, poses: poses.addr, mats: rare.tables[0].addr, prims: rare.tables[1].addr, bases: bufs[0].addr, points: out[0].addr, tags: out[1].addr, sensors: bufs[2].addr, dt: dt as f32, size: if city.wrap { city.side as f32 * TILE as f32 } else { 0.0 }, top, slices: SLICES as f32, grid, tints: tints_at };
        let compute = |code: &[u8]| -> R<vk::Pipeline> { let m = g.shader(code)?; let pipe = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().layout(pl).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"))], None).map_err(|e| e.1)?[0]; g.dev.destroy_shader_module(m, None); Ok(pipe) };
        let (pipe, mark) = (compute(include_bytes!("../shaders/street/lidar.comp.spv"))?, compute(include_bytes!("../shaders/street/voxel.comp.spv"))?);
        Ok(Lidar { rare: rare.into(), sensors: sensors.to_vec(), voxels, mark, sweeps, own: sensors.iter().any(|s| s.traits & OWN != 0), spots, blas, like, still, moving, bufs, blocks, inst, poses, params, scratch, out, read, pipe, actors, worlds, statics: city.instances.len() as u32, size: if city.wrap { city.side as f64 * TILE } else { 0.0 }, shade, active: 0.into() })
    } }
    /// `anchor`: per world, position of the ego in the city; instance 0 of each world is the ego, which its own sensors do not see. `before`: rows of all actors one
    /// step ago, relative to the tile they are in now. `places`: per sensor and world.
    pub fn update(&self, g: &Gpu, dynamic: &[Instance], damage: &mut [Damage], before: &[[[f32; 4]; 3]], anchor: &[[f64; 3]], places: &[Place]) -> R<()> {
        let mut rare = self.rare.borrow_mut(); rare.clock += 1; rare.todo.clear();
        let out = unsafe { std::slice::from_raw_parts_mut(self.inst.ptr as *mut vk::AccelerationStructureInstanceKHR, self.inst.size as usize / 64) }; let mut n = 0; let grid = (self.worlds as f64).sqrt().ceil() as usize;
        for (w, (p, c)) in anchor.iter().zip(dynamic.chunks_exact(self.actors as usize)).enumerate() {
            let base = [(w % grid) as f64 * SPACING[self.shade as usize], (w / grid) as f64 * SPACING[self.shade as usize]]; self.poses.slice::<Pose>(self.worlds as usize)[w] = Pose { rows: [[0.0; 4]; 3], origin: [p[0] as f32, p[1] as f32, p[2] as f32, 0.0], moving: [base[0] as f32, base[1] as f32, p[2] as f32, 0.0] };
            for (i, o) in c.iter().enumerate() { let at = |a: usize| { let d = [o.tile & 0xffff, o.tile >> 16][a] as f64 * TILE + o.rows[a][3] as f64 - p[a]; if self.size > 0.0 { d - (d / self.size).round() * self.size } else { d } }; let (x, y) = (at(0), at(1)); let near = (i > 0 || self.shade || self.own) && x.hypot(y) < REACH[self.shade as usize] && o.rows[2][2] != 0.0; let k = w * self.actors as usize + i;
                let hurt = damage[k].reach > 0.0; let shape = if !near { None } else if let (false, Some(b)) = (hurt, &self.blas[self.like[(o.mesh & 0xfff) as usize]]) { Some(b.addr) } else { let dents = damage[k].dents; unsafe { rare.slot(g, o.mesh & 0xfff, &dents)? }.map(|(addr, base)| { if hurt { (damage[k].base, damage[k].own) = (base, 1) } addr }) }; if let Some(b) = shape { out[n] = instance(o, [base[0] + x - o.rows[0][3] as f64, base[1] + y - o.rows[1][3] as f64], self.statics + k as u32, b); out[n].instance_custom_index_and_mask = vk::Packed24_8::new((self.statics + k as u32) & 0xffffff, 1); if i == 0 { out[n].instance_custom_index_and_mask = vk::Packed24_8::new((self.statics + k as u32) & 0xffffff, 2) } n += 1;
                    if self.sweeps && i > 0 { for j in 0..SLICES { let f = (j as f32 + 0.5) / SLICES as f32; let mut m = out[n - 1 - j].transform.matrix; for r in 0..3 { for c in 0..4 { m[r * 4 + c] += (before[k][r][c] - o.rows[r][c]) * (1.0 - f) } } out[n] = out[n - 1 - j]; out[n].transform.matrix = m; out[n].instance_custom_index_and_mask = vk::Packed24_8::new((self.statics + k as u32) & 0xffffff, 4 << j); n += 1 } } } } }
        self.active.set(n as u32); let pad = |v: &[[f32; 3]; 3]| -> [[f32; 4]; 3] { std::array::from_fn(|k| [v[k][0], v[k][1], v[k][2], 0.0]) };
        for (i, (o, p)) in self.spots.slice::<Spot>(places.len()).iter_mut().zip(places).enumerate() { let w = i % self.worlds as usize; let mut old = pad(&p.old); for k in 0..3 { old[k][3] = p.moved[k] } let a = |k: usize| p.from[k] as f32; *o = Spot { rows: pad(&p.rows), origin: [p.at[0] as f32, p.at[1] as f32, p.at[2] as f32, 0.0], moving: [((w % grid) as f64 * SPACING[self.shade as usize]) as f32 + a(0), ((w / grid) as f64 * SPACING[self.shade as usize]) as f32 + a(1), p.at[2] as f32, 0.0], old, air: p.air, seed: p.seed } }
        rare.prepare(g, &self.params)
    }
    pub unsafe fn record(&self, g: &Gpu, cb: vk::CommandBuffer, pl: vk::PipelineLayout, stages: vk::ShaderStageFlags, globals: u64, bar: &dyn Fn()) {
        self.rare.borrow().record(g, cb, &self.bufs[0]); build_tlas(g.ray.as_ref().unwrap(), cb, self.moving.raw, self.inst.addr, self.active.get(), self.scratch.addr.next_multiple_of(g.scratch_align), true); bar();
        if let Some(v) = &self.voxels {
            use vk::{AccessFlags2 as A, PipelineStageFlags2 as S}; let b = self.out[2].raw; let then = |s: S, a: A| g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2 { src_stage_mask: s, src_access_mask: a, dst_stage_mask: S::COMPUTE_SHADER, dst_access_mask: A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE, ..Default::default() }]));
            g.dev.cmd_fill_buffer(cb, b, 0, vk::WHOLE_SIZE, 0); then(S::CLEAR, A::TRANSFER_WRITE); g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.mark);
            for (k, (n, worlds)) in [(v.rays(), self.worlds), ((v.count() * self.worlds as u64).div_ceil(4), 1)].into_iter().enumerate() { g.dev.cmd_push_constants(cb, pl, stages, 0, bytemuck::cast_slice(&[globals, self.params.addr, k as u64])); let groups = n.div_ceil(64) as u32; g.dev.cmd_dispatch(cb, groups.min(65535), worlds, groups.div_ceil(65535)); then(S::COMPUTE_SHADER, A::SHADER_STORAGE_WRITE) }
        }
        if self.sensors.is_empty() { return }
        g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipe); for (k, s) in self.sensors.iter().enumerate() { g.dev.cmd_push_constants(cb, pl, stages, 0, bytemuck::cast_slice(&[globals, self.params.addr, k as u64])); g.dev.cmd_dispatch(cb, s.rays().div_ceil(64), self.worlds, 1) }
    }
    /// Where shaders find the structures.
    pub fn addr(&self) -> u64 { self.params.addr }
    pub fn points(&self) -> &[f32] { self.read[0].slice(self.read[0].size as usize / 4) }
    pub fn tags(&self) -> &[u32] { self.read[1].slice(self.read[1].size as usize / 4) }
    /// The class of every voxel, 0 where nothing is, world by world; the last axis, up, runs fastest.
    pub fn filled(&self) -> &[u8] { let Some(v) = &self.voxels else { return &[] }; let n = (v.count() * self.worlds as u64) as usize; &self.read[2].slice::<u8>(n * 5)[n * 4..] }
    pub unsafe fn destroy(&self, g: &Gpu) { let r = g.ray.as_ref().unwrap(); let q = self.rare.borrow(); for s in &q.slots { r.destroy_acceleration_structure(s.accel.raw, None); g.free(&s.buf) } for b in q.stage.iter().chain(&q.scratch).chain(&q.tables).chain(&q.old) { g.free(b) } for a in self.blas.iter().flatten().chain([&self.still, &self.moving]) { r.destroy_acceleration_structure(a.raw, None) } for b in self.bufs.iter().chain(&self.blocks).chain([&self.inst, &self.spots, &self.poses, &self.params, &self.scratch]).chain(&self.out).chain(&self.read) { g.free(b) } g.dev.destroy_pipeline(self.pipe, None); g.dev.destroy_pipeline(self.mark, None) }
}
/// The direction a triangle faces, as two 10-bit coordinates on an octahedron.
fn facing(p: [[f32; 3]; 3]) -> u32 {
    let e = |k: usize| -> [f64; 3] { std::array::from_fn(|a| (p[k][a] - p[0][a]) as f64) }; let (u, v) = (e(1), e(2)); let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; let s = n.iter().map(|v| v.abs()).sum::<f64>().max(1e-30); let (mut x, mut y) = (n[0] / s, n[1] / s);
    if n[2] < 0.0 { let k = |a: f64, b: f64| (1.0 - b.abs()) * if a < 0.0 { -1.0 } else { 1.0 }; (x, y) = (k(x, y), k(y, x)) } let q = |a: f64| ((a * 511.0).round() + 511.0) as u32; q(x) | q(y) << 10
}
fn instance(o: &Instance, add: [f64; 2], index: u32, blas: u64) -> vk::AccelerationStructureInstanceKHR {
    let mut m = [0f32; 12]; for k in 0..3 { m[k * 4..k * 4 + 4].copy_from_slice(&o.rows[k]) } for k in 0..2 { m[k * 4 + 3] = (o.rows[k][3] as f64 + add[k]) as f32 }
    vk::AccelerationStructureInstanceKHR { transform: vk::TransformMatrixKHR { matrix: m }, instance_custom_index_and_mask: vk::Packed24_8::new(index & 0xffffff, 0xff), instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8), acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas } }
}
fn flags(fast: bool) -> vk::BuildAccelerationStructureFlagsKHR { use vk::BuildAccelerationStructureFlagsKHR as F; if fast { F::PREFER_FAST_BUILD } else { F::PREFER_FAST_TRACE | F::ALLOW_COMPACTION } }
fn tlas_geometry(addr: u64) -> vk::AccelerationStructureGeometryKHR<'static> { vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR { instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: addr }) }) }
unsafe fn build_tlas(ray: &ash::khr::acceleration_structure::Device, cb: vk::CommandBuffer, dst: vk::AccelerationStructureKHR, data: u64, n: u32, scratch: u64, fast: bool) {
    let gs = [tlas_geometry(data)]; let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL).flags(flags(fast)).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&gs).dst_acceleration_structure(dst).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch });
    let rg = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)]; ray.cmd_build_acceleration_structures(cb, &[bi], &[&rg]);
}
