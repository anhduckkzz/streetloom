//! Reads the baked asset pack (tools/bake.py).
use crate::gpu::R;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable, Default)] pub struct Lod { pub first: u32, pub count: u32, pub err: f32, pub tris: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Mesh { pub name: [u8; 32], pub sphere: [f32; 4], pub lo: [f32; 4], pub ext: [f32; 4], pub lods: [Lod; 6] }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Meshlet { pub sphere: [f32; 4], pub cone: [f32; 4], pub uv: [f32; 4], pub verts: u32, pub tris: u32, pub counts: u32, pub material: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Vertex { pub p: [u16; 3], pub n: [i8; 2], pub uv: [u16; 2], pub pad: u32 }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Material { pub tint: [f32; 4], pub rmnu: [f32; 4], pub tex: [u32; 4], pub class: u32, pub flags: u32, pub pad: [u32; 2] }
#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Texture { pub w: u32, pub h: u32, pub mips: u32, pub format: u32, pub offset: u64, pub size: u64 }
const _: () = assert!(size_of::<Mesh>() == 176 && size_of::<Meshlet>() == 64 && size_of::<Vertex>() == 16 && size_of::<Material>() == 64);

impl Texture { pub fn level_bytes(&self, m: u32) -> u64 { let (w, h) = ((self.w >> m).max(1) as u64, (self.h >> m).max(1) as u64); if self.format == 3 { w * h * 4 } else { w.div_ceil(4) * h.div_ceil(4) * 16 } } }

/// The pack files mapped into memory. Pages are read on first use, and processes that open the same pack share one copy in RAM.
/// The files must not change while they are open.
pub struct Files { parts: Vec<(usize, memmap2::Mmap)>, texels: usize }
impl Files {
    /// Copies bytes at `at` out of the pack, across the cuts between its files.
    fn read(&self, mut at: usize, mut out: &mut [u8]) { while !out.is_empty() {
        let (start, m) = &self.parts[self.parts.partition_point(|p| p.0 <= at) - 1]; let o = at - start; let n = out.len().min(m.len() - o); let (a, b) = out.split_at_mut(n); a.copy_from_slice(&m[o..o + n]); out = b; at += n } }
    /// Texture data at `at` bytes into section 7.
    pub fn texels(&self, at: u64, out: &mut [u8]) { self.read(self.texels + at as usize, out) }
}

/// Models in the layout that `write` in tools/cars.py gives them.
struct Models { mats: Vec<Material>, meshes: Vec<Mesh>, lets: Vec<Meshlet>, verts: Vec<Vertex>, tris: Vec<u32> }
impl Models { fn read(b: &[u8]) -> Models {
    let n: Vec<usize> = (0..5).map(|k| u32::from_le_bytes(b[4 + 4 * k..][..4].try_into().unwrap()) as usize).collect(); let mut at = 24; let mut part = |k: usize| { at += n[k]; &b[at - n[k]..at] };
    fn list<T: Pod>(b: &[u8]) -> Vec<T> { b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect() }
    let (mats, meshes, lets) = (list(part(0)), list(part(1)), list(part(2)));
    let verts = part(3).chunks_exact(8).map(|v| Vertex { p: std::array::from_fn(|k| u16::from_le_bytes([v[2 * k], v[2 * k + 1]])), n: [v[6] as i8, v[7] as i8], uv: [0; 2], pad: 0 }).collect(); let tris = part(4).chunks_exact(3).map(|t| t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16).collect(); Models { mats, meshes, lets, verts, tris } } }

pub struct Pack { pub files: Arc<Files>, sec: Vec<(usize, usize)>, own: Vec<Vec<u64>>, pub meshes: Vec<Mesh>, pub textures: Vec<Texture> }
impl Mesh {
    /// Position of a vertex, as the shaders compute it. Meshes made at run time keep their step in the fraction of the LOD count.
    pub fn at(&self, q: [u16; 3]) -> [f32; 3] { let step = self.lo[3].fract(); std::array::from_fn(|a| if step > 0.0 { self.lo[a] + q[a] as f32 * step } else { self.lo[a] + self.ext[a] * q[a] as f32 / 65535.0 }) }
}
impl Pack {
    pub fn open(path: &std::path::Path) -> R<Pack> {
        let name = |k: usize| { let mut s = path.as_os_str().to_owned(); if k > 0 { s.push(format!(".{k}")) } std::path::PathBuf::from(s) }; // FILE, FILE.1, FILE.2 ... are one pack cut in parts
        let map = |p: &std::path::Path| -> R<memmap2::Mmap> { Ok(unsafe { memmap2::Mmap::map(&std::fs::File::open(p)?)? }) };
        let mut parts = vec![(0, map(&name(0)).map_err(|e| format!("cannot open the asset pack {}: {e}", path.display()))?)]; let mut len = parts[0].1.len();
        for k in 1.. { if !name(k).exists() { break } let m = map(&name(k))?; let n = m.len(); parts.push((len, m)); len += n }
        let b = &parts[0].1; if b.len() < 16 || &b[..4] != b"LSPK" || b[4..8] != 1u32.to_le_bytes() { return Err("not a version 1 asset pack".into()) }
        let n = u64::from_le_bytes(b[8..16].try_into()?) as usize; if n != 8 || b.len() < 16 + 16 * n { return Err("damaged asset pack".into()) }
        let sec: Vec<(usize, usize)> = (0..n).map(|i| { let g = |o: usize| u64::from_le_bytes(b[16 + i * 16 + o..][..8].try_into().unwrap()) as usize; (g(0), g(8)) }).collect();
        if sec.iter().any(|s| s.0 % 256 != 0 || s.0.checked_add(s.1).is_none_or(|e| e > len)) { return Err("damaged asset pack, or a part is missing".into()) }
        let first = b.len(); let files = Arc::new(Files { parts, texels: sec[7].0 });
        let own = sec[..7].iter().map(|s| if s.0 + s.1 <= first { vec![] } else { let mut v = vec![0u64; s.1.div_ceil(8)]; files.read(s.0, &mut bytemuck::cast_slice_mut(&mut v)[..s.1]); v }).collect(); // a section cut in two is joined in a copy
        let mut p = Pack { files, sec, own, meshes: vec![], textures: vec![] }; p.meshes = bytemuck::cast_slice(p.section(0)).to_vec(); p.textures = bytemuck::cast_slice(p.section(5)).to_vec();
        if p.textures.iter().any(|t| t.mips == 0 || t.mips > 15 || t.offset.checked_add((0..t.mips).map(|m| t.level_bytes(m)).sum()).is_none_or(|e| e > p.sec[7].1 as u64)) { return Err("damaged texture table in the asset pack".into()) }
        // Reads the files ahead, so that the first frames do not wait for the disk.
        let f = p.files.clone(); std::thread::spawn(move || for (_, m) in &f.parts { for i in (0..m.len()).step_by(4096) { std::hint::black_box(m[i]); } });
        Ok(p)
    }
    /// Sections: 0 meshes, 1 meshlets, 2 vertices, 3 triangles, 4 materials, 5 textures, 6 sky lighting. Texture data (7) is read through `files`.
    pub fn section(&self, i: usize) -> &[u8] { let (o, n) = self.sec[i]; if self.own[i].is_empty() { &self.files.parts[0].1[o..o + n] } else { &bytemuck::cast_slice(&self.own[i])[..n] } }
    /// Material of a mesh's first cluster.
    pub fn material(&self, mesh: u32) -> u32 { let m: &[Meshlet] = bytemuck::cast_slice(self.section(1)); m[self.meshes[mesh as usize].lods[0].first as usize].material }
    /// Adds a copy of a mesh's material with its colour multiplied.
    pub fn tinted(&mut self, mesh: u32, by: [f32; 3]) -> u32 { let all: &[Material] = bytemuck::cast_slice(self.section(4)); let mut v = all.to_vec(); let mut m = v[self.material(mesh) as usize]; for k in 0..3 { m.tint[k] *= by[k] } v.push(m); self.replace(4, bytemuck::cast_slice(&v)); v.len() as u32 - 1 }
    pub fn materials(&self) -> &[Material] { bytemuck::cast_slice(self.section(4)) }
    pub fn add_materials(&mut self, more: &[Material]) -> u32 { let mut v = self.materials().to_vec(); let n = v.len() as u32; v.extend_from_slice(more); self.replace(4, bytemuck::cast_slice(&v)); n }
    /// Materials of a mesh's finest level, each once.
    pub fn materials_of(&self, mesh: u32) -> Vec<u32> { let m: &[Meshlet] = bytemuck::cast_slice(self.section(1)); let l = self.meshes[mesh as usize].lods[0]; let mut v: Vec<u32> = m[l.first as usize..][..l.count as usize].iter().map(|m| m.material).collect(); v.sort(); v.dedup(); v }
    /// Adds copies of meshes in other materials (mesh, new name, from and to). They share vertices and triangles with the originals.
    pub fn repaint(&mut self, list: &[(u32, String, Vec<(u32, u32)>)]) {
        let mut lets: Vec<Meshlet> = bytemuck::cast_slice(self.section(1)).to_vec();
        for (mesh, name, to) in list { let mut m = self.meshes[*mesh as usize]; m.name = [0; 32]; m.name[..name.len()].copy_from_slice(name.as_bytes());
            for l in &mut m.lods { if l.tris == 0 { continue } let r = l.first as usize..(l.first + l.count) as usize; l.first = lets.len() as u32; for k in r { let mut c = lets[k]; if let Some(t) = to.iter().find(|t| t.0 == c.material) { c.material = t.1 } lets.push(c) } }
            self.meshes.push(m) }
        self.replace(1, bytemuck::cast_slice(&lets)); let all = self.meshes.clone(); self.replace(0, bytemuck::cast_slice(&all));
    }
    pub(crate) fn replace(&mut self, i: usize, b: &[u8]) { let mut v = vec![0u64; b.len().div_ceil(8)]; bytemuck::cast_slice_mut::<_, u8>(&mut v)[..b.len()].copy_from_slice(b); self.own[i] = v; self.sec[i].1 = b.len() }
    /// Adds meshes made at run time. Their meshlets, vertices and triangles count from 0 and are moved behind what the pack holds.
    pub fn extend(&mut self, meshes: &[Mesh], meshlets: &[Meshlet], vertices: &[Vertex], tris: &[u32]) {
        let (nm, nv, nt) = ((self.sec[1].1 / size_of::<Meshlet>()) as u32, (self.sec[2].1 / size_of::<Vertex>()) as u32, (self.sec[3].1 / 4) as u32);
        for m in meshes { let mut m = *m; for l in &mut m.lods { if l.tris > 0 { l.first += nm } } self.meshes.push(m) }
        let meshlets: Vec<Meshlet> = meshlets.iter().map(|m| Meshlet { verts: m.verts + nv, tris: m.tris + nt, ..*m }).collect(); let all = self.meshes.clone();
        for (i, old, new) in [(0, false, bytemuck::cast_slice::<_, u8>(&all)), (1, true, bytemuck::cast_slice(&meshlets)), (2, true, bytemuck::cast_slice(vertices)), (3, true, bytemuck::cast_slice(tris))] { let a = if old { self.sec[i].1 } else { 0 }; let n = a + new.len(); let mut v = vec![0u64; n.div_ceil(8)]; let b: &mut [u8] = bytemuck::cast_slice_mut(&mut v); b[..a].copy_from_slice(&self.section(i)[..a]); b[a..n].copy_from_slice(new); self.own[i] = v; self.sec[i].1 = n }
    }
    /// Adds what `tools/bike.py` made, under its own names.
    pub fn add_models(&mut self, b: &[u8]) -> R<()> { let m = Models::read(b); let first = self.add_materials(&m.mats); let lets: Vec<Meshlet> = m.lets.iter().map(|l| Meshlet { material: l.material + first, ..*l }).collect(); self.extend(&m.meshes, &lets, &m.verts, &m.tris); Ok(()) }
    /// Puts the vehicles of `tools/cars.py` in place of those of the pack, under the same names and numbers, and drops the old ones' geometry. Kinds the pack does not have are added at its end.
    pub fn new_cars(&mut self) -> R<()> {
        let Models { mats, meshes: new, lets, verts, tris } = Models::read(include_bytes!("cars.bin"));
        let name = |m: &Mesh| m.name; let place: Vec<Option<usize>> = new.iter().map(|c| self.meshes.iter().position(|m| name(m) == c.name)).collect(); let old: Vec<usize> = place.iter().flatten().copied().collect(); if old.is_empty() { return Err("the pack has no cars".into()) }
        // The old cars lie side by side in the pack: [first, last) of their clusters, and with them of vertices and triangles.
        let used = |m: &Mesh| (m.lods.iter().filter(|l| l.tris > 0).map(|l| l.first).min().unwrap_or(0), m.lods.iter().filter(|l| l.tris > 0).map(|l| l.first + l.count).max().unwrap_or(0));
        let (a, z) = old.iter().map(|i| used(&self.meshes[*i])).fold((u32::MAX, 0), |s, u| (s.0.min(u.0), s.1.max(u.1))); if self.meshes.iter().enumerate().any(|(i, m)| { let u = used(m); !old.contains(&i) && u.0 < z && u.1 > a }) { return Err("the cars of the pack are not stored together".into()) }
        let mut all: Vec<Meshlet> = bytemuck::cast_slice(self.section(1)).to_vec(); let end = |k: usize| if (k as u32) < z { None } else { all.get(k) }; let (v0, t0) = (all[a as usize].verts, all[a as usize].tris); let (nv, nt) = (self.sec[2].1 as u32 / 16, self.sec[3].1 as u32 / 4); let (v1, t1) = end(z as usize).map_or((nv, nt), |m| (m.verts, m.tris));
        all.drain(a as usize..z as usize); for m in &mut all[a as usize..] { m.verts -= v1 - v0; m.tris -= t1 - t0 }
        for (s, size, from, to) in [(2, 16, v0, v1), (3, 4, t0, t1)] { let b = self.section(s); let b = [&b[..from as usize * size], &b[to as usize * size..]].concat(); self.replace(s, &b) } self.replace(1, bytemuck::cast_slice(&all));
        for m in &mut self.meshes { for l in &mut m.lods { if l.tris > 0 && l.first >= z { l.first -= z - a } } }
        let mut kinds: Vec<Material> = bytemuck::cast_slice(self.section(4)).to_vec(); let first = kinds.len() as u32; kinds.extend(mats); self.replace(4, bytemuck::cast_slice(&kinds));
        let lets: Vec<Meshlet> = lets.iter().map(|m| Meshlet { material: m.material + first, ..*m }).collect(); let count = self.meshes.len(); self.extend(&new, &lets, &verts, &tris); let fresh = self.meshes.split_off(count); for (i, m) in place.iter().zip(fresh) { match i { Some(i) => self.meshes[*i] = m, None => self.meshes.push(m) } }   // kinds the pack does not know go to the end
        let table = self.meshes.clone(); self.replace(0, bytemuck::cast_slice(&table)); Ok(())
    }
    /// Where the corners of a car's body between two heights are, seen from above. Its wheels and mirrors are left out.
    pub fn at_height(&self, mesh: u32, low: f32, high: f32) -> Vec<[f64; 2]> { let (all, v): (&[Meshlet], &[Vertex]) = (bytemuck::cast_slice(self.section(1)), bytemuck::cast_slice(self.section(2))); let m = &self.meshes[mesh as usize]; let l = m.lods[0];
        all[l.first as usize..][..l.count as usize].iter().filter(|c| c.uv[3] >= 0.0).flat_map(|c| &v[c.verts as usize..][..(c.counts & 255) as usize]).map(|v| -> [f32; 3] { std::array::from_fn(|a| m.lo[a] + m.ext[a] * v.p[a] as f32 / 65535.0) }).filter(|p| p[2] > low && p[2] < high).map(|p| [p[0] as f64, p[1] as f64]).collect() }
    /// Of a car's wheels: radius, distance between the axles, where the middle between them is, and how far the wheels are from the middle line.
    pub fn wheels(&self, mesh: u32) -> [f64; 4] {
        let all: &[Meshlet] = bytemuck::cast_slice(self.section(1)); let l = self.meshes[mesh as usize].lods[0]; let w: Vec<[f32; 4]> = all[l.first as usize..][..l.count as usize].iter().map(|m| m.uv).filter(|u| u[3] < 0.0).collect(); if w.is_empty() { return [0.33, 2.7, 0.0, 0.75] }
        let x = |f: fn(f32, f32) -> f32, s: f32| w.iter().map(|u| u[0]).fold(s, f) as f64; let (a, b) = (x(f32::max, f32::MIN), x(f32::min, f32::MAX)); let (vs, m): (&[Vertex], &Mesh) = (bytemuck::cast_slice(self.section(2)), &self.meshes[mesh as usize]);
        let side = all[l.first as usize..][..l.count as usize].iter().filter(|t| t.uv[3] < 0.0).flat_map(|t| &vs[t.verts as usize..][..(t.counts & 255) as usize]).map(|v| m.at(v.p)[1].abs()).fold([f32::MAX, 0.0], |a, y| [a[0].min(y), a[1].max(y)]); [w[0][2] as f64, a - b, (a + b) * 0.5, (side[0] + side[1]) as f64 * 0.5]
    }
    pub fn mesh(&self, name: &str) -> R<u32> {
        self.meshes.iter().position(|m| m.name.split(|c| *c == 0).next() == Some(name.as_bytes())).map(|i| i as u32).ok_or_else(|| format!("mesh {name} is missing from the pack").into())
    }
}
#[cfg(test)] mod tests {
    use super::*;
    /// The new cars are as long and wide as the old ones, and every other mesh still has its own triangles.
    #[test] fn new_cars_take_the_old_places() {
        let path = std::path::Path::new("assets/city.lsp"); let (Ok(a), Ok(mut b)) = (Pack::open(path), Pack::open(path)) else { return }; b.new_cars().unwrap(); let more = &b.meshes[a.meshes.len()..]; assert!(more.len() >= 16);
        for (i, m) in more.iter().enumerate() { assert!(m.name.starts_with(b"car_") && m.lods[..4].iter().all(|l| l.tris > 0) && m.ext[0] < 7.0 && m.ext[1] < 2.7, "{:?}", m.ext); let w = b.wheels((a.meshes.len() + i) as u32); assert!((0.25..0.65).contains(&w[0]) && (2.0..4.5).contains(&w[1]), "{w:?}") }
        let look = |p: &Pack, m: &Mesh| -> Vec<(Vec<[u16; 3]>, u32)> { let (l, v, t): (&[Meshlet], &[Vertex], &[u32]) = (bytemuck::cast_slice(p.section(1)), bytemuck::cast_slice(p.section(2)), bytemuck::cast_slice(p.section(3))); m.lods.iter().filter(|q| q.tris > 0).flat_map(|q| &l[q.first as usize..][..q.count as usize]).map(|c| (t[c.tris as usize..][..(c.counts >> 8) as usize].iter().flat_map(|t| (0..3).map(move |k| t >> (8 * k) & 255)).map(|i| v[(c.verts + i) as usize].p).collect(), c.material)).collect() };
        for (i, (x, y)) in a.meshes.iter().zip(&b.meshes).enumerate() { assert_eq!(x.name, y.name); if x.name.starts_with(b"car_") { for (k, near) in [0.01, 0.01, 0.35].into_iter().enumerate() { assert!((x.ext[k] - y.ext[k]).abs() < near, "{} {:?} {:?}", String::from_utf8_lossy(&x.name), x.ext, y.ext) } let w = b.wheels(i as u32); assert!((0.25..0.55).contains(&w[0]) && (2.0..6.5).contains(&w[1]), "{w:?}") } else { assert!(look(&a, x) == look(&b, y)) } }
    }
}
