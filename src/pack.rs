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

/// The first pixel of a BC7 block. It belongs to the first pair of end colours however the block is divided, so no table of partitions is needed.
fn first_pixel(b: [u8; 16]) -> [f32; 3] {
    let bits = u128::from_le_bytes(b); let mode = b[0].trailing_zeros() as usize; if mode > 7 { return [0.0; 3] } let mut at = mode as u32 + 1; let mut take = |n: u32| { let v = if n == 0 { 0 } else { (bits >> at) as u32 & ((1 << n) - 1) }; at += n; v };
    // Subsets, bits of the partition, rotation, choice of index, colour and alpha, extra bits per end and per subset, bits of both indices.
    let [subsets, part, turn, pick, cb, ab, own, both, i1, i2] = [[3, 4, 0, 0, 4, 0, 1, 0, 3, 0], [2, 6, 0, 0, 6, 0, 0, 1, 3, 0], [3, 6, 0, 0, 5, 0, 0, 0, 2, 0], [2, 6, 0, 0, 7, 0, 1, 0, 2, 0], [1, 0, 2, 1, 5, 6, 0, 0, 2, 3], [1, 0, 2, 0, 7, 8, 0, 0, 2, 2], [1, 0, 0, 0, 7, 7, 1, 0, 4, 0], [2, 6, 0, 0, 5, 5, 1, 0, 2, 0]][mode];
    take(part); let (turn, pick) = (take(turn), take(pick)); let mut ends = [[0u32; 4]; 2]; for c in 0..4 { let n = if c < 3 { cb } else { ab }; for e in 0..2 * subsets { let v = take(n); if e < 2 { ends[e as usize][c] = v } } }
    let mut extra = [0; 2]; if own == 1 { for e in 0..2 * subsets { let v = take(1); if e < 2 { extra[e as usize] = v } } } if both == 1 { for e in 0..subsets { let v = take(1); if e == 0 { extra = [v; 2] } } }
    let wide = |v: u32, n: u32, x: u32| -> u32 { if n == 0 { return 255 } let (v, n) = if own + both > 0 { (v << 1 | x, n + 1) } else { (v, n) }; v << (8 - n) | v >> (2 * n - 8) }; let ends: [[u32; 4]; 2] = std::array::from_fn(|e| std::array::from_fn(|c| wide(ends[e][c], if c < 3 { cb } else { ab }, extra[e])));
    let weight = |i: u32, n: u32| match n { 2 => [0, 21, 43, 64][i as usize], 3 => [0, 9, 18, 27, 37, 46, 55, 64][i as usize], _ => [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64][i as usize] };
    let a = weight(take(i1 - 1), i1); let (color, alpha) = if i2 > 0 { take(15 * i1); let b = weight(take(i2 - 1), i2); if pick == 1 { (b, a) } else { (a, b) } } else { (a, a) };
    let mut v: [u32; 4] = std::array::from_fn(|c| { let w = if c < 3 { color } else { alpha }; ((64 - w) * ends[0][c] + w * ends[1][c] + 32) >> 6 }); if turn > 0 { v.swap(3, turn as usize - 1) } std::array::from_fn(|c| v[c] as f32 / 255.0)
}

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

/// Models in the layout that `write` in tools/cars.py gives them. Those marked LSCS have finer normals in place of texture coordinates (M_FINE in common.glsl).
struct Models { mats: Vec<Material>, meshes: Vec<Mesh>, lets: Vec<Meshlet>, verts: Vec<Vertex>, tris: Vec<u32> }
impl Models { fn read(b: &[u8]) -> Models {
    let n: Vec<usize> = (0..5).map(|k| u32::from_le_bytes(b[4 + 4 * k..][..4].try_into().unwrap()) as usize).collect(); let fine = &b[..4] == b"LSCS"; let mut at = 24; let mut part = |k: usize| { at += n[k]; &b[at - n[k]..at] };
    fn list<T: Pod>(b: &[u8]) -> Vec<T> { b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect() }
    let (mats, meshes, lets) = (list(part(0)), list(part(1)), list(part(2)));
    let verts = part(3).chunks_exact(if fine { 12 } else { 8 }).map(|v| Vertex { p: std::array::from_fn(|k| u16::from_le_bytes([v[2 * k], v[2 * k + 1]])), n: [v[6] as i8, v[7] as i8], uv: if fine { [u16::from_le_bytes([v[8], v[9]]), u16::from_le_bytes([v[10], v[11]])] } else { [0; 2] }, pad: 0 }).collect(); let tris = part(4).chunks_exact(3).map(|t| t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16).collect(); Models { mats, meshes, lets, verts, tris } } }

pub struct Pack { pub files: Arc<Files>, sec: Vec<(usize, usize)>, own: Vec<Vec<u64>>, pub meshes: Vec<Mesh>, pub textures: Vec<Texture>, /** The part of `files` that holds the detail pack. */ detail: Option<usize> }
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
        let first = b.len(); let beside = path.with_file_name("detail.lsp"); let detail = if beside.exists() && beside != path { let m = map(&beside)?; parts.push((len, m)); Some(parts.len() - 1) } else { None }; let files = Arc::new(Files { parts, texels: sec[7].0 });
        let own = sec[..7].iter().map(|s| if s.0 + s.1 <= first { vec![] } else { let mut v = vec![0u64; s.1.div_ceil(8)]; files.read(s.0, &mut bytemuck::cast_slice_mut(&mut v)[..s.1]); v }).collect(); // a section cut in two is joined in a copy
        let mut p = Pack { files, sec, own, meshes: vec![], textures: vec![], detail }; p.meshes = bytemuck::cast_slice(p.section(0)).to_vec(); p.textures = bytemuck::cast_slice(p.section(5)).to_vec();
        if p.textures.iter().any(|t| t.mips == 0 || t.mips > 15 || t.offset.checked_add((0..t.mips).map(|m| t.level_bytes(m)).sum()).is_none_or(|e| e > p.sec[7].1 as u64)) { return Err("damaged texture table in the asset pack".into()) }
        // Reads the files ahead, so that the first frames do not wait for the disk.
        let f = p.files.clone(); std::thread::spawn(move || for (_, m) in &f.parts { for i in (0..m.len()).step_by(4096) { std::hint::black_box(m[i]); } });
        Ok(p)
    }
    /// Sections: 0 meshes, 1 meshlets, 2 vertices, 3 triangles, 4 materials, 5 textures, 6 sky lighting. Texture data (7) is read through `files`.
    pub fn section(&self, i: usize) -> &[u8] { let (o, n) = self.sec[i]; if self.own[i].is_empty() { &self.files.parts[0].1[o..o + n] } else { &bytemuck::cast_slice(&self.own[i])[..n] } }
    /// The mean of a texture, from the first pixels of the blocks in the level `up` steps from the smallest.
    fn mean(&self, t: &Texture, up: u32, f: fn(f32) -> f32) -> [f32; 3] {
        let m = t.mips.saturating_sub(up); let mut b = vec![0u8; t.level_bytes(m) as usize]; self.files.texels(t.offset + (0..m).map(|k| t.level_bytes(k)).sum::<u64>(), &mut b); let n = (b.len() / 16) as f32;
        b.chunks_exact(16).fold([0.0; 3], |s, c| { let v = first_pixel(c.try_into().unwrap()); std::array::from_fn(|k| s[k] + f(v[k]) / n) })
    }
    /// The mean colour of every material as light, and how rough it is.
    pub fn means(&self) -> Vec<[f32; 4]> {
        let line = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }; let of = |i: u32| -> Option<[f32; 3]> { let t = self.textures.get(i as usize)?; if t.format & 1 == 1 { return None } Some(self.mean(t, 5, if t.format == 0 { line } else { |c| c })) };
        self.materials().iter().map(|m| { let c = of(m.tex[0]).unwrap_or([1.0; 3]); let r = of(m.tex[2]).map_or(1.0, |a| a[1]) * m.rmnu[0]; [c[0] * m.tint[0], c[1] * m.tint[1], c[2] * m.tint[2], r.clamp(0.045, 1.0)] }).collect()
    }
    /// Material of a mesh's first cluster.
    pub fn material(&self, mesh: u32) -> u32 { let m: &[Meshlet] = bytemuck::cast_slice(self.section(1)); m[self.meshes[mesh as usize].lods[0].first as usize].material }
    /// Adds a copy of a mesh's material with its colour multiplied.
    pub fn tinted(&mut self, mesh: u32, by: [f32; 3]) -> u32 { let all: &[Material] = bytemuck::cast_slice(self.section(4)); let mut v = all.to_vec(); let mut m = v[self.material(mesh) as usize]; for k in 0..3 { m.tint[k] *= by[k] } v.push(m); self.replace(4, bytemuck::cast_slice(&v)); v.len() as u32 - 1 }
    pub fn materials(&self) -> &[Material] { bytemuck::cast_slice(self.section(4)) }
    pub fn add_materials(&mut self, more: &[Material]) -> u32 { let mut v = self.materials().to_vec(); let n = v.len() as u32; v.extend_from_slice(more); self.replace(4, bytemuck::cast_slice(&v)); n }
    /// Traffic lights as they stand in the street: lenses of 30 cm, which is what their heads are made for, instead of 21, and colours that a camera sees in daylight instead of ones that the film bleaches to pink and mint.
    pub fn signals(&mut self) {
        let mut all = self.materials().to_vec(); let lens: Vec<bool> = all.iter().map(|m| m.class == 7 && (m.tint[0] - m.tint[1]).abs() + (m.tint[1] - m.tint[2]).abs() > 0.02).collect();
        for (m, _) in all.iter_mut().zip(&lens).filter(|x| *x.1 && x.0.flags & 64 != 0) { let t = m.tint; let c = if t[1] > t[0] { [0.030, 0.681, 0.427] } else if t[1] > 0.1 { [0.572, 0.158, 0.001] } else { [0.288, 0.022, 0.014] }; (m.tint[0], m.tint[1], m.tint[2], m.pad[0]) = (c[0], c[1], c[2], 1f32.to_bits()) }
        self.replace(4, bytemuck::cast_slice(&all));
        let mut lets: Vec<Meshlet> = bytemuck::cast_slice(self.section(1)).to_vec(); let mut verts: Vec<Vertex> = bytemuck::cast_slice(self.section(2)).to_vec(); let mut done = std::collections::HashSet::new();
        for m in self.meshes.iter().filter(|m| m.name.starts_with(b"tl_")) { for l in m.lods.iter().filter(|l| l.tris > 0) { for t in &mut lets[l.first as usize..][..l.count as usize] {
            let round = lens[t.material as usize]; if !round && all[t.material as usize].class != 7 { continue } let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for i in t.verts as usize..t.verts as usize + (t.counts & 255) as usize { let v = &mut verts[i]; let mut p: [f32; 3] = std::array::from_fn(|k| m.lo[k] + m.ext[k] * v.p[k] as f32 / 65535.0);
                let (y, z) = if p[1] > 2.5 { (4.9, 5.35) } else { (0.0, 3.2) }; let hood = !round && (p[0] < -0.3 || (p[0] + 0.26).abs() < 0.004);
                if (round || hood) && done.insert(i) { let up = if hood { 0.115 } else { 0.0 }; let z = z + ((p[2] - up - z) / 0.33).round().clamp(-1.0, 1.0) * 0.33;
                    (p[1], p[2]) = if hood { (y + (p[1] - y) * 1.3, p[2] + 0.046) } else { (y + (p[1] - y) / 0.7, z + (p[2] - z) / 0.7) }; for k in 1..3 { v.p[k] = ((p[k] - m.lo[k]) / m.ext[k] * 65535.0).round().clamp(0.0, 65535.0) as u16 } }
                for k in 0..3 { lo[k] = lo[k].min(p[k]); hi[k] = hi[k].max(p[k]) } }
            let c: [f32; 3] = std::array::from_fn(|k| 0.5 * (lo[k] + hi[k])); t.sphere = [c[0], c[1], c[2], 0.5 * (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f32>().sqrt() + 1e-3];
        } } }
        self.replace(1, bytemuck::cast_slice(&lets)); self.replace(2, bytemuck::cast_slice(&verts));
    }
    /// Gives roads their layers of worn asphalt, litter and smooth asphalt, and marks the kerb stones: see `layered` in geom.glsl.
    pub fn road_layers(&mut self) {
        let of = |p: &Pack, name: &str| p.mesh(name).ok().map(|m| p.material(m) as usize); let mut all = self.materials().to_vec();
        let layers: Vec<[u32; 4]> = ["box_road_asphalt_04", "box_road_worn_asphalt", "box_road_clean_asphalt"].iter().filter_map(|n| of(self, n)).map(|m| all[m].tex).collect();
        if layers.len() == 3 && layers.iter().zip(0..).all(|(t, k)| t[0] == layers[0][0] + 3 * k && t[1] == t[0] + 1 && t[2] + 1 == t[0]) {
            for i in (0..self.meshes.len()).filter(|i| self.meshes[*i].name.starts_with(b"box_road_")) { all[self.material(i as u32) as usize].tex[3] = layers[0][0] }
        }
        for i in (0..self.meshes.len()).filter(|i| self.meshes[*i].name.starts_with(b"box_kerb_")) { all[self.material(i as u32) as usize].pad[1] = 40 }
        self.replace(4, bytemuck::cast_slice(&all));
    }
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
    /// Adds what `tools/trees.py` made (detail.lsp beside the pack), and drops the old meshes that it takes the place of. Without that file nothing changes.
    pub fn add_detail(&mut self) -> R<()> {
        let Some(k) = self.detail else { return Ok(()) }; let files = self.files.clone(); let (start, m) = &files.parts[k]; let bad = || -> Box<dyn std::error::Error> { "damaged detail pack".into() };
        if m.len() < 64 || &m[..4] != b"LSDT" || m[4..8] != 1u32.to_le_bytes() { return Err(bad()) } let n: Vec<usize> = (0..7).map(|i| u64::from_le_bytes(m[8 + 8 * i..][..8].try_into().unwrap()) as usize).collect();
        let head = n[..6].iter().try_fold(64usize, |s, v| s.checked_add(*v)).ok_or_else(bad)?.next_multiple_of(256); if head.checked_add(n[6]) != Some(m.len()) { return Err(bad()) }
        fn list<T: Pod>(b: &[u8]) -> Vec<T> { b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect() } let part = |i: usize| { let a = 64 + n[..i].iter().sum::<usize>(); &m[a..a + n[i]] };
        let (mut mats, meshes, mut lets, verts, tris, mut tex): (Vec<Material>, Vec<Mesh>, Vec<Meshlet>, Vec<Vertex>, Vec<u32>, Vec<Texture>) = (list(part(0)), list(part(1)), list(part(2)), list(part(3)), list(part(4)), list(part(5)));
        if tex.iter().any(|t| t.mips == 0 || t.mips > 15 || t.offset.checked_add((0..t.mips).map(|m| t.level_bytes(m)).sum()).is_none_or(|e| e > n[6] as u64)) { return Err(bad()) }
        if meshes.iter().any(|m| m.name.starts_with(b"tree_")) { let new: std::collections::HashSet<[u8; 32]> = meshes.iter().map(|m| m.name).collect(); self.drop_meshes(|m| m.name.starts_with(b"tree_") || new.contains(&m.name)) }
        let first = self.textures.len() as u32; for t in &mut mats { for i in &mut t.tex { if *i != u32::MAX { *i += first } } } for t in &mut tex { t.offset += (start + head - files.texels) as u64 }
        self.textures.extend(tex); let all = self.textures.clone(); self.replace(5, bytemuck::cast_slice(&all)); let first = self.add_materials(&mats); for l in &mut lets { l.material += first } self.extend(&meshes, &lets, &verts, &tris); Ok(())
    }
    /// Takes meshes out, with the geometry that no other mesh uses. The numbers of the others change.
    fn drop_meshes(&mut self, gone: impl Fn(&Mesh) -> bool) {
        self.meshes.retain(|m| !gone(m)); let old: &[Meshlet] = bytemuck::cast_slice(self.section(1)); let mut keep = vec![false; old.len()]; for l in self.meshes.iter().flat_map(|m| &m.lods).filter(|l| l.tris > 0) { keep[l.first as usize..][..l.count as usize].fill(true) }
        let mut place = vec![0u32; old.len()]; let mut lets = vec![]; for (i, l) in old.iter().enumerate() { place[i] = lets.len() as u32; if keep[i] { lets.push(*l) } }
        for s in [2usize, 3] {
            let size = if s == 2 { 16 } else { 4 }; let of = |l: &Meshlet| if s == 2 { (l.verts, l.counts & 255) } else { (l.tris, l.counts >> 8) }; let mut runs: Vec<(u32, u32)> = lets.iter().map(of).collect(); runs.sort(); let b = self.section(s); let (mut out, mut moved, mut end) = (Vec::<u8>::with_capacity(b.len()), std::collections::HashMap::new(), 0);
            // Runs that overlap keep their distance.
            for (a, n) in runs { let from = a.max(end); if a + n > from { out.extend_from_slice(&b[from as usize * size..(a + n) as usize * size]); end = a + n } moved.insert(a, (out.len() / size) as u32 - (end - a)); }
            for l in &mut lets { if s == 2 { l.verts = moved[&l.verts] } else { l.tris = moved[&l.tris] } } self.replace(s, &out);
        }
        for l in self.meshes.iter_mut().flat_map(|m| &mut m.lods).filter(|l| l.tris > 0) { l.first = place[l.first as usize] }
        self.replace(1, bytemuck::cast_slice(&lets)); let all = self.meshes.clone(); self.replace(0, bytemuck::cast_slice(&all));
    }
    /// Adds what `tools/two_wheels.py` made, under its own names.
    pub fn add_models(&mut self, b: &[u8]) -> R<()> { let m = Models::read(b); let first = self.add_materials(&m.mats); let lets: Vec<Meshlet> = m.lets.iter().map(|l| Meshlet { material: l.material + first, ..*l }).collect(); self.extend(&m.meshes, &lets, &m.verts, &m.tris); Ok(()) }
    /// Puts the vehicles of `tools/cars.py` in place of those of the pack, under the same names and numbers, and drops the old ones' geometry. Kinds the pack does not have are added at its end.
    pub fn new_cars(&mut self) -> R<()> {
        let Models { mut mats, meshes: new, mut lets, verts, tris } = Models::read(include_bytes!("cars.bin"));
        // What carries goods is a truck and what carries more than ten people a bus, as in nuScenes, however small it is.
        for (m, class) in new.iter().filter_map(|m| { let n = m.name.split(|c| *c == 0).next()?; [(&["car_pickup", "car_singlecab", "car_longbed", "car_minitruck", "car_parcel"][..], 15), (&["car_shuttle"], 16)].into_iter().find(|(v, _)| v.iter().any(|v| v.as_bytes() == n)).map(|(_, c)| (m, c)) }) {
            let mut own = std::collections::HashMap::new();
            for l in m.lods.iter().filter(|l| l.tris > 0) { for c in &mut lets[l.first as usize..][..l.count as usize] { let k = c.material; if own.values().any(|v| *v == k) || mats[k as usize].class != 14 { continue } c.material = *own.entry(k).or_insert_with(|| { mats.push(Material { class, ..mats[k as usize] }); mats.len() as u32 - 1 }) } }
        }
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
    #[test] fn detail_takes_the_place_of_old_trees_and_people_only() {
        let path = std::path::Path::new("assets/city_hd.lsp"); let Ok(a) = Pack::open(path) else { return }; if a.detail.is_none() { return } let mut b = Pack::open(path).unwrap(); b.add_detail().unwrap();
        let shape = |p: &Pack, m: &Mesh| -> Vec<u64> { let (l, v, t): (&[Meshlet], &[Vertex], &[u32]) = (bytemuck::cast_slice(p.section(1)), bytemuck::cast_slice(p.section(2)), bytemuck::cast_slice(p.section(3))); m.lods.iter().filter(|l| l.tris > 0).flat_map(|k| &l[k.first as usize..][..k.count as usize]).map(|l| { use std::hash::{Hash, Hasher}; let mut h = std::hash::DefaultHasher::new(); bytemuck::cast_slice::<_, u8>(&v[l.verts as usize..][..(l.counts & 255) as usize]).hash(&mut h); t[l.tris as usize..][..(l.counts >> 8) as usize].hash(&mut h); l.material.hash(&mut h); h.finish() }).collect() };
        let kept = |p: &'_ Pack| -> Vec<Mesh> { p.meshes.iter().filter(|m| ![&b"tree_"[..], b"ped_", b"half_"].iter().any(|n| m.name.starts_with(n))).copied().collect() }; assert!(b.mesh("ped_7_8").is_ok() && b.mesh("half_7_7").is_ok());
        for (m, k) in kept(&a).iter().zip(&kept(&b)) { assert!(m.name == k.name && shape(&a, m) == shape(&b, k), "{}", String::from_utf8_lossy(&m.name)) }
        assert!(b.meshes.iter().filter(|m| m.name.starts_with(b"tree_")).count() >= 10 && b.mesh("tree_island").is_err()); let (lets, verts): (&[Meshlet], &[Vertex]) = (bytemuck::cast_slice(b.section(1)), bytemuck::cast_slice(b.section(2)));
        for m in b.meshes.iter().filter(|m| m.name.starts_with(b"tree_")) { for l in m.lods.iter().filter(|l| l.tris > 0) { for t in &lets[l.first as usize..][..l.count as usize] { assert!((t.material as usize) < b.materials().len()); for s in [m.sphere, t.sphere] { for v in &verts[t.verts as usize..][..(t.counts & 255) as usize] { let p = m.at(v.p); assert!((0..3).map(|i| (p[i] - s[i]).powi(2)).sum::<f32>().sqrt() <= s[3] * 1.0001 + 2e-3) } } } } }
        assert!(b.means().iter().all(|m| m.iter().all(|v| v.is_finite())));
    }
    #[test] fn new_cars_take_the_old_places() {
        let path = std::path::Path::new("assets/city.lsp"); let (Ok(a), Ok(mut b)) = (Pack::open(path), Pack::open(path)) else { return }; b.new_cars().unwrap(); let more = &b.meshes[a.meshes.len()..]; assert!(more.len() >= 48);
        for (i, m) in more.iter().enumerate() { assert!(m.name.starts_with(b"car_") && m.lods[..4].iter().all(|l| l.tris > 0) && m.ext[0] < 12.2 && m.ext[1] < 2.95, "{:?}", m.ext); let w = b.wheels((a.meshes.len() + i) as u32); assert!((0.25..0.65).contains(&w[0]) && (1.9..6.5).contains(&w[1]), "{w:?}") }
        let look = |p: &Pack, m: &Mesh| -> Vec<(Vec<[u16; 3]>, u32)> { let (l, v, t): (&[Meshlet], &[Vertex], &[u32]) = (bytemuck::cast_slice(p.section(1)), bytemuck::cast_slice(p.section(2)), bytemuck::cast_slice(p.section(3))); m.lods.iter().filter(|q| q.tris > 0).flat_map(|q| &l[q.first as usize..][..q.count as usize]).map(|c| (t[c.tris as usize..][..(c.counts >> 8) as usize].iter().flat_map(|t| (0..3).map(move |k| t >> (8 * k) & 255)).map(|i| v[(c.verts + i) as usize].p).collect(), c.material)).collect() };
        for (i, (x, y)) in a.meshes.iter().zip(&b.meshes).enumerate() { assert_eq!(x.name, y.name); if x.name.starts_with(b"car_") { assert!((x.ext[0] - y.ext[0]).abs() < 0.4 && (x.ext[1] - y.ext[1]).abs() < 0.35 && (x.ext[2] - y.ext[2]).abs() < 0.35, "{} {:?} {:?}", String::from_utf8_lossy(&x.name), x.ext, y.ext); let w = b.wheels(i as u32); assert!((0.25..0.55).contains(&w[0]) && (2.0..6.5).contains(&w[1]), "{w:?}") } else { assert!(look(&a, x) == look(&b, y)) } }
    }
}

#[cfg(test)] mod means {
    use super::*;
    /// Blocks of four modes, as Pillow decodes them; and the mean of a small level of a texture must agree with that of a larger one (needs assets/city.lsp).
    #[test] fn means_agree() {
        for (b, c) in [(0xc0d80bf672b1feff441affadffdf72afu128, [98, 97, 92]), (0x0adc04559b045519f450537bff2fb63fu128, [114, 110, 102]), (0x2036d58e16ca288f2142f5205b7f8e2du128, [108, 118, 66]), (0x800273ad21a5983927fd2f6a87ae7603u128, [105, 73, 53])] { assert_eq!(first_pixel(u128::to_be_bytes(b)).map(|v| (v * 255.0).round() as u8), c) }
        let Ok(p) = Pack::open(std::path::Path::new("assets/city.lsp")) else { return }; let (mut off, mut n) = (0.0, 0);
        for t in p.textures.iter().filter(|t| t.format & 1 == 0 && t.mips > 7) { let (a, b) = (p.mean(t, 5, |c| c), p.mean(t, 7, |c| c)); for c in 0..3 { off += (a[c] - b[c]).abs(); n += 1 } }
        assert!(n > 100 && off / (n as f32) < 0.02, "{} over {n}", off / n as f32)
    }
}
