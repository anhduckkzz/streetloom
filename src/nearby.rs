//! Shapes on the GPU. What stands still is there all the time. Of vehicles and people the finest level is there only while one of them is near enough to a camera to be drawn with it, and the poses
//! of falls only while somebody falls; the rest waits in main memory. The picture is the same as with everything loaded: what a view may draw is loaded before it is drawn, and the space grows if need be.
use crate::{city::Scene, gpu::*, pack::{Lod, Mesh, Meshlet, Pack, Vertex}, scene::{Instance, TILE}, street::View};
use std::collections::HashMap;

const NONE: u32 = u32::MAX;
/// In the number of the first word of a cluster: counted from the beginning of its part, not from that of the buffer.
const OWN: u32 = 1 << 31;
/// Bytes of a cluster, a corner, and a word with texture coordinates or a triangle.
const SIZE: [u64; 3] = [64, 8, 4];
/// Room for this many of each at first.
const ROOM: [u32; 3] = [16 << 10, 768 << 10, 512 << 10];
/// Where the levels of a mesh begin in the shaders' `Mesh`.
const LODS: u64 = 80;

/// Levels of a mesh that come and go together. `host`: where its clusters, corners and words wait, and how many there are; `at`: where they are on the GPU.
struct Part { mesh: u32, levels: std::ops::Range<usize>, host: [(u32, u32); 3], at: Option<[u32; 3]>, seen: u64 }
/// Pieces of a buffer that are not in use, in order.
#[derive(Default)] struct Free(Vec<(u32, u32)>);
impl Free {
    fn take(&mut self, n: u32) -> Option<u32> { if n == 0 { return Some(0) } let i = self.0.iter().position(|f| f.1 >= n)?; let f = &mut self.0[i]; let at = f.0; f.0 += n; f.1 -= n; if f.1 == 0 { self.0.remove(i); } Some(at) }
    fn give(&mut self, at: u32, n: u32) {
        if n == 0 { return } let i = self.0.partition_point(|f| f.0 < at); self.0.insert(i, (at, n));
        for k in [i + 1, i] { if k > 0 && k < self.0.len() && self.0[k - 1].0 + self.0[k - 1].1 == self.0[k].0 { self.0[k - 1].1 += self.0[k].1; self.0.remove(k); } }
    }
}

pub struct Nearby {
    /// As the shaders have them, with all their levels.
    pub meshes: Vec<Mesh>, parts: Vec<Part>, of: Vec<[u32; 2]>, /** Where the corners and words of each waiting cluster are, see `OWN`. */ from: Vec<[u32; 2]>,
    /** Clusters, corners, words and the table of meshes. */ host: [Buf; 4], gpu: [Buf; 3], kept: [u32; 3], room: [u32; 3], free: [Free; 3], clock: u64,
    /// Instances that never move and have parts, by tile, and how many tiles the city has on a side if it repeats.
    still: HashMap<[i32; 2], Vec<Instance>>, side: i32,
}
/// What has to be copied before the next picture: clusters (0), corners (1), words (2) or levels in the table of meshes (3); from, to, bytes.
pub type Load = Vec<(usize, u64, u64, u64)>;

impl Nearby {
    /// What stays on the GPU comes back too, to be uploaded into `gpu`: clusters, corners and words.
    pub fn new(g: &Gpu, pack: &Pack, mut meshes: Vec<Mesh>, city: &Scene, draws: bool) -> R<(Nearby, [Vec<u8>; 3])> {
        use ash::vk::{BufferUsageFlags as U, MemoryPropertyFlags as M};
        let (all, vs, ts): (&[Meshlet], &[Vertex], &[u32]) = if draws { (bytemuck::cast_slice(pack.section(1)), bytemuck::cast_slice(pack.section(2)), bytemuck::cast_slice(pack.section(3))) } else { (&[], &[], &[]) };
        let mut parts: Vec<Part> = vec![]; let mut of = vec![[NONE; 2]; meshes.len()]; let mut whose = vec![NONE; all.len()];
        if draws { for (i, m) in meshes.iter().enumerate() {
            let starts = |v: &[&[u8]]| v.iter().any(|p| m.name.starts_with(p)); let n = m.lods.iter().take_while(|l| l.tris > 0).count(); let falls = starts(&[b"fall_", b"spill_"]); if n < 2 || !(falls || starts(&[b"car_", b"ped_", b"half_", b"ride_"])) { continue }
            for (k, levels) in [0..1, 1..n].into_iter().enumerate().take(1 + falls as usize) { of[i][k] = parts.len() as u32; for l in &m.lods[levels.clone()] { whose[l.first as usize..][..l.count as usize].fill(parts.len() as u32) } parts.push(Part { mesh: i as u32, levels, host: [(0, 0); 3], at: None, seen: 0 }) } } }
        // Texture coordinates and triangles that several clusters have in common are there once, as those of the many poses of a person are; if they belong to more than one part, they stay.
        let mut blobs: Vec<(Vec<u32>, u32, u32)> = vec![]; let mut known: HashMap<Vec<u32>, u32> = HashMap::new(); let mut blob = Vec::with_capacity(all.len());
        for (l, w) in all.iter().zip(&whose) { let words: Vec<u32> = vs[l.verts as usize..][..(l.counts & 255) as usize].iter().map(|v| v.uv[0] as u32 | (v.uv[1] as u32) << 16).chain(ts[l.tris as usize..][..(l.counts >> 8) as usize].iter().copied()).collect();
            let k = *known.entry(words).or_insert_with_key(|k| { blobs.push((k.clone(), *w, NONE)); blobs.len() as u32 - 1 }); if blobs[k as usize].1 != *w { blobs[k as usize].1 = NONE } blob.push(k) } drop(known);
        // One list for what stays (0) and one for what waits (1), of clusters, corners and words.
        let mut out: [[Vec<u8>; 3]; 2] = Default::default(); let count = |v: &[Vec<u8>; 3], k: usize| (v[k].len() as u64 / SIZE[k]) as u32; let mut corners: HashMap<(u32, u32), u32> = HashMap::new(); let mut from = vec![];
        let slim = |l: &Meshlet, to: &mut Vec<u8>| for v in &vs[l.verts as usize..][..(l.counts & 255) as usize] { to.extend_from_slice(&bytemuck::bytes_of(v)[..8]) };
        for (b, w, at) in &mut blobs { if *w == NONE { *at = count(&out[0], 2); out[0][2].extend_from_slice(bytemuck::cast_slice(b)) } }
        let mut moved = vec![0u32; all.len()];
        for (i, l) in all.iter().enumerate().filter(|(i, _)| whose[*i] == NONE) { let mut l = *l; let n = l.counts & 255; let at = *corners.entry((l.verts, n)).or_insert_with(|| { let at = count(&out[0], 1); slim(&l, &mut out[0][1]); at }); moved[i] = count(&out[0], 0); (l.verts, l.tris) = (at, blobs[blob[i] as usize].2 + n); out[0][0].extend_from_slice(bytemuck::bytes_of(&l)) }
        for m in &mut meshes { for l in &mut m.lods { if l.tris > 0 && whose.get(l.first as usize) == Some(&NONE) { l.first = moved[l.first as usize] } } }
        for (k, p) in parts.iter_mut().enumerate() { let m = &mut meshes[p.mesh as usize]; let first = [0, 1, 2].map(|k| count(&out[1], k)); corners.clear();
            for l in &mut m.lods[p.levels.clone()] { let old = l.first as usize; l.first = count(&out[1], 0) - first[0];
                for i in old..old + l.count as usize { let l = all[i]; let n = l.counts & 255; let at = *corners.entry((l.verts, n)).or_insert_with(|| { let at = count(&out[1], 1) - first[1]; slim(&l, &mut out[1][1]); at });
                    let b = &mut blobs[blob[i] as usize]; if b.2 == NONE { b.2 = (count(&out[1], 2) - first[2]) | OWN; out[1][2].extend_from_slice(bytemuck::cast_slice(&b.0)) } debug_assert!(b.1 == NONE || b.1 == k as u32); from.push([at, b.2 + n]); out[1][0].extend_from_slice(bytemuck::bytes_of(&l)) } }
            p.host = [0, 1, 2].map(|k| (first[k], count(&out[1], k) - first[k])) }
        let [stay, wait] = out; let kept = [0, 1, 2].map(|k| count(&stay, k)); let whole = [0, 1, 2].map(|k| count(&wait, k)); let room: [u32; 3] = std::array::from_fn(|k| ROOM[k].min(whole[k]));
        let (mut host, mut gpu) = (vec![], vec![]); for k in 0..3 { let b = g.buffer(wait[k].len() as u64, U::TRANSFER_SRC, &[M::HOST_VISIBLE | M::HOST_COHERENT])?; b.slice::<u8>(wait[k].len()).copy_from_slice(&wait[k]); host.push(b); gpu.push(Self::space(g, k, kept[k] + room[k])?) }
        let mut still: HashMap<[i32; 2], Vec<Instance>> = HashMap::new(); for o in &city.instances { if of[o.mesh as usize][0] != NONE { still.entry([o.tile & 0xffff, o.tile >> 16].map(|t| if city.wrap { t as i32 % city.side as i32 } else { t as i32 })).or_default().push(*o) } }
        host.push(g.buffer((meshes.len() * size_of::<Mesh>()) as u64, U::TRANSFER_SRC, &[M::HOST_VISIBLE | M::HOST_COHERENT])?); let mut me = Nearby { meshes, parts, of, from, host: host.try_into().ok().unwrap(), gpu: gpu.try_into().ok().unwrap(), kept, room, free: Default::default(), clock: 0, still, side: if city.wrap { city.side as i32 } else { 0 } }; me.empty(); let table = me.table(); me.host[3].slice::<Mesh>(table.len()).copy_from_slice(&table); Ok((me, stay))
    }
    fn space(g: &Gpu, k: usize, n: u32) -> R<Buf> { use ash::vk::{BufferUsageFlags as U, MemoryPropertyFlags as M}; g.buffer(n as u64 * SIZE[k], U::STORAGE_BUFFER | U::TRANSFER_DST | U::TRANSFER_SRC, &[M::DEVICE_LOCAL]) }
    fn empty(&mut self) { for p in &mut self.parts { p.at = None } for k in 0..3 { self.free[k] = Free(if self.room[k] > 0 { vec![(self.kept[k], self.room[k])] } else { vec![] }) } }
    pub fn buffers(&self) -> &[Buf; 3] { &self.gpu }
    pub fn source(&self, k: usize) -> &Buf { &self.host[k] }
    /// MiB of everything that comes and goes, and of the space there is for it.
    pub fn sizes(&self) -> [f64; 2] { [self.host[..3].iter().map(|b| b.size).sum::<u64>(), (0..3).map(|k| self.room[k] as u64 * SIZE[k]).sum()].map(|b| b as f64 / 1048576.0) }
    pub fn free(&self, g: &Gpu) { for b in self.host.iter().chain(&self.gpu) { g.free(b) } }
    /// The meshes as the shaders should have them before anything is loaded.
    pub fn table(&self) -> Vec<Mesh> { (0..self.meshes.len()).map(|i| { let mut m = self.meshes[i]; for k in 0..6 { m.lods[k] = self.lod(i, k) } m }).collect() }
    fn part(&self, mesh: usize, level: usize) -> Option<&Part> { self.of[mesh].iter().filter(|p| **p != NONE).map(|p| &self.parts[*p as usize]).find(|p| p.levels.contains(&level)) }
    /// A level as it is on the GPU now. In place of a finest one that is missing comes the next.
    fn lod(&self, mesh: usize, level: usize) -> Lod {
        let l = self.meshes[mesh].lods[level]; match self.part(mesh, level) { None => l, Some(Part { at: Some(at), .. }) => Lod { first: l.first + at[0], ..l }, Some(_) if level == 0 => { let n = self.lod(mesh, 1); Lod { first: n.first, count: n.count, ..l } } Some(_) => Lod { count: 0, first: 0, ..l } }
    }
    /// Which parts the views may draw. The tests are those of inst_cull.comp and lod.comp, a little more generous.
    fn seen(&mut self, moving: &[Instance], actors: usize, views: &[View], lod_px: f32) -> Vec<u32> {
        self.clock += 1; let clock = self.clock; let mut need = vec![]; let Nearby { meshes, parts, of, still, side, .. } = self;
        let mut look = |o: &Instance, mesh: usize, w: &View, more: f32| {
            let of = of[mesh]; if of.iter().all(|p| *p == NONE || parts[*p as usize].seen == clock) { return } let m = &meshes[mesh]; let dot = |a: &[f32], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; let s = m.sphere;
            let size = (0..3).map(|a| (0..3).map(|r| o.rows[r][a] * o.rows[r][a]).sum::<f32>()).fold(0.0, f32::max).sqrt(); if size <= 0.0 { return }
            let mut t = [(o.tile & 0xffff) as i32 - w.v.cam_tile[0], (o.tile >> 16) as i32 - w.v.cam_tile[1]]; if *side > 0 { t = t.map(|d| (d + *side / 2 + 2 * *side) % *side - *side / 2) }
            let c: [f32; 3] = std::array::from_fn(|r| dot(&o.rows[r], [s[0], s[1], s[2]]) + o.rows[r][3] + if r < 2 { t[r] as f32 * TILE as f32 } else { 0.0 } - w.v.cam[r]); let r = s[3] * size + more + 0.02; let far = dot(&c, c).sqrt(); let flat = w.ext[0] > 0.0;
            if !flat && (far - r >= w.v.fwd[3] || dot(&w.v.fwd, c) <= -r) || w.v.planes.iter().any(|p| dot(p, c) + p[3] <= -r) { return }
            let d = if flat { 1.0 } else { (far - s[3] * size).max(0.1) } * lod_px * 0.999; let fine = !(1..m.lo[3] as usize).any(|k| m.lods[k].err * size * w.v.cam[3] <= d);
            for (k, p) in of.into_iter().enumerate() { if p != NONE && (k == 1 || fine) && parts[p as usize].seen != clock { parts[p as usize].seen = clock; need.push(p) } }
        };
        // How far away the finest level of anything can still be drawn, for one pixel per metre at one metre.
        let coarse = meshes.iter().zip(of.iter()).filter(|(_, o)| o[0] != NONE).map(|(m, _)| m.lods[1].err).fold(0.0, f32::max);
        for w in views { let world = w.v.cam_tile[2] as usize; for o in &moving[world * actors..][..actors] { look(o, (o.mesh & 0xfff) as usize, w, 1.0) }
            let reach = if w.ext[0] > 0.0 { 1.5 * w.v.planes[0][3] } else { coarse * w.v.cam[3] / lod_px } + 8.0; let n = (reach / TILE as f32).ceil() as i32; if still.is_empty() { continue }
            let mut tiles: Vec<[i32; 2]> = (-n..=n).flat_map(|x| (-n..=n).map(move |y| [x, y])).filter(|t| (0..2).all(|a| { let from = t[a] as f32 * TILE as f32 - w.v.cam[a]; from < reach && from + TILE as f32 > -reach })).map(|t| std::array::from_fn(|a| { let v = t[a] + w.v.cam_tile[a]; if *side > 0 { v.rem_euclid(*side) } else { v } })).collect(); tiles.sort_unstable(); tiles.dedup();
            for t in tiles { for o in still.get(&t).into_iter().flatten() { look(o, o.mesh as usize, w, 0.0) } } }
        need.sort_unstable(); need
    }
    fn drop_part(&mut self, p: usize, lods: &mut Vec<u32>) { if let Some(at) = self.parts[p].at.take() { for k in 0..3 { self.free[k].give(at[k], self.parts[p].host[k].1) } lods.push(p as u32) } }
    /// Finds room for everything the views may draw and tells what to copy. `moving`: `actors` for each world. The GPU must be idle if this returns a larger space (true), which has only what stays: copy it from the old one.
    pub fn prepare(&mut self, g: &Gpu, moving: &[Instance], actors: usize, views: &[View], lod_px: f32) -> R<(Load, Option<[Buf; 3]>)> {
        let mut load = Load::new(); if self.parts.is_empty() { return Ok((load, None)) } let need = self.seen(moving, actors, views, lod_px); let mut missing: Vec<u32> = need.iter().copied().filter(|p| self.parts[*p as usize].at.is_none()).collect(); if missing.is_empty() { return Ok((load, None)) }
        let mut changed = vec![]; let mut old = None; let place = |me: &mut Self, p: u32| -> bool { let want = me.parts[p as usize].host; let mut at = [0; 3]; for k in 0..3 { match me.free[k].take(want[k].1) { Some(a) => at[k] = a, None => { for j in 0..k { me.free[j].give(at[j], want[j].1) } return false } } } me.parts[p as usize].at = Some(at); true };
        // What has not been seen for the longest time makes room first.
        let mut idle: Vec<u32> = (0..self.parts.len() as u32).filter(|p| self.parts[*p as usize].at.is_some() && self.parts[*p as usize].seen != self.clock).collect(); idle.sort_by_key(|p| std::cmp::Reverse((self.parts[*p as usize].seen, *p)));
        let mut done = 0; while done < missing.len() { if place(self, missing[done]) { done += 1 } else if let Some(p) = idle.pop() { self.drop_part(p as usize, &mut changed) } else {
            // Too small, or in pieces: everything anew, in more space if there is not half as much again as is needed.
            changed.extend((0..self.parts.len() as u32).filter(|p| self.parts[*p as usize].at.is_some())); missing = need.clone(); done = 0; let mut room = self.room; for k in 0..3 { let n: u32 = need.iter().map(|p| self.parts[*p as usize].host[k].1).sum(); if room[k] < n + n / 4 { room[k] = n + n / 2 } }
            if room != self.room { let made = [Self::space(g, 0, self.kept[0] + room[0])?, Self::space(g, 1, self.kept[1] + room[1])?, Self::space(g, 2, self.kept[2] + room[2])?]; let was = std::mem::replace(&mut self.gpu, made); if old.is_none() { old = Some(was) } else { for b in &was { g.free(b) } } self.room = room } self.empty() } }
        for p in &missing { let q = &self.parts[*p as usize]; let at = q.at.unwrap(); let (a, n) = q.host[0]; let lets = &mut self.host[0].slice::<Meshlet>((a + n) as usize)[a as usize..]; for (l, f) in lets.iter_mut().zip(&self.from[a as usize..]) { l.verts = f[0] + at[1]; l.tris = if f[1] & OWN != 0 { (f[1] & !OWN) + at[2] } else { f[1] } }
            for k in 0..3 { if q.host[k].1 > 0 { load.push((k, q.host[k].0 as u64 * SIZE[k], at[k] as u64 * SIZE[k], q.host[k].1 as u64 * SIZE[k])) } } }
        changed.extend(&missing); let mut changed: Vec<u32> = changed.into_iter().map(|p| self.parts[p as usize].mesh).collect(); changed.sort_unstable(); changed.dedup(); let table = self.host[3].slice::<Mesh>(self.meshes.len());
        for m in changed { for l in 0..6 { table[m as usize].lods[l] = self.lod(m as usize, l) } let at = m as u64 * size_of::<Mesh>() as u64 + LODS; load.push((3, at, at, 6 * size_of::<Lod>() as u64)) }
        Ok((load, old))
    }
    pub fn kept_bytes(&self, k: usize) -> u64 { self.kept[k] as u64 * SIZE[k] }
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn free_pieces_join() { let mut f = Free(vec![(10, 100)]); let a = [f.take(30), f.take(30), f.take(40), f.take(1)]; assert_eq!(a, [Some(10), Some(40), Some(70), None]); f.give(40, 30); f.give(10, 30); assert_eq!(f.0, [(10, 60)]); f.give(70, 40); assert_eq!(f.0, [(10, 100)]) }
}
