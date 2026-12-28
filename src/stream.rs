//! Keeps only the texture levels a frame reads in GPU memory. Everything else stays in the asset pack, which is mapped into RAM.
//!
//! Every texture is a sparse image of its full size, with 64 KiB pages bound only to the levels in use. A smaller image that starts at the needed
//! level would be simpler, but does not sample to the same bytes: with stretched, nearly parallel gradients the hardware rounds differently for it.
//! Cut-out textures, which rasterisation and LiDAR read as well, are ordinary images that are always complete.
use crate::{gpu::*, pack::{Files, Material, Pack, Texture}};
use ash::vk;
use std::{collections::BTreeMap, sync::Arc};

const PAGE: u64 = 64 << 10;
const BLOCK: u64 = 32 << 20;
const STAGE: u64 = 32 << 20;
const ALPHA: u32 = 1; // M_ALPHA in common.glsl
pub const MIB: f64 = 1048576.0;

struct Block { mem: vk::DeviceMemory, free: BTreeMap<u64, u64> }
impl Block {
    fn room(&self) -> u64 { self.free.values().sum() }
    fn new(g: &Gpu, size: u64, bits: u32) -> R<Block> { let mem = g.image_memory(size, bits)?; Ok(Block { mem, free: BTreeMap::from([(0, size)]) }) }
    /// Smallest hole that fits.
    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let (at, len) = self.free.iter().filter(|(o, l)| o.next_multiple_of(align) + size <= *o + *l).min_by_key(|(_, l)| **l).map(|(o, l)| (*o, *l))?; let o = at.next_multiple_of(align);
        self.free.remove(&at); if o > at { self.free.insert(at, o - at); } if at + len > o + size { self.free.insert(o + size, at + len - o - size); } Some(o)
    }
    fn give(&mut self, mut at: u64, mut len: u64) {
        if let Some((o, l)) = self.free.range(..at).next_back().map(|(o, l)| (*o, *l)) { if o + l == at { self.free.remove(&o); (at, len) = (o, l + len) } }
        if let Some(l) = self.free.remove(&(at + len)) { len += l } self.free.insert(at, len);
    }
}

type Piece = (usize, u64, u64); // block, offset, size
/// Memory is given out per unit: one unit per level, and one for all levels from `tail` on, which share a page.
struct Tex { t: Texture, img: vk::Image, view: vk::ImageView, own: Option<vk::DeviceMemory>, tile: vk::Extent3D, tail: u32, tail_at: u64, tail_size: u64, mem: Vec<Vec<Piece>>, last: Vec<u64>, need: u32, asked: u32 }
impl Tex {
    /// Finest unit that is resident; units from there on all are.
    fn first(&self) -> usize { self.mem.iter().position(|m| !m.is_empty()).unwrap_or(self.mem.len()) }
    fn size(&self, k: u32) -> (u32, u32) { ((self.t.w >> k).max(1), (self.t.h >> k).max(1)) }
    fn bytes(&self, u: u32) -> u64 { if u == self.tail { return self.tail_size } let (w, h) = self.size(u); w.div_ceil(self.tile.width) as u64 * h.div_ceil(self.tile.height) as u64 * PAGE }
}

/// What the last frame did. `pool`: memory set aside for streamed levels, `used`: the part of it in use, `fixed`: ordinary images; all in bytes.
#[derive(Clone, Copy, Default)] pub struct Load { pub pool: u64, pub used: u64, pub fixed: u64, pub uploads: u32, pub bytes: u64, pub evicted: u32 }

/// `soft`: pool size kept by throwing out the least recently used levels; it only grows past this when a single frame needs more.
/// `budget`: limit for all GPU memory of this process, 0 for none.
pub struct Stream { files: Arc<Files>, tex: Vec<Tex>, pool: Vec<Block>, bits: u32, stage: Buf, fill: u64, tick: u64, start: u64, soft: u64, budget: u64, dropped: Vec<(usize, u32)>, bound: vk::Semaphore, fence: vk::Fence, waiting: bool, pub load: Load }

fn format(f: u32) -> vk::Format { match f { 0 => vk::Format::BC7_SRGB_BLOCK, 1 => vk::Format::BC5_UNORM_BLOCK, 2 => vk::Format::BC7_UNORM_BLOCK, _ => vk::Format::E5B9G9R9_UFLOAT_PACK32 } }
/// Submits what has been recorded, waiting for the semaphore first if there is one, and starts a new command buffer.
pub type Flush<'a> = &'a dyn Fn(Option<vk::Semaphore>) -> R<()>;

impl Stream {
    /// `full`: ordinary images for everything, no streaming; also used on GPUs without sparse images.
    pub fn new(g: &Gpu, pack: &Pack, soft: u64, budget: u64, full: bool, cb: vk::CommandBuffer, flush: Flush) -> R<Stream> { unsafe {
        let d = &g.dev; let mats: &[Material] = bytemuck::cast_slice(pack.section(4)); let full = full || !g.sparse; let mut whole = vec![full; pack.textures.len()];
        for m in mats { if m.flags & ALPHA != 0 { if let Some(w) = whole.get_mut(m.tex[0] as usize) { *w = true } } }
        let stage = g.buffer(STAGE, vk::BufferUsageFlags::TRANSFER_SRC, &[vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT])?;
        let mut s = Stream { files: pack.files.clone(), tex: vec![], pool: vec![], bits: !0, stage, fill: 0, tick: 0, start: 0, soft, budget, dropped: vec![], bound: d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?, fence: d.create_fence(&vk::FenceCreateInfo::default(), None)?, waiting: false, load: Load::default() };
        for (t, whole) in pack.textures.iter().zip(whole) {
            let f = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY; let ci = vk::ImageCreateInfo::default().flags(if whole { vk::ImageCreateFlags::empty() } else { f }).image_type(vk::ImageType::TYPE_2D).format(format(t.format)).extent(vk::Extent3D { width: t.w, height: t.h, depth: 1 }).mip_levels(t.mips).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
            let img = d.create_image(&ci, None)?; let r = d.get_image_memory_requirements(img); let mut own = None; let (mut tile, mut tail, mut tail_at, mut tail_size) = (vk::Extent3D::default(), 0, 0, 0);
            if whole { let m = g.image_memory(r.size, r.memory_type_bits)?; d.bind_image_memory(img, m, 0)?; own = Some(m); s.load.fixed += r.size } else {
                let q = d.get_image_sparse_memory_requirements(img); let q = q.first().ok_or("no sparse layout for a texture")?; if r.alignment != PAGE { return Err("unexpected page size of sparse images".into()) }
                (tile, tail, tail_at, tail_size) = (q.format_properties.image_granularity, q.image_mip_tail_first_lod.min(t.mips), q.image_mip_tail_offset, q.image_mip_tail_size); s.bits &= r.memory_type_bits }
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(format(t.format)).subresource_range(levels(0, t.mips)), None)?;
            let units = if whole { 0 } else if tail < t.mips { tail + 1 } else { tail } as usize; s.tex.push(Tex { t: *t, img, view, own, tile, tail, tail_at, tail_size, mem: vec![vec![]; units], last: vec![0; units], need: u32::MAX, asked: u32::MAX });
        }
        for i in 0..s.tex.len() { let (img, n) = (s.tex[i].img, s.tex[i].t.mips); if s.tex[i].own.is_some() { s.copy(g, i, 0, n, cb, flush)? } else { layout(g, cb, img, levels(0, n), vk::ImageLayout::UNDEFINED, vk::ImageLayout::READ_ONLY_OPTIMAL) } }
        s.load.bytes = 0; Ok(s)
    } }
    pub fn views(&self) -> impl Iterator<Item = vk::ImageView> + '_ { self.tex.iter().map(|t| t.view) }
    /// Call once per frame, before the updates for its batches of cameras.
    pub fn begin_frame(&mut self) { self.start = self.tick + 1; (self.load.uploads, self.load.bytes, self.load.evicted) = (0, 0, 0); for t in &mut self.tex { t.asked = u32::MAX } }
    /// Bytes of the levels asked for in this frame, from the finest one down.
    pub fn asked(&self) -> u64 { self.tex.iter().filter(|t| t.asked != u32::MAX).map(|t| (t.asked..t.t.mips).map(|k| t.t.level_bytes(k)).sum::<u64>()).sum() }

    /// Makes every level in `need` resident (u32::MAX: texture not used by this batch). Records the copies into `cb`; page binding runs on the queue
    /// meanwhile, and `pending` gives the semaphore that the next submission has to wait for.
    /// Runs while the GPU works on something that reads no streamed texture.
    pub fn update(&mut self, g: &Gpu, need: &[u32], cb: vk::CommandBuffer, flush: Flush) -> R<()> {
        self.tick += 1; self.fill = 0; let mut want = vec![];
        for (i, t) in self.tex.iter_mut().enumerate() { t.need = need[i]; if t.need == u32::MAX { continue } t.need = t.need.min(t.t.mips - 1); t.asked = t.asked.min(t.need); if t.own.is_some() { continue }
            let u = t.need.min(t.mem.len() as u32 - 1); for l in &mut t.last[u as usize..] { *l = self.tick } let have = t.first() as u32; if have > u { want.push((i, u, have)) } }
        if want.is_empty() { return Ok(()) }
        for &(i, u, have) in &want { for k in (u..have).rev() { let p = self.place(g, i, k)?; self.tex[i].mem[k as usize] = p; self.load.used += self.tex[i].bytes(k) } }
        unsafe { self.bind(g, &want)? }
        for (i, u, have) in want { let t = &self.tex[i]; let end = if have == t.mem.len() as u32 { t.t.mips } else { have }; unsafe { self.copy(g, i, u, end, cb, flush)? } self.load.uploads += 1 } Ok(())
    }
    pub fn pending(&mut self) -> Option<vk::Semaphore> { std::mem::take(&mut self.waiting).then_some(self.bound) }
    /// Memory for one unit: one piece if there is a hole of that size, single pages otherwise.
    fn place(&mut self, g: &Gpu, i: usize, u: u32) -> R<Vec<Piece>> { let size = self.tex[i].bytes(u); loop {
        for (b, p) in self.pool.iter_mut().enumerate() { if let Some(o) = p.take(size, PAGE) { return Ok(vec![(b, o, size)]) } }
        if u != self.tex[i].tail && self.pool.iter().map(|b| b.room()).sum::<u64>() >= size { let mut v = vec![]; for (b, p) in self.pool.iter_mut().enumerate() { while v.len() as u64 * PAGE < size { let Some(o) = p.take(PAGE, PAGE) else { break }; v.push((b, o, PAGE)) } } return Ok(v) }
        let more = BLOCK.max(size); let have = self.load.pool; let room = |s: &Self| if s.budget == 0 { u64::MAX } else { s.budget.saturating_sub(g.vram().unwrap_or(0)) }; let mut fits = None;
        if have + more <= self.soft { let f = room(self) >= more; fits = Some(f); if f { self.grow(g, more)?; continue } }
        // Oldest level not used since `since`. Earlier batches of this frame have finished shading, so their levels may go as well, but only to stay within the budget.
        let oldest = |s: &Self, since: u64| s.tex.iter().enumerate().filter_map(|(j, t)| { let k = t.first(); (k < t.mem.len() && t.last[k] < since).then(|| (t.last[k], j, k)) }).min();
        if let Some((_, j, k)) = oldest(self, self.start) { self.release(j, k as u32); self.load.evicted += 1; continue }
        if fits.unwrap_or_else(|| room(self) >= more) { self.grow(g, more)?; continue }
        if let Some((_, j, k)) = oldest(self, self.tick) { self.release(j, k as u32); self.load.evicted += 1; continue }
        let used = g.vram().unwrap_or(0); return Err(format!("the GPU memory budget of {:.0} MiB is too small: the frame read {:.0} MiB of textures so far, and only {:.0} MiB are left for them next to {:.0} MiB for everything else. Raise the budget, or use fewer or smaller cameras", self.budget as f64 / MIB, self.asked() as f64 / MIB, (self.budget.saturating_sub(used) + have) as f64 / MIB, used.saturating_sub(have) as f64 / MIB).into())
    } }
    fn grow(&mut self, g: &Gpu, size: u64) -> R<()> { self.pool.push(Block::new(g, size, self.bits)?); self.load.pool += size; Ok(()) }
    fn release(&mut self, i: usize, u: u32) { for (b, o, n) in std::mem::take(&mut self.tex[i].mem[u as usize]) { self.pool[b].give(o, n); self.load.used -= n } self.dropped.push((i, u)) }
    /// Page tables: first lets go of the dropped levels, then binds units [u, have) of every texture in `want`.
    unsafe fn bind(&mut self, g: &Gpu, want: &[(usize, u32, u32)]) -> R<()> {
        let mut parts: BTreeMap<usize, (Vec<vk::SparseImageMemoryBind>, Vec<vk::SparseMemoryBind>)> = BTreeMap::new();
        for (i, u) in self.dropped.drain(..) { let t = &self.tex[i]; if !t.mem[u as usize].is_empty() { continue } let e = parts.entry(i).or_default(); if u == t.tail { e.1.push(vk::SparseMemoryBind { resource_offset: t.tail_at, size: t.tail_size, ..Default::default() }) } else { let (w, h) = t.size(u); e.0.push(area(u, 0, 0, w, h)) } }
        for &(i, u, have) in want { let t = &self.tex[i]; let e = parts.entry(i).or_default(); for u in u..have { let m = &t.mem[u as usize]; let at = |p: &Piece| (self.pool[p.0].mem, p.1);
            if u == t.tail { let (memory, memory_offset) = at(&m[0]); e.1.push(vk::SparseMemoryBind { resource_offset: t.tail_at, size: t.tail_size, memory, memory_offset, ..Default::default() }); continue }
            let (w, h) = t.size(u); let n = w.div_ceil(t.tile.width); let single = m.len() == 1; for (k, p) in m.iter().enumerate() { let (memory, memory_offset) = at(p); let (x, y) = (k as u32 % n * t.tile.width, k as u32 / n * t.tile.height); let a = if single { area(u, 0, 0, w, h) } else { area(u, x, y, (w - x).min(t.tile.width), (h - y).min(t.tile.height)) }; e.0.push(vk::SparseImageMemoryBind { memory, memory_offset, ..a }) } } }
        let a: Vec<_> = parts.iter().filter(|(_, p)| !p.0.is_empty()).map(|(i, p)| vk::SparseImageMemoryBindInfo::default().image(self.tex[*i].img).binds(&p.0)).collect(); let b: Vec<_> = parts.iter().filter(|(_, p)| !p.1.is_empty()).map(|(i, p)| vk::SparseImageOpaqueMemoryBindInfo::default().image(self.tex[*i].img).binds(&p.1)).collect(); let sem = [self.bound];
        let bi = vk::BindSparseInfo::default().image_binds(&a).image_opaque_binds(&b); if want.is_empty() { if !parts.is_empty() { g.dev.queue_bind_sparse(g.q_bind, &[bi], self.fence)?; g.dev.wait_for_fences(&[self.fence], true, 60_000_000_000)?; g.dev.reset_fences(&[self.fence])? } } else { g.dev.queue_bind_sparse(g.q_bind, &[bi.signal_semaphores(&sem)], vk::Fence::null())?; self.waiting = true } Ok(())
    }
    /// Forgets every streamed level and returns the pool to the driver, for example after an error. The GPU must be idle.
    pub fn clear(&mut self, g: &Gpu) -> R<()> { unsafe {
        if let Some(s) = self.pending() { let w = [vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)]; g.dev.queue_submit2(g.q, &[vk::SubmitInfo2::default().wait_semaphore_infos(&w)], vk::Fence::null())?; g.dev.device_wait_idle()? }
        for i in 0..self.tex.len() { for u in 0..self.tex[i].mem.len() { if !self.tex[i].mem[u].is_empty() { self.release(i, u as u32) } } } self.bind(g, &[])?; for b in self.pool.drain(..) { g.dev.free_memory(b.mem, None) } self.load.pool = 0; Ok(())
    } }
    /// Fills levels [from, to) of a texture from the pack.
    unsafe fn copy(&mut self, g: &Gpu, i: usize, from: u32, to: u32, cb: vk::CommandBuffer, flush: Flush) -> R<()> {
        use vk::ImageLayout as L; let (t, img) = (self.tex[i].t, self.tex[i].img); let mut at = t.offset + (0..from).map(|k| t.level_bytes(k)).sum::<u64>(); layout(g, cb, img, levels(from, to - from), L::UNDEFINED, L::TRANSFER_DST_OPTIMAL);
        for k in from..to { let n = t.level_bytes(k); if self.fill + n > STAGE { let s = self.pending(); flush(s)?; self.fill = 0 }
            self.files.texels(at, &mut self.stage.slice::<u8>(STAGE as usize)[self.fill as usize..][..n as usize]); let (width, height) = self.tex[i].size(k);
            let c = [vk::BufferImageCopy::default().buffer_offset(self.fill).image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: k, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width, height, depth: 1 })];
            g.dev.cmd_copy_buffer_to_image(cb, self.stage.raw, img, L::TRANSFER_DST_OPTIMAL, &c); self.fill += n; at += n; self.load.bytes += n }
        layout(g, cb, img, levels(from, to - from), L::TRANSFER_DST_OPTIMAL, L::READ_ONLY_OPTIMAL); Ok(())
    }
    /// The GPU must be idle.
    pub fn destroy(&mut self, g: &Gpu) { let _ = self.clear(g); unsafe { for t in &self.tex { g.dev.destroy_image_view(t.view, None); g.dev.destroy_image(t.img, None); if let Some(m) = t.own { g.dev.free_memory(m, None) } } g.dev.destroy_semaphore(self.bound, None); g.dev.destroy_fence(self.fence, None) } g.free(&self.stage) }
}
fn levels(from: u32, n: u32) -> vk::ImageSubresourceRange { vk::ImageSubresourceRange { base_mip_level: from, level_count: n, ..range(vk::ImageAspectFlags::COLOR) } }
fn area(mip_level: u32, x: u32, y: u32, width: u32, height: u32) -> vk::SparseImageMemoryBind { vk::SparseImageMemoryBind { subresource: vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level, array_layer: 0 }, offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 }, extent: vk::Extent3D { width, height, depth: 1 }, ..Default::default() } }
unsafe fn layout(g: &Gpu, cb: vk::CommandBuffer, img: vk::Image, r: vk::ImageSubresourceRange, a: vk::ImageLayout, b: vk::ImageLayout) {
    let s = vk::PipelineStageFlags2::ALL_COMMANDS; let m = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE; let m = [vk::ImageMemoryBarrier2 { image: img, subresource_range: r, old_layout: a, new_layout: b, src_stage_mask: s, dst_stage_mask: s, src_access_mask: m, dst_access_mask: m, ..Default::default() }]; g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&m))
}

#[cfg(test)] mod tests {
    use super::*;
    /// Random takes and gives never overlap, respect alignment, and leave one whole hole at the end.
    #[test] fn holes() {
        let size = 32 << 20; let mut b = Block { mem: vk::DeviceMemory::null(), free: BTreeMap::from([(0, size)]) }; let mut held: Vec<(u64, u64)> = vec![]; let mut r = crate::scene::Rng::new(5); let mut full = 0;
        for _ in 0..20000 {
            if held.is_empty() || r.below(5) < 3 { let (n, a) = ((r.below(1400) as u64 + 1) * 4096, 1u64 << (10 + r.below(8))); if let Some(o) = b.take(n, a) { assert!(o % a == 0 && o + n <= size && held.iter().all(|h| o + n <= h.0 || h.0 + h.1 <= o)); held.push((o, n)) } else { full += 1 } }
            else { let h = held.swap_remove(r.below(held.len())); b.give(h.0, h.1) }
            assert_eq!(b.free.values().sum::<u64>() + held.iter().map(|h| h.1).sum::<u64>(), size);
        }
        for h in held { b.give(h.0, h.1) } assert!(full > 0 && b.free == BTreeMap::from([(0, size)]));
    }
}
