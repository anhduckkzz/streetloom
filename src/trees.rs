//! Fuller trees out of the scanned ones: more leaves, larger crowns, and leaves that are near each other stored together, so that hidden ones are skipped.
use crate::{gpu::R, pack::{Meshlet, Pack, Vertex}};

/// Leaf cards per cluster; a cluster holds 64 vertices.
const CARDS: usize = 16;
/// Levels of detail with twice the leaves.
const TWICE: usize = 2;
/// Trees of the pack, how much larger they stand in the street than they were scanned, and the height (metres, as scanned) below which they have no leaves, so that the view along a street stays open.
const TREES: [(&str, f32, f32); 3] = [("tree_jacaranda", 1.12, 4.3), ("tree_small", 1.3, 3.1), ("tree_island", 1.45, 0.0)];

struct Dice(u32);
impl Dice { /** Evenly spread over [-1, 1). */ fn next(&mut self) -> f32 { self.0 = self.0.wrapping_mul(747796405).wrapping_add(2891336453); let w = ((self.0 >> ((self.0 >> 28) + 4)) ^ self.0).wrapping_mul(277803737); ((w >> 22) ^ w) as f32 / 2147483648.0 - 1.0 } fn ball(&mut self) -> [f32; 3] { loop { let v = [self.next(), self.next(), self.next()]; if v.iter().map(|c| c * c).sum::<f32>() <= 1.0 { return v } } } }
fn unit(v: [f32; 3]) -> [f32; 3] { let l = v.iter().map(|c| c * c).sum::<f32>().sqrt().max(1e-9); v.map(|c| c / l) }
/// Directions in two bytes, as `vnormal` in common.glsl reads them.
fn packed(n: [f32; 3]) -> [i8; 2] { let s = n[0].abs() + n[1].abs() + n[2].abs(); let (x, y) = (n[0] / s, n[1] / s); let o = if n[2] < 0.0 { [(1.0 - y.abs()) * 1f32.copysign(x), (1.0 - x.abs()) * 1f32.copysign(y)] } else { [x, y] }; o.map(|v| (v * 127.0).round() as i8) }
fn open(n: [i8; 2]) -> [f32; 3] { let o = n.map(|v| (v as f32 / 127.0).max(-1.0)); let z = 1.0 - o[0].abs() - o[1].abs(); let t = (-z).max(0.0); unit([o[0] - t.copysign(o[0]), o[1] - t.copysign(o[1]), z]) }
/// Bits of the three coordinates in turn: near numbers are near places.
fn along(p: [f32; 3], lo: [f32; 4], ext: [f32; 4]) -> u32 { (0..3).map(|a| { let v = ((p[a] - lo[a]) / ext[a] * 1023.0) as u32; (0..10).map(|b| (v >> b & 1) << (3 * b + a)).sum::<u32>() }).sum() }

pub fn fuller(pack: &mut Pack) -> R<()> {
    let mut lets: Vec<Meshlet> = bytemuck::cast_slice(pack.section(1)).to_vec(); let mut verts: Vec<Vertex> = bytemuck::cast_slice(pack.section(2)).to_vec(); let tris: Vec<u32> = bytemuck::cast_slice(pack.section(3)).to_vec(); let flags: Vec<u32> = pack.materials().iter().map(|m| m.flags).collect();
    let quads = |m: &Meshlet| { let (v, t) = (m.counts & 255, m.counts >> 8); v % 4 == 0 && t * 2 == v && (0..t).all(|k| { let b = k / 2 * 4; tris[(m.tris + k) as usize] == if k % 2 == 0 { b | (b + 1) << 8 | (b + 2) << 16 } else { b | (b + 2) << 8 | (b + 3) << 16 } }) };
    for (name, size, clear) in TREES {
        let Ok(k) = pack.mesh(name) else { continue }; let mut mesh = pack.meshes[k as usize]; let (lo, ext) = (mesh.lo, mesh.ext); let mut far = mesh.sphere[3]; let mut dice = Dice(k ^ 0x5eed);
        for (level, lod) in mesh.lods.iter_mut().enumerate() {
            if lod.tris == 0 { continue } let old: Vec<Meshlet> = lets[lod.first as usize..][..lod.count as usize].to_vec(); let (leaves, wood): (Vec<_>, Vec<_>) = old.into_iter().partition(|m| flags[m.material as usize] & 1 != 0); lod.first = lets.len() as u32; lets.extend(&wood);
            // Leaves that are no plain cards stay as they are.
            let Some(full) = leaves.iter().find(|m| m.counts & 255 == 4 * CARDS as u32).filter(|f| leaves.iter().all(|m| quads(m) && m.material == f.material && m.uv == f.uv)).copied() else { lets.extend(&leaves); lod.count = (wood.len() + leaves.len()) as u32; continue };
            let mut cards: Vec<(u32, [([f32; 3], Vertex); 4])> = vec![];
            for m in &leaves { for c in verts[m.verts as usize..][..(m.counts & 255) as usize].chunks_exact(4) {
                let at: [([f32; 3], Vertex); 4] = std::array::from_fn(|i| (std::array::from_fn(|a| lo[a] + ext[a] * c[i].p[a] as f32 / 65535.0), c[i])); let mid: [f32; 3] = std::array::from_fn(|a| at.iter().map(|v| v.0[a]).sum::<f32>() / 4.0); let reach = at.iter().map(|v| (0..3).map(|a| (v.0[a] - mid[a]).powi(2)).sum::<f32>().sqrt()).fold(0.0, f32::max);
                if mid[2] < clear { continue }
                // Far away, larger cards fill a crown as well as more of them would, and cost nothing.
                if level >= TWICE { cards.push((along(mid, lo, ext), at.map(|(p, v)| (std::array::from_fn(|a| mid[a] + (p[a] - mid[a]) * 1.35), v)))); continue }
                cards.push((along(mid, lo, ext), at));
                // A second leaf close by: turned about the upright axis, and moved far enough to fill a gap but not to float.
                let (s, c) = (dice.next() * std::f32::consts::PI).sin_cos(); let b = dice.ball(); let mut to: [f32; 3] = std::array::from_fn(|a| mid[a] + b[a] * (0.16 + 1.1 * reach) * if a == 2 { 0.7 } else { 1.0 }); for a in 0..3 { let r = reach.min(ext[a] * 0.49); to[a] = to[a].clamp(lo[a] + r, lo[a] + ext[a] - r) }
                cards.push((along(to, lo, ext), at.map(|(p, v)| { let d: [f32; 3] = std::array::from_fn(|a| p[a] - mid[a]); ([to[0] + c * d[0] - s * d[1], to[1] + s * d[0] + c * d[1], to[2] + d[2]], v) })));
            } }
            cards.sort_by_key(|c| c.0); let mut place = leaves.iter().filter(|m| m.counts & 255 == 4 * CARDS as u32).map(|m| m.verts);
            for group in cards.chunks(CARDS) {
                let mut out = vec![]; for (_, card) in group { let b = dice.ball(); for (p, v) in card { let n = open(v.n); let n = unit(std::array::from_fn(|a| n[a] + 0.45 * b[a])); out.push(Vertex { p: std::array::from_fn(|a| ((p[a] - lo[a]) / ext[a] * 65535.0).round().clamp(0.0, 65535.0) as u16), n: packed(n), ..*v }) } }
                let p: Vec<[f32; 3]> = out.iter().map(|v| std::array::from_fn(|a| lo[a] + ext[a] * v.p[a] as f32 / 65535.0)).collect(); let (mut a, mut z) = ([f32::MAX; 3], [f32::MIN; 3]); for q in &p { for i in 0..3 { a[i] = a[i].min(q[i]); z[i] = z[i].max(q[i]) } }
                let c: [f32; 3] = std::array::from_fn(|i| (a[i] + z[i]) / 2.0); let from = |c: &[f32]| p.iter().map(|q| (0..3).map(|i| (q[i] - c[i]).powi(2)).sum::<f32>().sqrt()).fold(0.0, f32::max) * 1.0001 + 1e-5; far = far.max(from(&mesh.sphere[..3]));
                // The first clusters take the room of the old ones.
                let first = match (out.len() == 4 * CARDS).then(|| place.next()).flatten() { Some(f) => { verts[f as usize..][..out.len()].copy_from_slice(&out); f } None => { verts.extend(&out); (verts.len() - out.len()) as u32 } };
                lets.push(Meshlet { sphere: [c[0], c[1], c[2], from(&c)], verts: first, counts: out.len() as u32 | (out.len() as u32 / 2) << 8, ..full });
            }
            lod.count = lets.len() as u32 - lod.first; lod.tris = lets[lod.first as usize..].iter().map(|m| m.counts >> 8).sum();
        }
        // The larger size is that of the box all positions refer to.
        mesh.sphere[3] = far; for v in [&mut mesh.sphere, &mut mesh.ext] { for c in v.iter_mut() { *c *= size } } for c in &mut mesh.lo[..3] { *c *= size }
        // The errors of the levels are rough guesses for trees and stay: LiDAR and shadows choose their level by them.
        for l in &mut mesh.lods { if l.tris > 0 { for m in &mut lets[l.first as usize..][..l.count as usize] { for c in &mut m.sphere { *c *= size } } } }
        pack.meshes[k as usize] = mesh;
    }
    let table = pack.meshes.clone(); pack.replace(0, bytemuck::cast_slice(&table)); pack.replace(1, bytemuck::cast_slice(&lets)); pack.replace(2, bytemuck::cast_slice(&verts)); Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    #[test] fn directions_survive_packing() { for v in [[0.0, 0.0, 1.0], [0.6, -0.64, 0.48], [-0.48, 0.6, -0.64], [0.0, 0.0, -1.0], [-0.8, -0.1, -0.59]] { let (a, b) = (unit(v), open(packed(unit(v)))); assert!((0..3).map(|i| a[i] * b[i]).sum::<f32>() > 0.999, "{a:?} {b:?}") } }
    #[test] fn twice_the_leaves_and_the_same_wood() {
        let path = std::path::Path::new("assets/city.lsp"); let (Ok(a), Ok(mut b)) = (Pack::open(path), Pack::open(path)) else { return }; fuller(&mut b).unwrap();
        let parts = |p: &Pack, k: usize, l: usize| { let all: &[Meshlet] = bytemuck::cast_slice(p.section(1)); let l = p.meshes[k].lods[l]; let mut n = [0; 2]; for m in &all[l.first as usize..][..l.count as usize] { n[(p.materials()[m.material as usize].flags & 1) as usize] += m.counts >> 8 } n };
        for (name, size, clear) in TREES { let k = a.mesh(name).unwrap() as usize; assert!((b.meshes[k].ext[2] / a.meshes[k].ext[2] - size).abs() < 1e-4);
            for l in 0..5 { let (x, y) = (parts(&a, k, l), parts(&b, k, l)); assert!(x[0] == y[0] && { let full = if l < TWICE { 2 * x[1] } else { x[1] }; if clear > 0.0 { y[1] <= full && 2 * y[1] > full } else { y[1] == full } } && y[0] + y[1] == b.meshes[k].lods[l].tris, "{name} {l} {x:?} {y:?}") }
            // Every vertex lies in the sphere of its cluster and of the tree.
            let (lets, verts): (&[Meshlet], &[Vertex]) = (bytemuck::cast_slice(b.section(1)), bytemuck::cast_slice(b.section(2))); let m = &b.meshes[k]; let mut width = vec![];
            for t in &lets[m.lods[0].first as usize..][..m.lods[0].count as usize] { for s in [m.sphere, t.sphere] { for v in &verts[t.verts as usize..][..(t.counts & 255) as usize] { let p = m.at(v.p); assert!((0..3).map(|i| (p[i] - s[i]).powi(2)).sum::<f32>().sqrt() <= s[3] * 1.0001 + 1e-3) } } width.push(t.sphere[3] / m.sphere[3]) }
            width.sort_by(f32::total_cmp); assert!(width[width.len() / 2] < 0.2) }
    }
}
