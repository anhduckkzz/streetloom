//! Fuller trees out of the scanned ones: more leaves, larger crowns, and leaves that are near each other stored together, so that hidden ones are skipped.
use crate::{gpu::R, pack::{Lod, Mesh, Meshlet, Pack, Vertex}};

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

/// Names of the hedge pieces: a metre of hedge in three shapes, and its rounded end.
pub const HEDGE: [&str; 4] = ["hedge_0", "hedge_1", "hedge_2", "hedge_end"];
/// How far the end of a hedge reaches (metres).
pub const HEDGE_END: f32 = 0.30;
/// The surface of a hedge piece at `x` metres along it and at `t` from 0 (foot of one side) over the top to 1 (foot of the other), drawn in by `inset`.
fn clipped(piece: usize, x: f32, t: f32, inset: f32) -> [f32; 3] {
    let a = std::f32::consts::PI * (1.0 - t); let (s, c) = a.sin_cos(); let square = |v: f32| v.abs().powf(0.42).copysign(v); let k = piece as f32 * 2.1; let tau = std::f32::consts::TAU;
    // Neighbours meet where nothing bulges.
    let wave = if piece < 3 { (std::f32::consts::PI * x).sin().powi(2) } else { 0.0 }; let bulge = 0.028 * wave * ((tau * 1.3 * x + 7.0 * t + k).sin() + 0.7 * (tau * 2.6 * x - 11.0 * t + 2.0 * k).sin());
    let (wide, high) = if piece < 3 { (1.0, 1.0) } else { let r = (1.0 - (x / HEDGE_END).min(1.0).powi(2)).max(0.0).sqrt(); (r, 0.86 + 0.14 * r) };
    [x, square(c) * (0.33 + bulge - inset) * wide, -0.30 + square(s) * ((1.24 + bulge) * high - inset)]
}
/// Grows hedges out of the sprigs of a tree: a dark body with a thick coat of leaves. Without a tree that has plain leaf cards nothing changes.
pub fn hedges(pack: &mut Pack) -> R<()> {
    let (Some(tree), Ok(grass)) = (["tree_camphor", "tree_linden"].iter().find_map(|n| pack.mesh(n).ok()), pack.mesh("box_grass_sparse_grass")) else { return Ok(()) };
    let lod = pack.meshes[tree as usize].lods[1]; let (lets, verts): (&[Meshlet], &[Vertex]) = (bytemuck::cast_slice(pack.section(1)), bytemuck::cast_slice(pack.section(2)));
    let Some(from) = lets[lod.first as usize..][..lod.count as usize].iter().find(|m| pack.materials()[m.material as usize].flags & 1 != 0 && m.counts & 255 == 4 * CARDS as u32) else { return Ok(()) };
    // The picture holds four sprigs; a card is the outline of one: where its corners are across and up, and in the picture.
    let sprigs: Vec<[[f32; 4]; 4]> = verts[from.verts as usize..][..4 * CARDS].chunks_exact(4).map(|c| { let uv: [[f32; 2]; 4] = std::array::from_fn(|i| std::array::from_fn(|a| from.uv[a] + from.uv[a + 2] * c[i].uv[a] as f32 / 65535.0)); let cell: [f32; 2] = std::array::from_fn(|a| (uv.iter().map(|v| v[a]).sum::<f32>() * 0.5).floor()); uv.map(|v| [v[0] * 2.0 - cell[0] - 0.5, cell[1] + 1.0 - v[1] * 2.0, v[0], v[1]]) }).collect();
    let (mut leaf, mut body) = (pack.materials()[from.material as usize], pack.materials()[pack.material(grass) as usize]); let class = leaf.class; body.class = class; for (t, k) in leaf.tint.iter_mut().zip([0.80, 0.78, 0.66]) { *t *= k } for (t, k) in body.tint.iter_mut().zip([0.13, 0.23, 0.07]) { *t = k }
    let first = pack.add_materials(&[leaf, body]); let (mut meshes, mut lets, mut verts, mut tris) = (vec![], vec![], Vec::<Vertex>::new(), Vec::<u32>::new());
    for (piece, name) in HEDGE.iter().enumerate() {
        let long = if piece < 3 { 1.0 } else { HEDGE_END }; let mut dice = Dice(0x4ed6e + piece as u32); let (lo, ext) = ([-0.2, -0.55, -0.40], [long + 0.4, 1.10, 1.60]); let mid: [f32; 3] = std::array::from_fn(|a| lo[a] + 0.5 * ext[a]); let far = ext.iter().map(|e| e * e).sum::<f32>().sqrt() * 0.5;
        let mut mesh = Mesh { name: [0; 32], sphere: [mid[0], mid[1], mid[2], far], lo: [lo[0], lo[1], lo[2], 5.0], ext: [ext[0], ext[1], ext[2], 0.0], lods: Default::default() }; mesh.name[..name.len()].copy_from_slice(name.as_bytes());
        let facing = |x: f32, t: f32, inset: f32| { let e = 0.01; let d = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| b[i] - a[i]) }; let (u, v) = (d(clipped(piece, x - e, t, inset), clipped(piece, x + e, t, inset)), d(clipped(piece, x, (t - e).max(0.0), inset), clipped(piece, x, (t + e).min(1.0), inset))); unit([v[1] * u[2] - v[2] * u[1], v[2] * u[0] - v[0] * u[2], v[0] * u[1] - v[1] * u[0]].map(|c| -c)) };
        // Places above the ground, evenly spread around the outline.
        let ring: Vec<f32> = { let q: Vec<_> = (0..=2000).map(|i| (i as f32 / 2000.0, clipped(0, 0.0, i as f32 / 2000.0, 0.0))).collect(); let mut way = vec![0.0f32]; for w in q.windows(2) { way.push(way[way.len() - 1] + (w[1].1[1] - w[0].1[1]).hypot(w[1].1[2] - w[0].1[2])) } let all = way[2000]; (0..512).map(|i| { let k = way.partition_point(|v| *v < all * i as f32 / 512.0).min(2000); q[k] }).filter(|(_, p)| p[2] > 0.0).map(|(t, _)| t).collect() }; let around = &ring;
        // Every level keeps the first so many of these, and makes them larger.
        let full = (960.0 * if piece < 3 { 1.0 } else { 0.42 }) as usize; let spots: Vec<_> = (0..full).map(|_| { let (x, u) = (long * (0.5 + 0.5 * dice.next()), 0.5 + 0.5 * dice.next()); let t = around[((u * around.len() as f32) as usize).min(around.len() - 1)]; (x, t, dice.ball(), dice.next(), sprigs[((dice.next() * 0.5 + 0.5) * CARDS as f32) as usize % CARDS]) }).collect();
        for (level, (err, share, rows, along)) in [(0.0, 1.0, 14usize, 4usize), (0.012, 0.5, 10, 3), (0.035, 0.22, 8, 2), (0.09, 0.08, 6, 1), (0.25, 0.03, 6, 1)].into_iter().enumerate() {
            let start = lets.len() as u32; let mut total = 0;
            let mut store = |out: &[([f32; 3], [f32; 3], [f32; 2])], t: &[[u32; 3]], material: u32| {
                let (mut a, mut z) = ([f32::MAX; 3], [f32::MIN; 3]); for (q, ..) in out { for i in 0..3 { a[i] = a[i].min(q[i]); z[i] = z[i].max(q[i]) } } let c: [f32; 3] = std::array::from_fn(|i| (a[i] + z[i]) * 0.5); let r = out.iter().map(|(q, ..)| (0..3).map(|i| (q[i] - c[i]).powi(2)).sum::<f32>().sqrt()).fold(0.0, f32::max) * 1.0001 + 1e-4;
                lets.push(Meshlet { sphere: [c[0], c[1], c[2], r], cone: [0.0, 0.0, 1.0, 1.0], uv: [0.0, 0.0, 1.0, 1.0], verts: verts.len() as u32, tris: tris.len() as u32, counts: out.len() as u32 | (t.len() as u32) << 8, material });
                verts.extend(out.iter().map(|(p, n, uv)| Vertex { p: std::array::from_fn(|a| ((p[a] - lo[a]) / ext[a] * 65535.0).round().clamp(0.0, 65535.0) as u16), n: packed(*n), uv: uv.map(|v| (v * 65535.0).round().clamp(0.0, 65535.0) as u16), pad: 0 })); tris.extend(t.iter().map(|t| t[0] | t[1] << 8 | t[2] << 16)); total += t.len() as u32 };
            let along = if piece < 3 { along } else { along.max(2) }; let inset = 0.055; let grid: Vec<_> = (0..=along).flat_map(|i| (0..rows).map(move |j| (long * i as f32 / along as f32, j as f32 / (rows - 1) as f32))).map(|(x, t)| (clipped(piece, x, t, inset), facing(x.min(long * 0.97), t, inset), [x, t])).collect();
            for i in 0..along { let part = &grid[i * rows..(i + 2) * rows]; let r = rows as u32; let t: Vec<[u32; 3]> = (0..r - 1).flat_map(|j| [[j, j + r, j + r + 1], [j, j + r + 1, j + 1]]).collect(); store(part, &t, first + 1) }
            let mut cards: Vec<(f32, [([f32; 3], [f32; 3], [f32; 2]); 4])> = spots[..(full as f32 * share) as usize].iter().map(|(x, t, ball, turn, sprig)| {
                let p = clipped(piece, *x, *t, 0.06); let n = facing(*x, *t, 0.0); let size = 0.20 * (1.0 + 0.25 * turn) * f32::powf(share, -0.42);
                // Sprigs grow outwards and up, and lie half against the hedge.
                let up = unit(std::array::from_fn(|a| 0.55 * n[a] + 0.95 * ball[a] + if a == 2 { 0.35 } else { 0.0 })); let face = unit(std::array::from_fn(|a| n[a] + 0.55 * ball[(a + 1) % 3])); let side = unit([up[1] * face[2] - up[2] * face[1], up[2] * face[0] - up[0] * face[2], up[0] * face[1] - up[1] * face[0]]);
                let shade = unit(std::array::from_fn(|a| n[a] + 0.35 * ball[a] + if a == 2 { 0.15 } else { 0.0 })); let along = if level < 2 { x + 0.2 * t } else { *x };
                (along, sprig.map(|s| (std::array::from_fn(|a| { let v = p[a] + size * (up[a] * (s[1] - 0.35) + side[a] * s[0]); v.clamp(lo[a], lo[a] + ext[a]) }), shade, [s[2], s[3]])))
            }).collect(); cards.sort_by(|a, b| a.0.total_cmp(&b.0));
            for group in cards.chunks(CARDS) { let out: Vec<_> = group.iter().flat_map(|c| c.1).collect(); let t: Vec<[u32; 3]> = (0..group.len() as u32).flat_map(|k| [[4 * k, 4 * k + 1, 4 * k + 3], [4 * k, 4 * k + 3, 4 * k + 2]]).collect(); store(&out, &t, first) }
            mesh.lods[level] = Lod { first: start, count: lets.len() as u32 - start, err, tris: total };
        }
        meshes.push(mesh);
    }
    pack.extend(&meshes, &lets, &verts, &tris); Ok(())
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
