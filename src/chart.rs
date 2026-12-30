//! The map as data: lanes and how they connect, what is painted on the road, lights and signs. `json` gives all of it at once, in metres in the city; `streetloom.hdmap` in Python does the rest.
use crate::{city::Scene, net::{wrap, Net, Rule, NONE}, pack::Pack, scene::TILE, sim::Sim};
use std::{collections::HashMap, fmt::Write};

#[derive(Clone, Copy, PartialEq, Eq, Debug)] pub enum MarkKind { Line, Crosswalk, Stop, Arrow, Parking }
/// Something painted. A line is given by its middle, everything else by its outline. `style`: of a line, seen along it from left to right; of an arrow, where it points.
#[derive(Clone, Debug)] pub struct Mark { pub kind: MarkKind, pub style: &'static str, pub yellow: bool, pub width: f64, /** Metres painted and left out, 0 and 0 if unbroken. */ pub dash: [f64; 2], pub at: Vec<[f64; 3]>, /** For lines, where on the pattern of dashes each point is: gap / 2 + n (dash + gap) begins a dash. */ pub s: Vec<f64> }
/// Styles from what is on the left and on the right.
pub fn style(left: bool, right: Option<bool>) -> &'static str { match (left, right) { (false, None) => "solid", (true, None) => "dashed", (false, Some(false)) => "double_solid", (true, Some(true)) => "double_dashed", (false, Some(true)) => "solid_dashed", (true, Some(false)) => "dashed_solid" } }

/// Finds the lanes at a place.
struct Lanes<'a> { net: &'a Net, cells: HashMap<(i32, i32), Vec<(u32, f64)>>, round: i32 }
impl Lanes<'_> {
    fn new(net: &Net) -> Lanes<'_> { let mut l = Lanes { net, cells: HashMap::new(), round: (net.size / 4.0).ceil() as i32 }; for (i, p) in net.paths.iter().enumerate() { let n = (p.len / 1.5).ceil().max(1.0) as usize; for k in 0..=n { let s = p.len * k as f64 / n as f64; let q = p.pose(s); let c = l.cell(q.x, q.y); l.cells.entry(c).or_default().push((i as u32, s)) } } l }
    fn cell(&self, x: f64, y: f64) -> (i32, i32) { ((x.rem_euclid(self.net.size) / 4.0) as i32, (y.rem_euclid(self.net.size) / 4.0) as i32) }
    /// The lane there, outside junctions if there is one, and whether it runs along `yaw`.
    fn at(&self, p: [f64; 3], yaw: f64, but: u32) -> Option<(u32, bool)> {
        let c = self.cell(p[0], p[1]); let mut best: Option<(f64, u32, bool)> = None; let size = self.net.size;
        for dy in -1..=1 { for dx in -1..=1 { for (i, s) in self.cells.get(&((c.0 + dx).rem_euclid(self.round), (c.1 + dy).rem_euclid(self.round))).into_iter().flatten() { if *i == but { continue } let w = &self.net.paths[*i as usize]; let q = w.pose(*s); let (x, y) = (wrap(p[0] - q.x, size), wrap(p[1] - q.y, size)); let (sn, k) = q.yaw.sin_cos();
            let (along, side) = (x * k + y * sn, (y * k - x * sn).abs()); if along.abs() > 1.2 || side > 0.5 * w.width || (p[2] - q.z).abs() > 1.5 { continue } let turn = (yaw - q.yaw).cos(); if turn.abs() < 0.7 { continue } let d = side + if w.junction.is_some() { 50.0 } else { 0.0 }; if best.is_none_or(|b| d < b.0) { best = Some((d, *i, turn > 0.0)) } } } }
        best.map(|b| (b.1, b.2))
    }
    /// The lanes left and right of a line.
    fn beside(&self, at: &[[f64; 3]]) -> [u32; 2] {
        if at.len() < 2 { return [NONE; 2] } let k = (at.len() - 1) / 2; let (a, b) = (at[k], at[k + 1]); let yaw = (b[1] - a[1]).atan2(b[0] - a[0]); let (s, c) = yaw.sin_cos(); [1.0, -1.0].map(|d| self.at([0.5 * (a[0] + b[0]) - s * d, 0.5 * (a[1] + b[1]) + c * d, 0.5 * (a[2] + b[2])], yaw, NONE).map_or(NONE, |l| l.0))
    }
}

fn num(o: &mut String, v: f64) { let v = (v * 1000.0).round() / 1000.0; let _ = write!(o, "{}", if v == 0.0 { 0.0 } else { v }); }
fn list<T>(o: &mut String, name: &str, v: impl IntoIterator<Item = T>, mut f: impl FnMut(&mut String, T)) { let _ = write!(o, "\"{name}\":["); for (i, x) in v.into_iter().enumerate() { if i > 0 { o.push(',') } f(o, x) } o.push(']') }
fn nums(o: &mut String, v: &[f64]) { o.push('['); for (i, x) in v.iter().enumerate() { if i > 0 { o.push(',') } num(o, *x) } o.push(']') }
fn id(o: &mut String, v: u32) { if v == NONE { o.push_str("null") } else { let _ = write!(o, "{v}"); } }

pub fn json(sim: &Sim, scene: &Scene, signs: &[(u32, String)]) -> String {
    let net = &sim.town.net; let lanes = Lanes::new(net); let mut o = String::from("{"); let _ = write!(o, "\"size\":{},\"repeats\":{},\"origin\":[{},{}],", net.size, net.grid, net.origin[0], net.origin[1]);
    list(&mut o, "lanes", net.paths.iter().enumerate(), |o, (i, p)| {
        let coarse = (p.len / 2.0).ceil().max(1.0) as usize; let yaws: Vec<f64> = (0..=coarse).map(|k| p.pose(p.len * k as f64 / coarse as f64).yaw).collect(); let bent = yaws.windows(2).any(|y| (y[1] - y[0]).sin().abs() > 0.03); let n = if bent { (p.len / 0.5).ceil().max(4.0) as usize } else { coarse }; let at: Vec<_> = (0..=n).map(|k| p.pose(p.len * k as f64 / n as f64)).collect(); let _ = write!(o, "{{\"id\":{i},\"junction\":"); id(o, p.junction.unwrap_or(NONE)); let _ = write!(o, ",\"turn\":\"{}\",\"width\":", ["none", "straight", "right", "left"][p.turn as usize & 3]); num(o, p.width); o.push_str(",\"speed_limit\":"); num(o, p.limit);
        let ruled = p.next.iter().map(|n| &net.paths[*n as usize]).any(|n| n.junction.is_some() && (n.light.is_some() || n.rule != Rule::Free)); o.push_str(",\"stop\":"); if ruled { num(o, p.stop) } else { o.push_str("null") } let _ = write!(o, ",\"phase\":{},\"rule\":\"{}\",", p.light.map_or("null".into(), |l| l.to_string()), if p.light.is_some() { "light" } else { match p.rule { Rule::Free => "free", Rule::Yield => "yield", Rule::Stop => "stop" } });
        list(o, "next", &p.next, |o, n| id(o, *n)); o.push(','); list(o, "prev", &p.prev, |o, n| id(o, *n)); o.push(',');
        // Neighbours: who lies beside most of the lane.
        for (name, side) in [("left", 1.0), ("right", -1.0)] { let mut seen: HashMap<(u32, bool), usize> = HashMap::new(); if p.junction.is_none() { for q in &at { let (s, c) = q.yaw.sin_cos(); let d = side * (0.5 * p.width + 0.8); if let Some(l) = lanes.at([q.x - s * d, q.y + c * d, q.z], q.yaw, i as u32) { if net.paths[l.0 as usize].junction.is_none() { *seen.entry(l).or_default() += 1 } } } }
            let _ = write!(o, "\"{name}\":"); match seen.into_iter().max_by_key(|x| (x.1, NONE - x.0 .0)).filter(|x| x.1 * 3 > at.len()) { Some(((l, same), _)) => { let _ = write!(o, "{{\"lane\":{l},\"same_direction\":{same},\"change\":{}}}", p.beside.iter().any(|b| b.other == l)); } None => o.push_str("null") } o.push(',') }
        list(o, "crossings", &p.crossings, |o, c| { let _ = write!(o, "{}", c.1); }); o.push(','); list(o, "points", &at, |o, q| nums(o, &[q.x, q.y, q.z])); o.push('}') });
    o.push(','); list(&mut o, "marks", scene.marks.iter().enumerate(), |o, (i, m)| {
        let _ = write!(o, "{{\"id\":{i},\"kind\":\"{}\",\"style\":\"{}\",\"color\":\"{}\",\"width\":", match m.kind { MarkKind::Line => "line", MarkKind::Crosswalk => "crosswalk", MarkKind::Stop => "stop_line", MarkKind::Arrow => "arrow", MarkKind::Parking => "parking" }, m.style, if m.yellow { "yellow" } else { "white" }); num(o, m.width); o.push_str(",\"dash\":"); nums(o, &m.dash);
        let [l, r] = if m.kind == MarkKind::Line { lanes.beside(&m.at) } else { [NONE; 2] }; o.push_str(",\"left\":"); id(o, l); o.push_str(",\"right\":"); id(o, r); o.push(','); if !m.s.is_empty() { o.push_str("\"s\":"); nums(o, &m.s); o.push(',') } list(o, "points", &m.at, |o, p| nums(o, p)); o.push('}') });
    o.push(','); list(&mut o, "crossings", net.crossings.iter().enumerate(), |o, (i, c)| { let w = &net.walks[c.walk as usize]; let _ = write!(o, "{{\"id\":{i},\"light\":{},", c.light.map_or("null".into(), |l| format!("[{},{}]", l.0, l.1))); list(o, "lanes", &c.hits, |o, h| id(o, h.0)); o.push(','); list(o, "points", [c.kerb, w.len - c.kerb], |o, s| { let q = w.at(s, true); nums(o, &q[..3]) }); o.push('}') });
    o.push(','); list(&mut o, "walks", net.walks.iter().filter(|w| w.crossing.is_none()).enumerate(), |o, (i, w)| { let n = (w.len / 4.0).ceil().max(1.0) as usize; let _ = write!(o, "{{\"id\":{i},"); list(o, "points", 0..=n, |o, k| { let q = w.at(w.len * k as f64 / n as f64, true); nums(o, &q[..3]) }); o.push('}') });
    o.push(','); list(&mut o, "junctions", net.junctions.iter().enumerate(), |o, (i, j)| { let _ = write!(o, "{{\"id\":{i},\"phases\":{},\"offset\":{},", j.phases, j.offset); list(o, "center", [j.x, j.y], |o, v| num(o, v)); o.push_str(",\"radius\":"); num(o, j.r); o.push(','); list(o, "lanes", &j.ways, |o, w| id(o, *w)); o.push('}') });
    let base = scene.objects + (sim.slots() - sim.posts()) as u32; o.push(','); list(&mut o, "lights", net.posts.iter().enumerate(), |o, (i, p)| { let _ = write!(o, "{{\"id\":{},\"arm\":{},\"junction\":{},\"phase\":{},\"yaw\":{:.4},\"point\":", base + i as u32, base + (i + net.posts.len()) as u32, p.junction, p.phase, p.yaw); nums(o, &[p.x, p.y, p.z]); o.push('}') });
    let names: HashMap<u32, &str> = signs.iter().map(|s| (s.0, s.1.as_str())).collect(); o.push(','); list(&mut o, "signs", scene.instances.iter().filter(|i| names.contains_key(&i.mesh)), |o, i| { let _ = write!(o, "{{\"id\":{},\"type\":\"{}\",\"yaw\":{:.4},\"point\":", i.object_id, names[&i.mesh], (i.rows[1][0] as f64).atan2(i.rows[0][0] as f64)); nums(o, &[(i.tile & 0xffff) as f64 * TILE + i.rows[0][3] as f64, (i.tile >> 16) as f64 * TILE + i.rows[1][3] as f64, i.rows[2][3] as f64]); o.push('}') });
    o.push('}'); o
}
/// The road signs of a pack: mesh and what is on them.
pub fn signs(p: &Pack) -> Vec<(u32, String)> { let mats = p.materials(); p.meshes.iter().enumerate().filter(|(i, m)| m.name.starts_with(b"ts_") || mats[p.material(*i as u32) as usize].class == 8).map(|(i, m)| { let n = String::from_utf8_lossy(&m.name); let n = n.trim_end_matches('\0'); (i as u32, n.strip_prefix("ts_").unwrap_or(n).chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect()) }).collect() }
