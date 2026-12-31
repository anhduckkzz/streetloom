//! Reads ASAM OpenDRIVE maps: the course of each road, its lanes, height, banking, markings, signals, objects and junctions.
//! What is not understood is listed in `Map::warnings` instead of being dropped in silence.
use crate::gpu::R;
use std::collections::{BTreeMap, HashMap};

// ---- XML, as far as OpenDRIVE needs it
#[derive(Default, Debug)] pub struct Node { pub name: String, attrs: Vec<(String, String)>, pub kids: Vec<Node> }
impl Node {
    pub fn attr(&self, k: &str) -> Option<&str> { self.attrs.iter().find(|a| a.0 == k).map(|a| a.1.as_str()) }
    pub fn all<'a>(&'a self, k: &'a str) -> impl Iterator<Item = &'a Node> { self.kids.iter().filter(move |n| n.name == k) }
    pub fn kid(&self, k: &str) -> Option<&Node> { self.kids.iter().find(|n| n.name == k) }
    fn text(&self, k: &str) -> String { self.attr(k).unwrap_or("").trim().to_string() }
    /// A number, or `or` where it is missing.
    fn num(&self, k: &str, or: f64) -> R<f64> { match self.attr(k) { None => Ok(or), Some(v) if v.trim().is_empty() => Ok(or), Some(v) => v.trim().parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("<{}> has {k}=\"{v}\", which is not a number", self.name).into()) } }
    fn need(&self, k: &str) -> R<f64> { if self.attr(k).is_none() { return Err(format!("<{}> lacks {k}", self.name).into()) } self.num(k, 0.0) }
}
fn unescape(s: &str) -> String { if !s.contains('&') { return s.into() } let mut o = String::new(); let mut r = s; while let Some(i) = r.find('&') { o.push_str(&r[..i]); r = &r[i..]; let Some(e) = r.find(';') else { break }; let c = &r[1..e];
    let code = c.strip_prefix("#x").map(|h| u32::from_str_radix(h, 16).ok()).or_else(|| c.strip_prefix('#').map(|d| d.parse().ok())).flatten().and_then(char::from_u32); match (c, code) { ("lt", _) => o.push('<'), ("gt", _) => o.push('>'), ("amp", _) => o.push('&'), ("quot", _) => o.push('"'), ("apos", _) => o.push('\''), (_, Some(x)) => o.push(x), _ => o.push_str(&r[..=e]) } r = &r[e + 1..] } o.push_str(r); o }
pub fn xml(s: &str) -> R<Node> {
    let bad = |at: usize, what: &str| -> Box<dyn std::error::Error> { format!("line {}: {what}", s[..at.min(s.len())].matches('\n').count() + 1).into() };
    let mut open = vec![Node::default()]; let mut at = 0;
    while let Some(i) = s[at..].find('<') { let i = at + i; let r = &s[i..]; let skip = |end: &str| r.find(end).map(|e| i + e + end.len()).ok_or_else(|| bad(i, "the file ends in the middle of a tag"));
        if r.starts_with("<!--") { at = skip("-->")?; continue } if r.starts_with("<![CDATA[") { at = skip("]]>")?; continue } if r.starts_with("<?") { at = skip("?>")?; continue } if r.starts_with("<!") { at = skip(">")?; continue }
        if let Some(n) = r.strip_prefix("</") { let e = n.find('>').ok_or_else(|| bad(i, "the file ends in the middle of a tag"))?; let n = n[..e].trim(); let k = open.pop().unwrap(); if open.is_empty() || k.name != n { return Err(bad(i, &format!("</{n}> does not match <{}>", k.name))) } open.last_mut().unwrap().kids.push(k); at = i + 3 + e; continue }
        let b = s.as_bytes(); let mut p = i + 1; let word = |mut p: usize| { while p < b.len() && !b" \t\r\n=/>".contains(&b[p]) { p += 1 } p }; let gap = |mut p: usize| { while p < b.len() && b[p].is_ascii_whitespace() { p += 1 } p };
        let e = word(p); if e == p { return Err(bad(i, "a tag without a name")) } let mut n = Node { name: s[p..e].rsplit(':').next().unwrap().into(), ..Default::default() }; p = gap(e);
        let single = loop { match b.get(p) { None => return Err(bad(i, "the file ends in the middle of a tag")), Some(b'>') => { p += 1; break false } Some(b'/') => { if b.get(p + 1) != Some(&b'>') { return Err(bad(p, "stray /")) } p += 2; break true } _ => {} }
            let e = word(p); let k = s[p..e].to_string(); p = gap(e); if e == p && k.is_empty() || b.get(p) != Some(&b'=') { return Err(bad(p, &format!("attribute {k} without a value"))) } p = gap(p + 1); let q = *b.get(p).unwrap_or(&0); if q != b'"' && q != b'\'' { return Err(bad(p, &format!("the value of {k} is not in quotes"))) }
            let e = s[p + 1..].find(q as char).ok_or_else(|| bad(p, "a quote is not closed"))? + p + 1; n.attrs.push((k, unescape(&s[p + 1..e]))); p = gap(e + 1) };
        if single { open.last_mut().unwrap().kids.push(n) } else { if open.len() > 64 { return Err(bad(i, "nested too deeply")) } open.push(n) } at = p }
    if open.len() != 1 { return Err(format!("the file ends inside <{}>", open.last().unwrap().name).into()) }
    let mut top = open.pop().unwrap().kids; if top.len() != 1 { return Err("not an XML file with one root element".into()) } Ok(top.pop().unwrap())
}

// ---- geometry
/// a + b d + c d² + d d³, where d counts from `s`.
#[derive(Clone, Copy, Debug, Default)] pub struct Cubic { pub s: f64, pub k: [f64; 4] }
/// Value and slope at `s` of the record that holds there.
pub fn eval(v: &[Cubic], s: f64) -> (f64, f64) { let i = v.partition_point(|c| c.s <= s + 1e-9); if i == 0 { return (0.0, 0.0) } let (c, d) = (&v[i - 1], s - v[i - 1].s); (c.k[0] + d * (c.k[1] + d * (c.k[2] + d * c.k[3])), c.k[1] + d * (2.0 * c.k[2] + d * 3.0 * c.k[3])) }
#[derive(Clone, Debug)] enum Shape { Line, Arc(f64), /** Start and change of curvature, and positions every `step` metres. */ Spiral { k0: f64, dk: f64, step: f64, at: Vec<[f64; 2]> }, /** Coefficients of u and v, largest parameter, and for poly3 arc lengths at even steps of it. */ Poly { u: [f64; 4], v: [f64; 4], end: f64, arc: Vec<f64> } }
#[derive(Clone, Debug)] struct Geom { s: f64, x: f64, y: f64, h: f64, len: f64, shape: Shape }
fn cube(c: &[f64; 4], p: f64) -> f64 { c[0] + p * (c[1] + p * (c[2] + p * c[3])) }
fn slope(c: &[f64; 4], p: f64) -> f64 { c[1] + p * (2.0 * c[2] + p * 3.0 * c[3]) }
/// Gauss-Legendre integral over [a, b], five points.
fn gauss<const N: usize>(a: f64, b: f64, f: impl Fn(f64) -> [f64; N]) -> [f64; N] { let (m, h) = ((a + b) * 0.5, (b - a) * 0.5); let mut o = [0.0; N]; for (x, w) in [(0.0, 0.5688888888888889), (0.5384693101056831, 0.47862867049936647), (-0.5384693101056831, 0.47862867049936647), (0.9061798459386640, 0.23692688505618908), (-0.9061798459386640, 0.23692688505618908)] { let v = f(m + h * x); for k in 0..N { o[k] += v[k] * w * h } } o }
impl Geom {
    fn local(&self, d: f64) -> (f64, f64, f64) { match &self.shape {
        Shape::Line => (d, 0.0, 0.0),
        Shape::Arc(k) => { let a = k * d; if a.abs() < 1e-6 { (d, 0.5 * a * d, a) } else { (a.sin() / k, (1.0 - a.cos()) / k, a) } }
        Shape::Spiral { k0, dk, step, at } => { let th = |s: f64| s * (k0 + 0.5 * dk * s); let i = ((d / step) as usize).min(at.len() - 1); let e = gauss(i as f64 * step, d, |s| [th(s).cos(), th(s).sin()]); (at[i][0] + e[0], at[i][1] + e[1], th(d)) }
        Shape::Poly { u, v, end, arc } => { let p = if arc.is_empty() { d / self.len * end } else { let i = arc.partition_point(|a| *a <= d).clamp(1, arc.len() - 1); (i as f64 - 1.0 + (d - arc[i - 1]) / (arc[i] - arc[i - 1]).max(1e-12)) * end / (arc.len() - 1) as f64 }; (cube(u, p), cube(v, p), slope(v, p).atan2(slope(u, p))) } } }
    fn at(&self, d: f64) -> [f64; 3] { let (u, v, a) = self.local(d); let (s, c) = self.h.sin_cos(); [self.x + c * u - s * v, self.y + s * u + c * v, self.h + a] }
}

// ---- roads
#[derive(Clone, Debug, Default)] pub struct Mark { pub s: f64, pub kind: String, pub color: String, pub width: f64, /** From <type>: dash, gap (0: solid), offset from the border to the left, width. */ pub lines: Vec<[f64; 4]> }
#[derive(Clone, Debug, Default)] pub struct Lane { pub id: i32, pub kind: String, width: Vec<Cubic>, border: bool, pub marks: Vec<Mark>, /** (offset, inner, outer) above the road. */ heights: Vec<[f64; 3]>, pub speed: Vec<(f64, f64)>, pub pred: Option<i32>, pub succ: Option<i32>, /** Without asphalt. */ pub dirt: bool }
#[derive(Clone, Debug, Default)] pub struct Section { pub s: f64, pub end: f64, /** Lanes from the centre outwards; [0] left, [1] right. */ pub sides: [Vec<Lane>; 2], pub centre: Vec<Mark> }
#[derive(Clone, Debug)] pub struct Link { pub junction: bool, pub id: String, pub at_end: bool }
#[derive(Clone, Debug, Default)] pub struct Signal { pub id: String, pub s: f64, pub t: f64, pub z: f64, pub turn: f64, pub dynamic: bool, pub kind: String, pub value: f64, /** 1: for traffic that runs along s, -1: against it, 0: both. */ pub facing: i32, pub lanes: Vec<[i32; 2]>, /** A <signalReference>: the light stands elsewhere. */ pub reference: bool }
#[derive(Clone, Debug, Default)] pub struct Object { pub kind: String, pub name: String, pub s: f64, pub t: f64, pub z: f64, pub hdg: f64, pub size: [f64; 3], /** Outline in (s, t). */ pub outline: Vec<[f64; 2]> }
#[derive(Clone, Debug, Default)] pub struct Road { pub id: String, pub name: String, pub len: f64, pub junction: Option<String>, pub left_hand: bool, geoms: Vec<Geom>, elevation: Vec<Cubic>, bank: Vec<Cubic>, offset: Vec<Cubic>, pub sections: Vec<Section>, pub pred: Option<Link>, pub succ: Option<Link>, pub signals: Vec<Signal>, pub objects: Vec<Object>, /** (s, metres per second), 0 for no limit. */ pub speed: Vec<(f64, f64)>, pub motorway: bool, /** Stretches that do not lie on the ground. */ pub works: Vec<Work> }
/// On piers, in a tunnel, or in an open cut between walls.
#[derive(Clone, Copy, Debug, PartialEq)] pub enum Build { Bridge, Tunnel, Cut }
#[derive(Clone, Copy, Debug)] pub struct Work { pub kind: Build, pub a: f64, pub b: f64 }
#[derive(Clone, Debug, Default)] pub struct Connection { pub from: String, pub road: String, pub at_end: bool, pub lanes: Vec<(i32, i32)> }
#[derive(Clone, Debug, Default)] pub struct Junction { pub id: String, pub connections: Vec<Connection>, pub controllers: Vec<String>, pub priority: Vec<(String, String)> }
#[derive(Default, Debug)] pub struct Map { /** Towers of cable-stayed bridges: height, foot, and where the farthest cables end before and behind it. */ pub pylons: Vec<(f64, Vec<[f64; 2]>)>, /** Height and outline of buildings. */ pub buildings: Vec<(f64, Vec<[f64; 2]>)>, pub roads: Vec<Road>, pub index: HashMap<String, usize>, pub junctions: Vec<Junction>, pub controllers: Vec<(String, Vec<String>)>, /** What the land is used for, and the rings round it. */ pub areas: Vec<(String, Vec<Vec<[f64; 2]>>)>, pub ferries: Vec<Vec<[f64; 2]>>, pub warnings: Vec<String> }

impl Section {
    pub fn lane(&self, id: i32) -> Option<&Lane> { self.sides[(id < 0) as usize].get(id.unsigned_abs() as usize - 1) }
    /// Marks at the outer border of lane `id`, 0 for the centre line.
    pub fn marks(&self, id: i32) -> &[Mark] { if id == 0 { &self.centre } else { self.lane(id).map_or(&[], |l| &l.marks) } }
}
impl Lane { pub fn drivable(&self) -> bool { matches!(self.kind.as_str(), "driving" | "entry" | "exit" | "onRamp" | "offRamp" | "connectingRamp" | "bidirectional" | "slipLane" | "shared") } pub fn walkable(&self) -> bool { matches!(self.kind.as_str(), "sidewalk" | "walking") } }
impl Road {
    /// Reference line: x, y, heading.
    pub fn line(&self, s: f64) -> [f64; 3] { let i = self.geoms.partition_point(|g| g.s <= s + 1e-9).max(1) - 1; let g = &self.geoms[i]; g.at((s - g.s).clamp(0.0, g.len)) }
    /// Height and slope along the road, banking angle.
    pub fn height(&self, s: f64) -> (f64, f64, f64) { let (z, dz) = eval(&self.elevation, s); (z, dz, eval(&self.bank, s).0) }
    /// A point `t` metres to the left of the reference line and `up` above the surface.
    pub fn point(&self, s: f64, t: f64, up: f64) -> [f64; 3] { let l = self.line(s); let (z, _, r) = self.height(s); let (sr, cr) = r.sin_cos(); let (sn, c) = l[2].sin_cos(); let q = t * cr - up * sr; [l[0] - sn * q, l[1] + c * q, z + t * sr + up * cr] }
    pub fn work(&self, s: f64) -> Option<Build> { self.works.iter().find(|w| w.a <= s && s <= w.b).map(|w| w.kind) }
    pub fn section(&self, s: f64) -> usize { self.sections.partition_point(|q| q.s <= s + 1e-9).max(1) - 1 }
    /// t of the outer border of lane `id` in section `k`; 0 gives the inner border of the first lanes.
    pub fn border(&self, k: usize, id: i32, s: f64) -> f64 { let q = &self.sections[k]; let side = (id < 0) as usize; let base = eval(&self.offset, s).0; let sg = if id < 0 { -1.0 } else { 1.0 }; let d = s - q.s; let mut t = 0.0;
        for l in q.sides[side].iter().take(id.unsigned_abs() as usize) { if l.border { t = eval(&l.width, d).0 * sg } else { t += eval(&l.width, d).0.max(0.0) } } base + sg * t }
    pub fn lift(&self, k: usize, id: i32, s: f64) -> [f64; 2] { let q = &self.sections[k]; let Some(l) = q.lane(id) else { return [0.0; 2] }; let i = l.heights.partition_point(|h| h[0] <= s - q.s + 1e-9); if i == 0 { [0.0; 2] } else { [l.heights[i - 1][1], l.heights[i - 1][2]] } }
    /// Where the pieces of geometry, height, width and so on begin: a mesh needs a cross-section there.
    pub fn breaks(&self) -> Vec<f64> { let mut v = vec![0.0, self.len]; v.extend(self.geoms.iter().map(|g| g.s)); v.extend(self.works.iter().flat_map(|w| [w.a, w.b])); for c in [&self.elevation, &self.bank, &self.offset] { v.extend(c.iter().map(|c| c.s)) } for q in &self.sections { v.push(q.s); for l in q.sides.iter().flatten() { v.extend(l.width.iter().map(|c| q.s + c.s)); v.extend(l.heights.iter().map(|h| q.s + h[0])); v.extend(l.marks.iter().map(|m| q.s + m.s)) } } v.retain(|s| (0.0..=self.len).contains(s)); v.sort_by(f64::total_cmp); v.dedup_by(|a, b| (*a - *b).abs() < 1e-3); v }
    /// How fast the course bends at `s`: change of heading per metre.
    pub fn curvature(&self, s: f64) -> f64 { let (a, b) = ((s - 0.25).max(0.0), (s + 0.25).min(self.len)); let d = self.line(b)[2] - self.line(a)[2]; (d - (d / std::f64::consts::TAU).round() * std::f64::consts::TAU) / (b - a).max(1e-6) }
}

fn cubics(n: Option<&Node>, tag: &str, key: &str) -> R<Vec<Cubic>> { let mut v = vec![]; for e in n.iter().flat_map(|n| n.all(tag)) { v.push(Cubic { s: e.num(key, 0.0)?, k: [e.num("a", 0.0)?, e.num("b", 0.0)?, e.num("c", 0.0)?, e.num("d", 0.0)?] }) } v.sort_by(|a, b| a.s.total_cmp(&b.s)); Ok(v) }
fn unit(n: &Node, v: f64) -> f64 { match n.attr("unit") { Some("km/h") => v / 3.6, Some("mph") => v * 0.44704, _ => v } }
fn speed(n: &Node) -> R<f64> { match n.attr("max") { None | Some("no limit") | Some("undefined") => Ok(0.0), _ => Ok(unit(n, n.num("max", 0.0)?)) } }
fn marks(n: &Node) -> R<Vec<Mark>> { let mut v = vec![]; for m in n.all("roadMark") { let bold = m.attr("weight") == Some("bold"); let mut k = Mark { s: m.num("sOffset", 0.0)?, kind: m.text("type"), color: m.text("color"), width: m.num("width", if bold { 0.25 } else { 0.12 })?, lines: vec![] }; if k.width <= 0.0 { k.width = 0.12 }
    for t in m.all("type") { for l in t.all("line") { k.lines.push([l.num("length", 0.0)?, l.num("space", 0.0)?, l.num("tOffset", 0.0)?, l.num("width", t.num("width", k.width)?)?]) } } v.push(k) } v.sort_by(|a, b| a.s.total_cmp(&b.s)); Ok(v) }

pub fn read(text: &str) -> R<Map> {
    let root = xml(text)?; if root.name != "OpenDRIVE" { return Err(format!("the root element is <{}>, not <OpenDRIVE>", root.name).into()) }
    let mut skipped: BTreeMap<String, usize> = BTreeMap::new(); let mut m = Map::default();
    for r in root.all("road") { let id = r.text("id"); let road = road(r, &mut skipped).map_err(|e| format!("road {id}: {e}"))?; if m.index.insert(id.clone(), m.roads.len()).is_some() { return Err(format!("two roads have the id {id}").into()) } m.roads.push(road) }
    if m.roads.is_empty() { return Err("the map has no roads".into()) }
    for u in root.kid("header").iter().flat_map(|h| h.all("userData")) { let points = |r: &str| -> Option<Vec<[f64; 2]>> { r.split_whitespace().map(|p| { let (x, y) = p.split_once(',')?; Some([x.parse().ok().filter(|v: &f64| v.is_finite())?, y.parse().ok().filter(|v: &f64| v.is_finite())?]) }).collect() };
        let kind = u.text("code"); if kind == "building" || kind == "pylon" { let v = u.text("value"); match v.split_once(';').and_then(|(h, r)| Some((h.trim().parse().ok().filter(|h: &f64| *h > 0.0 && *h < 1000.0)?, points(r)?))) { Some(b) if kind == "pylon" && b.1.len() == 3 => m.pylons.push(b), Some(b) if kind == "building" && b.1.len() > 2 => m.buildings.push(b), _ => *skipped.entry(format!("{kind} with damaged points")).or_default() += 1 } continue }
        if !matches!(kind.as_str(), "water" | "field" | "wood" | "park" | "houses" | "ferry") { continue } let rings: Option<Vec<_>> = u.text("value").split(';').map(points).collect(); let Some(rings) = rings else { *skipped.entry(format!("area ({kind}) with damaged points")).or_default() += 1; continue };
        if kind == "ferry" { m.ferries.extend(rings.into_iter().filter(|r| r.len() > 1)) } else { m.areas.push((kind, rings.into_iter().filter(|r| r.len() > 2).collect())) } }
    for j in root.all("junction") { let kind = j.text("type"); if !matches!(kind.as_str(), "" | "default" | "common") { *skipped.entry(format!("junction of type {kind}")).or_default() += 1; continue } let mut q = Junction { id: j.text("id"), ..Default::default() };
        for c in j.all("connection") { let mut k = Connection { from: c.text("incomingRoad"), road: c.text("connectingRoad"), at_end: c.attr("contactPoint") == Some("end"), lanes: vec![] }; for l in c.all("laneLink") { k.lanes.push((l.need("from")? as i32, l.need("to")? as i32)) } if !m.index.contains_key(&k.road) { return Err(format!("junction {}: connecting road {} does not exist", q.id, k.road).into()) } q.connections.push(k) }
        let mut c: Vec<(f64, String)> = vec![]; for k in j.all("controller") { c.push((k.num("sequence", 0.0)?, k.text("id"))) } c.sort_by(|a, b| a.0.total_cmp(&b.0)); q.controllers = c.into_iter().map(|c| c.1).collect(); q.priority = j.all("priority").map(|p| (p.text("high"), p.text("low"))).collect(); m.junctions.push(q) }
    for c in root.all("controller") { m.controllers.push((c.text("id"), c.all("control").map(|k| k.text("signalId")).collect())) }
    m.warnings = skipped.into_iter().map(|(k, n)| format!("{n} x {k}")).collect(); Ok(m)
}
fn road(r: &Node, skipped: &mut BTreeMap<String, usize>) -> R<Road> {
    let mut skip = |w: String| *skipped.entry(w).or_default() += 1; let mut o = Road { id: r.text("id"), name: r.text("name"), len: r.need("length")?, left_hand: r.attr("rule") == Some("LHT"), junction: Some(r.text("junction")).filter(|j| !j.is_empty() && j != "-1"), ..Default::default() };
    if o.len <= 0.0 { return Err("its length is not positive".into()) }
    if let Some(l) = r.kid("link") { let f = |k: &str| l.kid(k).filter(|e| !e.text("elementId").is_empty()).map(|e| Link { junction: e.attr("elementType") == Some("junction"), id: e.text("elementId"), at_end: e.attr("contactPoint") == Some("end") }); (o.pred, o.succ) = (f("predecessor"), f("successor")) }
    o.motorway = r.all("type").any(|t| t.attr("type") == Some("motorway"));
    for t in r.all("type") { o.speed.push((t.num("s", 0.0)?, match t.kid("speed") { Some(v) => speed(v)?, None => 0.0 })) }
    for g in r.kid("planView").iter().flat_map(|p| p.all("geometry")) {
        let len = g.need("length")?; if len <= 1e-9 { continue } let k = g.kids.first().ok_or("a <geometry> without a shape")?; let c = |p: &str| -> R<[f64; 4]> { let q = |a: &str| k.num(&format!("{a}{p}"), 0.0); Ok([q("a")?, q("b")?, q("c")?, q("d")?]) };
        let shape = match k.name.as_str() { "line" => Shape::Line, "arc" => Shape::Arc(k.need("curvature")?),
            "spiral" => { let (k0, k1) = (k.need("curvStart")?, k.need("curvEnd")?); let dk = (k1 - k0) / len; let n = len.max(1.0).min(1e5) as usize; let step = len / n as f64; let th = |s: f64| s * (k0 + 0.5 * dk * s); let mut at = vec![[0.0; 2]]; for i in 0..n { let e = gauss(i as f64 * step, (i + 1) as f64 * step, |s| [th(s).cos(), th(s).sin()]); let l = at[i]; at.push([l[0] + e[0], l[1] + e[1]]) } Shape::Spiral { k0, dk, step, at } }
            "poly3" => { let v = c("")?; let f = |p: f64| [slope(&v, p).hypot(1.0)]; let mut end = len; for _ in 0..50 { let mut l = 0.0; for i in 0..64 { l += gauss(end * i as f64 / 64.0, end * (i + 1) as f64 / 64.0, f)[0] } let d = (len - l) / f(end)[0]; end += d; if d.abs() < 1e-10 { break } } // the largest u: where the curve is `len` long
                let n = (len * 4.0).clamp(16.0, 1e5) as usize; let mut arc = vec![0.0]; for i in 0..n { arc.push(arc[i] + gauss(end * i as f64 / n as f64, end * (i + 1) as f64 / n as f64, f)[0]) } Shape::Poly { u: [0.0, 1.0, 0.0, 0.0], v, end, arc } }
            "paramPoly3" => Shape::Poly { u: c("U")?, v: c("V")?, end: if k.attr("pRange") == Some("arcLength") { len } else { 1.0 }, arc: vec![] }, n => return Err(format!("unknown geometry <{n}>").into()) };
        o.geoms.push(Geom { s: g.num("s", 0.0)?, x: g.need("x")?, y: g.need("y")?, h: g.need("hdg")?, len, shape }) }
    if o.geoms.is_empty() { return Err("it has no <planView>".into()) } o.geoms.sort_by(|a, b| a.s.total_cmp(&b.s));
    o.elevation = cubics(r.kid("elevationProfile"), "elevation", "s")?; let lat = r.kid("lateralProfile"); o.bank = cubics(lat, "superelevation", "s")?; if lat.is_some_and(|l| l.kid("shape").is_some() || l.kid("crossSectionSurface").is_some()) { skip("road with a curved cross-section, taken as flat".into()) }
    let lanes = r.kid("lanes").ok_or("it has no <lanes>")?; o.offset = cubics(Some(lanes), "laneOffset", "s")?;
    for q in lanes.all("laneSection") { let mut k = Section { s: q.num("s", 0.0)?, ..Default::default() };
        for side in &q.kids { for l in side.all("lane") { let id = l.need("id")? as i32; if id == 0 { k.centre = marks(l)?; continue }
            let mut n = Lane { id, kind: l.text("type"), marks: marks(l)?, width: cubics(Some(l), "width", "sOffset")?, ..Default::default() }; if n.width.is_empty() { n.width = cubics(Some(l), "border", "sOffset")?; n.border = !n.width.is_empty() }
            n.dirt = l.all("material").any(|m| matches!(m.attr("surface"), Some("dirt" | "gravel" | "ground" | "sand" | "grass" | "unpaved")));
            for h in l.all("height") { n.heights.push([h.num("sOffset", 0.0)?, h.num("inner", 0.0)?, h.num("outer", 0.0)?]) } n.heights.sort_by(|a, b| a[0].total_cmp(&b[0])); for v in l.all("speed") { n.speed.push((v.num("sOffset", 0.0)?, speed(v)?)) }
            if let Some(e) = l.kid("link") { let f = |k: &str| e.kid(k).and_then(|e| e.attr("id")).and_then(|v| v.trim().parse().ok()); (n.pred, n.succ) = (f("predecessor"), f("successor")) } k.sides[(id < 0) as usize].push(n) } }
        for v in &mut k.sides { v.sort_by_key(|l| l.id.abs()); if v.iter().enumerate().any(|(i, l)| l.id.unsigned_abs() as usize != i + 1) { return Err(format!("the lane numbers in the section at s = {} have gaps", k.s).into()) } } o.sections.push(k) }
    if o.sections.is_empty() { return Err("it has no <laneSection>".into()) } o.sections.sort_by(|a, b| a.s.total_cmp(&b.s)); for i in 0..o.sections.len() { o.sections[i].end = o.sections.get(i + 1).map_or(o.len, |n| n.s) }
    if let Some(v) = r.kid("signals") { for q in &v.kids { let reference = q.name == "signalReference"; if !reference && q.name != "signal" { continue }
        let mut lanes = vec![]; for v in q.all("validity") { let (a, b) = (v.need("fromLane")? as i32, v.need("toLane")? as i32); lanes.push([a.min(b), a.max(b)]) }
        o.signals.push(Signal { id: q.text("id"), s: q.num("s", 0.0)?, t: q.num("t", 0.0)?, z: q.num("zOffset", 0.0)?, turn: q.num("hOffset", 0.0)?, dynamic: q.attr("dynamic") == Some("yes"), kind: q.text("type"), value: { let v = q.num("value", 0.0).unwrap_or(0.0); if q.attr("unit") == Some("mph") { v * 1.609344 } else { v } }, facing: match q.attr("orientation") { Some("+") => 1, Some("-") => -1, _ => 0 }, lanes, reference }) } }
    if let Some(v) = r.kid("objects") { for q in &v.kids { if let Some(kind) = match q.name.as_str() { "bridge" => Some(Build::Bridge), "tunnel" => Some(Build::Tunnel), _ => None } { let a = q.num("s", 0.0)?.clamp(0.0, o.len); o.works.push(Work { kind, a, b: (a + q.num("length", 0.0)?).min(o.len) }); continue }
        if q.name != "object" { skip(format!("<{}>", q.name)); continue } if q.kid("repeat").is_some() { skip("<repeat> of an object, drawn once".into()) }
        let mut b = Object { kind: q.text("type"), name: q.text("name"), s: q.num("s", 0.0)?, t: q.num("t", 0.0)?, z: q.num("zOffset", 0.0)?, hdg: q.num("hdg", 0.0)?, size: [q.num("length", 0.0)?, q.num("width", 0.0)?, q.num("height", 0.0)?], outline: vec![] }; let (sn, c) = b.hdg.sin_cos();
        let out = q.kid("outline").or_else(|| q.kid("outlines").and_then(|o| o.kid("outline"))); if let Some(l) = out { for p in &l.kids { match p.name.as_str() { "cornerRoad" => b.outline.push([p.need("s")?, p.need("t")?]), "cornerLocal" => { let (u, v) = (p.need("u")?, p.need("v")?); b.outline.push([b.s + c * u - sn * v, b.t + sn * u + c * v]) } _ => {} } } }
        if b.outline.is_empty() && b.size[0] > 0.0 && b.size[1] > 0.0 { let (l, w) = (b.size[0] * 0.5, b.size[1] * 0.5); b.outline = [(l, w), (-l, w), (-l, -w), (l, -w)].iter().map(|(u, v)| [b.s + c * u - sn * v, b.t + sn * u + c * v]).collect() } o.objects.push(b) } }
    for u in r.all("userData").filter(|u| u.attr("code") == Some("cut")) { let v = u.text("value"); if let Some((Ok(a), Ok(b))) = v.split_once(' ').map(|(a, b)| (a.parse::<f64>(), b.parse::<f64>())) { o.works.push(Work { kind: Build::Cut, a: a.clamp(0.0, o.len), b: b.clamp(0.0, o.len) }) } }
    o.works.retain(|w| w.b - w.a > 0.5); o.works.sort_by(|a, b| a.a.total_cmp(&b.a));
    if r.kid("railroad").is_some_and(|k| !k.kids.is_empty()) { skip("<railroad>".into()) } Ok(o)
}

#[cfg(test)] mod tests {
    use super::*;
    fn hills() -> Map { read(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/hills.xodr")).unwrap()).unwrap() }
    /// tools/make_map.py integrates every road numerically, with none of the formulas used here.
    #[test] fn borders_are_where_the_generator_put_them() { let m = hills(); let (mut n, mut far, mut turn) = (0, 0f64, 0f64);
        for l in std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/hills.truth.txt")).unwrap().lines() { let v: Vec<f64> = l.split(' ').map(|x| x.parse().unwrap()).collect(); let r = &m.roads[m.index[&(v[0] as i64).to_string()]]; let (s, id) = (v[1].min(r.len), v[2] as i32);
            let p = r.point(s, r.border(r.section(s), id, s), 0.0); far = far.max((0..3).map(|k| (p[k] - v[3 + k]).powi(2)).sum::<f64>().sqrt()); let d = r.line(s)[2] - v[6]; turn = turn.max((d.sin()).abs()); n += 1 }
        println!("{n} points, farthest {:.4} mm, heading {turn:.1e}", far * 1e3); assert!(n > 800 && far < 1e-4 && turn < 1e-4) }
    /// Every link leads to a lane that begins where this one ends.
    #[test] fn linked_roads_meet() { let m = hills(); let mut n = 0; for r in &m.roads { for (l, at) in [(&r.pred, 0.0), (&r.succ, r.len)] { let Some(l) = l.as_ref().filter(|l| !l.junction) else { continue }; let o = &m.roads[m.index[&l.id]]; let s = if l.at_end { o.len } else { 0.0 };
            for q in r.sections[r.section(at)].sides.iter().flatten().filter(|q| q.drivable()) { let Some(to) = (if at == 0.0 { q.pred } else { q.succ }) else { continue }; let mid = |r: &Road, id: i32, s: f64| { let k = r.section(s); r.point(s, 0.5 * (r.border(k, id, s) + r.border(k, id - id.signum(), s)), 0.0) }; let (a, b) = (mid(r, q.id, at), mid(o, to, s)); let d = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt(); assert!(d < 2e-3, "road {} lane {} and road {} lane {to} are {d:.3} m apart", r.id, q.id, o.id); n += 1 } } } assert!(n > 60) }
    #[test] fn damaged_files_are_refused_with_a_reason() { for (t, w) in [("", "one root"), ("<a><b></a>", "does not match"), ("<OpenDRIVE", "middle of a tag"), ("<OpenDRIVE/>", "no roads"), ("<x/>", "not <OpenDRIVE>"), ("<OpenDRIVE><road id='1' length='x'/></OpenDRIVE>", "not a number"), ("<OpenDRIVE><road id='1' length='5'/></OpenDRIVE>", "planView")] { let e = read(t).unwrap_err().to_string(); assert!(e.contains(w), "{t}: {e}") } }
    #[test] fn xml_details() { let n = xml("<?xml version='1.0'?><!-- <no> --><a k = \"1 &lt; 2 &#65;\" j='\"'><ns:b/><![CDATA[<c>]]>text</a>").unwrap(); assert_eq!((n.attr("k"), n.attr("j"), n.kids.len(), n.kids[0].name.as_str()), (Some("1 < 2 A"), Some("\""), 1, "b")) }
}
