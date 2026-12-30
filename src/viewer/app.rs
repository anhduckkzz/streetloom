//! Views, driving and what is written on the picture.
use crate::{cloud::{self, Cloud, Eye, Over}, menu::{self, Act, Menu, Now}, rigs::{self, Tile}, voxels, window::{Input, Window}};
use streetloom::{eyes::Film, engine::{surround, Camera, Config, Engine}, gpu::R, sim, street::Weather};
use std::{path::{Path, PathBuf}, time::{Duration, Instant}};

const DT: f64 = 1.0 / 60.0;
/// In `App::shown`: no pictures but voxels.
const VOXELS: usize = 99;
/// The same: no pictures but the points of a LiDAR.
const POINTS: usize = 98; const MAP: usize = 97;
/// What the pictures are made of: colour, depth, classes, objects and boxes; and with motion or surfaces.
fn outputs(image: usize) -> u32 { 143 | match image { 5 => 32, 6 => 16, _ => 0 } }
/// Colours of the classes in the semantic image.
fn colour(class: u8) -> u32 { match class { 0 | 11 => 0x4682b4, 1 => 0x804080, 2 => 0xf423e8, 3 => 0x464646, 4 => 0x66669c, 5 => 0xbe9999, 6 => 0x999999, 7 => 0xfaaa1e, 8 => 0xdcdc00, 9 => 0x6b8e23, 10 => 0x98fb98, 12 => 0xdc143c, 14 => 0x00008e, 15 => 0x000046, 16 => 0x003c64, 20 => 0x6ebea0, 21 => 0xaaaa32, 24 => 0x9dea32, 13 => 0xff0000, 19 => 0x770b20, 23 => 0x2d3c96, 26 => 0x966464, 28 => 0xb4a5b4, _ => 0x373c50 } }

/// Shade of a distance in the depth image.
fn grey(d: f32) -> u32 { if d == 0.0 { 0 } else { (255.0 * (1.0 - (d.max(1.0).ln() / 6.0).min(0.97))) as u32 * 0x010101 } }

/// One row or more of a picture, from pixel `i` on.
fn show(r: &streetloom::street::Renderer, image: usize, i: usize, o: &mut [u32]) {
    match image {
        0 => for (o, c) in o.iter_mut().zip(r.rgb()[i * 3..].chunks_exact(3)) { *o = (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32 }, 1 => for (o, d) in o.iter_mut().zip(&r.depth()[i..]) { *o = grey(*d) },
        3 => for (o, n) in o.iter_mut().zip(&r.instance()[i..]) { *o = if *n == 0 { 0x101418 } else { cloud::own(*n) } }, 4 => for ((o, c), n) in o.iter_mut().zip(&r.semantic()[i..]).zip(&r.instance()[i..]) { *o = cloud::panoptic(*c, *n, colour) },
        5 if r.cfg.outputs & 32 != 0 => for (o, v) in o.iter_mut().zip(r.flow()[2 * i..].chunks_exact(2)) { *o = wheel(v[0], v[1]) }, 6 if r.cfg.outputs & 16 != 0 => for (o, n) in o.iter_mut().zip(r.normal()[3 * i..].chunks_exact(3)) { *o = [n[0], -(n[1].max(-127)), -(n[2].max(-127))].iter().fold(0, |c, v| c << 8 | (*v as i32 + 128) as u32) },
        _ => for (o, c) in o.iter_mut().zip(&r.semantic()[i..]) { *o = colour(*c) } }
}
/// The direction of a motion as a hue, its length as strength.
fn wheel(x: f32, y: f32) -> u32 { let s = (x.hypot(y) / 14.0).sqrt().min(1.0); let h = (y.atan2(x) / std::f32::consts::TAU).rem_euclid(1.0) * 6.0; [5.0, 3.0, 1.0].iter().fold(0, |c, n| { let k = (n + h) % 6.0; c << 8 | ((1.0 - s * k.min(4.0 - k).clamp(0.0, 1.0)) * 255.0) as u32 }) }

/// The city data: beside the program, in the project around it, or where STREETLOOM_PACK says.
fn pack() -> R<PathBuf> {
    if let Some(p) = std::env::var_os("STREETLOOM_PACK") { return Ok(p.into()) }
    let exe = std::env::current_exe()?; let mut tried: Vec<PathBuf> = exe.ancestors().skip(1).take(4).map(Path::to_path_buf).collect(); tried.push(std::env::current_dir()?);
    tried.iter().flat_map(|d| [d.join("assets").join("city_hd.lsp"), d.join("assets").join("city.lsp"), d.join("city.lsp")]).find(|p| p.is_file()).ok_or_else(|| "The city data is missing. Download city.lsp, city.lsp.1, city.lsp.2, city.lsp.3 and detail.lsp from the release page and put them into a folder called \"assets\" beside this program.".into())
}
/// How far the driver looks up or down at rest, and at most down: any lower and the car, which has no inside, would show it.
const GAZE: [f64; 2] = [-0.12, -0.35];
/// The driver's eyes, just over the windscreen, so that the car is seen whole from there.
fn single() -> Camera { Camera { pos: [0.6, 0.0, 1.52], fov: 75.0, shutter: 0.005, film: Film { flare: 1.0, drops: 1.0, sharpen: 0.4, ..Default::default() }, ..Default::default() } }
/// Which camera of `surround` is where in the picture, from the top left: ahead above, behind below.
const PLACES: [(usize, &str); 6] = [(1, "front left"), (0, "front"), (2, "front right"), (4, "rear left"), (3, "rear"), (5, "rear right")];
fn open(pack: PathBuf, map: Option<PathBuf>, w: usize, h: usize) -> Result<Engine, String> {
    let cfg = Config { pack, map, cameras: vec![single()], w: w as u32, h: h as u32, outputs: outputs(0), tyres: true, dt: DT, ..Config::default() };
    std::panic::catch_unwind(|| Engine::new(cfg).map(|mut e| { e.reset(0, 1, Some(0)); e }).map_err(|e| e.to_string())).unwrap_or_else(|_| Err("internal error while opening".into()))
}
/// Opens a map beside the window, which stays alive meanwhile. None: the user closed it.
fn load(win: &mut Window, pack: &Path, map: Option<PathBuf>) -> Option<Result<Engine, String>> {
    let (p, m, w, h) = (pack.to_path_buf(), map.clone(), win.w, win.ht); let job = std::thread::spawn(move || open(p, m, w, h));
    while !job.is_finished() { if win.input(|i| i.closed || i.hit.contains(&0x1b)) { return None } win.pixels().fill(0x202428); let what = map.as_ref().and_then(|m| m.file_name()).map_or("the city".into(), |n| n.to_string_lossy().into_owned()); win.text(40, 40, &format!("Opening {what} ...")); win.show(true) }
    Some(job.join().unwrap_or_else(|_| Err("internal error while opening".into())))
}

#[derive(Clone, Copy, PartialEq)] enum View { Chase, Car, Above, Free, Round, Voxels, Points, Map }
/// In the order of `menu::VIEWS`.
const VIEWS: [View; 8] = [View::Chase, View::Car, View::Above, View::Free, View::Round, View::Voxels, View::Points, View::Map];
struct App { view: View, look: [f64; 2], away: f64, high: f64, yaw: f64, at: [f64; 3], face: [f64; 2], manual: bool, stopped: f64, pedal: f64, wheel: f64, weather: usize, image: usize, /** Boxes and the lane map over the picture. */ boxes: bool, lanes: bool, cloud: Cloud, /** Blur, flare and drops of a real lens. */ lens: bool, menu: Menu, /** Full screen on or off is wanted. */ full: bool, /** Close the program. */ quit: bool, /** Which cameras are wanted in `View::Round`: 0 six round the car, else one more than the number of a rig; and those there are now. */ rig: usize, shown: Option<usize>, tiles: Vec<Tile>, /** Pixels the cameras were made for. */ drawn: (usize, usize), /** Pixels drawn for each pixel of the screen, along one side: less than 1 where the screen is too large for the graphics card. */ part: f64, seed: u64, note: String, since: Instant, crashed: bool }
impl App {
    fn say(&mut self, s: impl Into<String>) { self.note = s.into(); self.since = Instant::now() }
    /// Somewhere else in the city, driven by the autopilot.
    fn start(&mut self, e: &mut Engine) { self.stopped = 0.; e.reset(0, self.seed, Some(self.weather)); (self.manual, self.crashed) = (false, false); (self.pedal, self.wheel, self.look) = (0.0, 0.0, [0.0; 2]); let g = &e.sim.worlds[0].ego; self.yaw = g.yaw; self.at = [g.x - 12.0 * g.yaw.cos(), g.y - 12.0 * g.yaw.sin(), g.z + 6.0]; self.face = [g.yaw, -0.25] }
    /// What a key or the menu asked for.
    fn act(&mut self, e: &mut Engine, a: Act) {
        match a {
            Act::View(n) => { if n == 3 { if let Some((p, yaw, pitch)) = e.watch { (self.at, self.face) = (p, [yaw, pitch]) } } if n == 4 { self.rig = 0 } self.view = VIEWS[n]; if self.view == View::Points && self.shown != Some(POINTS) { (self.boxes, self.lanes, self.image) = (true, false, 0) } if self.view == View::Map && self.shown != Some(MAP) { (self.boxes, self.lanes) = (true, true); if self.image == 0 { self.image = 2 } } self.say(menu::VIEWS[n].0) }
            Act::Rig(n) => { (self.view, self.rig) = (View::Round, n); self.say(format!("Cameras of {}", rigs::NAMES[n - 1].1)) }
            Act::Image(n) => { self.image = n; self.say(menu::IMAGES[n]) } Act::Weather(n) => { self.weather = n; e.weather[0] = Weather::preset(n); self.say(menu::weather(n)) }
            Act::Boxes => { self.boxes = !self.boxes; self.say(if self.boxes { "3D boxes on" } else { "3D boxes off" }) } Act::Lanes => { self.lanes = !self.lanes; self.say(if self.lanes { "Lane map on" } else { "Lane map off" }) }
            Act::Lens => { self.lens = !self.lens; self.say(if self.lens { "Lens effects on" } else { "Lens effects off" }) }
            Act::Pilot => { self.manual = !self.manual; self.say(if self.manual { "You drive: W A S D or the arrows" } else { "Autopilot" }) } Act::Restart => { self.seed += 1; self.start(e) } Act::Full => self.full = true, Act::Open(_) | Act::Keys => {} }
        if matches!(a, Act::View(_) | Act::Rig(_)) { self.look = [0.0; 2] }
    }
    fn keys(&mut self, e: &mut Engine, i: &Input) {
        for k in &i.hit { match *k {
            0x31..=0x35 => self.act(e, Act::View(*k as usize - 0x31)), 0x37..=0x39 => self.act(e, Act::View(*k as usize - 0x32)), 0x42 => self.act(e, Act::Boxes), 0x4d => self.act(e, Act::Lanes), 0x36 => { let n = if self.view == View::Round { self.rig % rigs::NAMES.len() + 1 } else { self.rig.max(1) }; self.act(e, Act::Rig(n)) }
            0x50 => { self.manual = true; self.act(e, Act::Pilot) } 0x54 => self.act(e, Act::Weather((self.weather + 1) % Weather::NAMES.len())), 0x4e => self.act(e, Act::Weather(if e.weather[0].night > 0.9 { 0 } else { 5 })), 0x56 => self.act(e, Act::Image((self.image + 1) % menu::IMAGES.len())),
            0x4c => self.act(e, Act::Lens), 0x52 => self.act(e, Act::Restart), 0x48 => self.menu.toggle_keys(), 0x7a => self.full = true, 0x1b => self.quit |= !self.menu.close(), _ => {} } }
        let turn = [-i.drag[0] as f64 * 0.004, -i.drag[1] as f64 * 0.004]; let v = if self.view == View::Free { &mut self.face } else { &mut self.look }; v[0] += turn[0]; v[1] = (v[1] + turn[1]).clamp(if self.view == View::Car { GAZE[1] - GAZE[0] } else { -1.5 }, 1.5);
        let zoom = 0.88f64.powi(i.wheel); if self.view == View::Above { self.high = (self.high * zoom).clamp(12.0, 250.0) } else { self.away = (self.away * zoom).clamp(4.0, 40.0) }
    }
    /// One step of the world: the user's pedals and wheel, or the autopilot.
    fn drive(&mut self, e: &mut Engine, i: &Input) {
        let held = |a: u32, b: u32| i.down.contains(&a) || i.down.contains(&b); let free = self.view == View::Free; let (up, left, down, right) = (held(0x57, 0x26), held(0x41, 0x25), held(0x53, 0x28), held(0x44, 0x27));
        if free { let (s, c) = self.face[0].sin_cos(); let (z, l) = self.face[1].sin_cos(); let one = |a: bool, b: bool| a as i32 as f64 - b as i32 as f64; let (f, r) = (one(up, down), one(right, left)); let v = if i.down.contains(&0x10) { 60.0 } else { 15.0 } * DT;
            self.at[0] += (c * l * f + s * r) * v; self.at[1] += (s * l * f - c * r) * v; self.at[2] = (self.at[2] + (z * f + one(i.down.contains(&0x45), i.down.contains(&0x51))) * v).min(300.0) }
        else if !self.manual && (up || left || down || right) { self.manual = true; self.say("You drive. P for the autopilot") }
        let ego = &mut e.sim.worlds[0].ego;
        if !self.manual {
            self.stopped = 0.;
            if ego.reverse && ego.v < 0. { e.step(Some(&[1., 0.])); return }
            ego.reverse = false;
            e.step(None); return
        }
        let backing = !free && down && !up;
        if ego.v == 0. && backing {
            self.stopped += DT;
            if self.stopped >= 0.35 { ego.reverse = true; }
        } else {
            self.stopped = 0.;
            if ego.v >= 0. && ego.reverse { ego.reverse = false; self.pedal = 0.; }
        }
        let reverse = ego.reverse;
        let v = e.sim.worlds[0].ego.v.abs(); let (gas, want) = if free { (-0.3, 0.0) } else { (if down { -1.0 } else if up { 1.0 } else { -0.08 }, (left as i32 - right as i32) as f64 / (1.0 + (v / 9.0).powi(2))) };
        let near = |a: f64, b: f64, most: f64| a + (b - a).clamp(-most, most); self.pedal = if reverse { if backing { -1. } else if up { 1. } else { 0. } } else { near(self.pedal, gas, 5.0 * DT) }; self.wheel = near(self.wheel, want, 2.2 * DT); e.step(Some(&[self.pedal as f32, self.wheel as f32]))
    }
    /// Puts the camera where the chosen view wants it.
    fn aim(&mut self, e: &mut Engine, dt: f64) {
        let g = &e.sim.worlds[0].ego; let (x, y, z, yaw) = (g.x, g.y, g.z, g.yaw); let d = (yaw - self.yaw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI; self.yaw += d * (1.0 - (-dt * 5.0).exp());
        let net = &e.sim.town.net; let above = |p: [f64; 3], h: f64| [p[0], p[1], p[2].max(net.floor(p[0], p[1], p[2] - h).map_or(-1e9, |g| g.0) + h)]; let show = !matches!(self.view, View::Round | View::Voxels | View::Points | View::Map);
        let w = match self.view {
            View::Car => { let c = &mut e.cfg.cameras[0]; (c.yaw, c.pitch) = (self.look[0].to_degrees(), (self.look[1] + GAZE[0]).to_degrees()); None }
            View::Chase => { let (a, p) = (self.yaw + self.look[0], (-0.2 + self.look[1]).clamp(-1.4, 0.3)); let (c, s) = (p.cos() * self.away, p.sin() * self.away); Some((above([x - a.cos() * c, y - a.sin() * c, z + 1.3 - s], 0.5), a, p)) }
            View::Above => { let p = (-1.45 + self.look[1]).clamp(-1.55, -0.3); let a = self.yaw + self.look[0]; let c = self.high / -p.tan(); Some(([x - a.cos() * c, y - a.sin() * c, z + self.high], a, p)) }
            View::Free => { self.at = above(self.at, 0.4); Some((self.at, self.face[0], self.face[1])) } View::Round | View::Voxels | View::Points | View::Map => None };
        e.watch = w; if let Some(r) = e.renderer() { r.show_ego.set(show); r.optics.set([self.lens, self.lens, self.lens && self.view == View::Car]) }
    }
    /// The pictures of all cameras side by side.
    fn tiles(&self, e: &Engine, win: &mut Window) {
        let r = e.renderer().unwrap(); let wide = win.w; let px = win.pixels(); px.fill(0); let mut first = vec![0]; for c in &r.cfg.eyes { first.push(first.last().unwrap() + (c.w * c.h) as usize) }
        for t in &self.tiles { for row in 0..t.h { let (o, i) = (&mut px[(t.y + row) * wide + t.x..][..t.w], first[t.cam] + row * t.w);
            show(r, self.image, i, o) } }
        let l = win.line(); for t in &self.tiles { let (x, y) = (t.x as i32 + l / 2, (t.y + t.h) as i32 - l * 3 / 2); if !self.menu.covers(x, y, win.measure(&t.name, true), l) { win.text(x, y, &t.name) } }
    }
    /// Changes the cameras when the view asks for others. They share the window, so there are about as many pixels as before.
    fn lenses(&mut self, e: &mut Engine, win: &Window) -> R<()> {
        let want = match self.view { View::Round => Some(self.rig), View::Voxels => Some(VOXELS), View::Points => Some(POINTS), View::Map => Some(MAP), _ => None }; let out = outputs(self.image); if want == self.shown && out == e.cfg.outputs && self.drawn == (win.w, win.ht) { return Ok(()) } self.shown = want; self.drawn = (win.w, win.ht); e.cfg.outputs = out; e.cfg.rangers = if want == Some(POINTS) { vec![cloud::live()] } else if want == Some(MAP) { vec![cloud::sensor()] } else { vec![] }; self.cloud = Cloud::default(); e.cfg.voxels = (want == Some(VOXELS)).then_some(voxels::GRID);
        match want { None => e.set_cameras(vec![single()], win.w as u32, win.ht as u32),
            Some(0) => { let (w, h) = ((win.w - 4) / 3 & !1, (win.ht - 2) / 2 & !1); self.tiles = PLACES.iter().enumerate().map(|(n, (cam, name))| Tile { cam: *cam, x: n % 3 * (w + 2), y: n / 3 * (h + 2), w, h, name: name.to_string() }).collect(); e.set_cameras(surround(), w as u32, h as u32) }
            Some(VOXELS | POINTS | MAP) => e.set_cameras(vec![single()], 160, 90),
            Some(n) => { let (c, t) = rigs::cameras(n - 1, win.w, win.ht); self.tiles = t; e.set_cameras(c, win.w as u32, win.ht as u32) } }
    }
    /// Boxes and the lane map over a picture taken from `eye`.
    fn over(&self, e: &Engine, px: &mut [u32], wide: usize, depth: Option<&[f32]>, eye: Eye) {
        let far = if depth.is_some() { 90.0 } else { 120.0 }; let mut o = Over { px, wide, depth, eye }; if self.lanes { if let Ok(l) = e.lanes(0, far) { o.lanes(&l) } }
        if self.boxes { if let Ok(v) = e.things(0, far) { for t in &v { o.thing(t, match t.class { 12 | 13 => 0xff5ea0, 19 => 0xff9d3c, 7 => 0x4be36a, 8 => 0xf5e04b, 15 | 16 => 0x7fd0ff, _ => 0x38a8ff }) } } if depth.is_none() { o.thing(&streetloom::engine::Thing { id: 0, class: 14, mid: [0.0, 0.0, 0.75], size: [4.6, 1.9, 1.5], yaw: 0.0, speed: 0.0 }, 0xffffff) } }
    }
    fn paint(&mut self, e: &Engine, win: &mut Window, fps: f64) {
        let r = e.renderer().unwrap(); if matches!(self.shown, Some(POINTS | MAP)) { let wide = win.w; self.cloud.add(e, self.shown == Some(MAP)); let eye = self.cloud.eye(wide, win.ht, self.look[0], (-0.42 + self.look[1]).clamp(-1.55, 0.1), self.away * 2.6); self.cloud.draw(win.pixels(), wide, &eye, self.image, colour); self.over(e, win.pixels(), wide, None, eye) } else if self.shown == Some(VOXELS) { let wide = win.w; if let Some(l) = r.scan() { voxels::draw(l.filled(), win.pixels(), wide, self.look[0], (-0.5 + self.look[1]).clamp(-1.5, 0.1), self.away * 3.0, colour) } } else if e.cfg.cameras.len() > 1 { self.tiles(e, win) } else { let px = win.pixels();
        show(r, self.image, 0, px); let (wide, high) = (win.w, win.ht); let g = &e.sim.worlds[0].ego; if let (true, Some(p)) = (self.boxes || self.lanes, e.eye()) {
            let size = e.sim.town.size; let f = sim::frame(g.yaw, g.tilt().0, g.tilt().1); let d = [streetloom::net::wrap(p.pos[0] - g.x, size), streetloom::net::wrap(p.pos[1] - g.y, size), p.pos[2] - g.z]; let on = |v: [f64; 3]| f.map(|a| a[0] * v[0] + a[1] * v[1] + a[2] * v[2]);
            self.over(e, win.pixels(), wide, Some(r.depth()), Eye { at: on(d), axes: p.axes.map(on), lens: p.focal[0], mid: [wide as f64 * 0.5, high as f64 * 0.5] }) } }
        let g = &e.sim.worlds[0].ego; let rig = if self.view == View::Round { self.rig } else { 0 };
        let now = Now { speed: g.v.hypot(g.vy) * 3.6, back: g.reverse, manual: self.manual, fps, view: if rig > 0 { None } else { VIEWS.iter().position(|v| *v == self.view) }, rig, image: self.image, lens: self.lens, boxes: self.boxes, lanes: self.lanes, weather: self.weather, note: (self.since.elapsed() < Duration::from_millis(2500) && !self.note.is_empty()).then(|| self.note.clone()) }; self.menu.draw(win, &now)
    }
}

/// A picture for a window with `room`: every pixel of the screen gets its own, up to 4K, or a `part` of them where that is too slow.
fn fit(room: (usize, usize), part: f64) -> (usize, usize) { let k = part.min((3840.0 * 2160.0 / (room.0 * room.1) as f64).sqrt()).min(1.0); (((room.0 as f64 * k) as usize).max(320) & !1, ((room.1 as f64 * k) as usize).max(180) & !1) }
/// Steps of `App::part`, and the slowest picture that is still smooth, in seconds.
const PARTS: [f64; 4] = [1.0, 0.8, 0.65, 0.5]; const SMOOTH: f64 = 1.0 / 24.0;

pub fn run() -> R<()> {
    let mut map = None; let mut fixed = false; let (mut w, mut h) = (1600usize, 900usize); for a in std::env::args_os().skip(1).map(PathBuf::from) { match a.to_string_lossy().split_once('x').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))) { Some((a, b)) if (320..=3840).contains(&a) && (180..=2160).contains(&b) => { (w, h) = (a & !1, b & !1); fixed = true } _ => map = Some(a) } }
    let pack = pack()?; let mut win = Window::new("Streetloom", w, h)?; let Some(e) = load(&mut win, &pack, map) else { return Ok(()) }; let mut e = e?;
    let mut a = App { view: View::Chase, look: [0.0; 2], away: 9.0, high: 60.0, yaw: 0.0, at: [0.0; 3], face: [0.0; 2], manual: false, stopped: 0., pedal: 0.0, wheel: 0.0, weather: 0, image: 0, boxes: false, lanes: false, cloud: Cloud::default(), lens: true, menu: Menu::new(), full: false, quit: false, rig: 0, shown: None, tiles: vec![], drawn: (w, h), part: 1.0, seed: 1, note: String::new(), since: Instant::now(), crashed: false }; a.start(&mut e);
    let (mut last, mut owed, mut fps, mut stuck) = (Instant::now(), 0.0, 60.0, 0.0); let (mut room, mut still, mut slow) = (win.room(), 0.0, 0.0);
    loop {
        let now = Instant::now(); let dt = (now - last).as_secs_f64(); last = now; owed = (owed + dt).min(0.1); fps += (1.0 / dt.max(1e-4) - fps) * 0.05;
        let (quit, full, drop) = win.input(|i| { if let Some(c) = a.menu.input(i) { a.act(&mut e, c) } a.keys(&mut e, i); while owed >= DT { owed -= DT; a.drive(&mut e, i); let f = e.sim.worlds[0].flags; if f & (sim::HIT_CAR | sim::HIT_PERSON | sim::HIT_STATIC) != 0 && !a.crashed { a.crashed = true; a.say("Crash. R starts somewhere else") } if f & sim::TRIP_END != 0 { stuck = 9.0 } } (i.closed || a.quit, std::mem::take(&mut a.full), i.dropped.take()) });
        if quit { return Ok(()) } if full { win.fullscreen() }
        // The road ends here, or the autopilot stands after a crash.
        stuck = if a.crashed && !a.manual { stuck + dt } else if stuck < 9.0 { 0.0 } else { stuck };
        if stuck > 5.0 { stuck = 0.0; a.seed += 1; a.start(&mut e); a.say("New start") }
        if let Some(m) = drop { let old = e.cfg.map.clone(); std::mem::drop(e); let mut bad = None; e = match load(&mut win, &pack, Some(m)) { None => return Ok(()), Some(Ok(e)) => e, Some(Err(t)) => { bad = Some(t); match load(&mut win, &pack, old) { None => return Ok(()), Some(r) => r? } } }; a.shown = None; a.start(&mut e); if let Some(t) = bad { a.say(format!("Could not open it: {t}")) } last = Instant::now(); continue }
        // The picture follows the window once that has kept its size for a moment. A size given by hand stays.
        if !fixed { let now = win.room(); if now != room { (room, still, slow, a.part) = (now, 0.0, 0.0, 1.0) } else { still += dt }
            if still > 1.0 && dt > SMOOTH && dt < 1.0 { slow += dt } else { slow = (slow - dt).max(0.0) }
            if slow > 1.5 { if let Some(p) = PARTS.iter().find(|p| **p < a.part) { a.part = *p } (slow, still) = (0.0, 0.25) }
            if let Some(v) = room { let v = fit(v, a.part); if still > 0.2 && v != (win.w, win.ht) { win.resize(v.0, v.1)?; last = Instant::now() } } }
        a.lenses(&mut e, &win)?; a.aim(&mut e, dt.min(0.1)); e.observe(true)?; a.paint(&e, &mut win, fps); win.show(now.elapsed() < Duration::from_millis(8));
    }
}

#[cfg(test)] mod tests { use super::*;
    #[test] fn pictures_fit_the_screen() { assert_eq!(fit((1920, 1200), 1.0), (1920, 1200)); assert_eq!(fit((3840, 2160), 1.0), (3840, 2160)); assert_eq!(fit((3840, 2160), 0.5), (1920, 1080)); let (w, h) = fit((7680, 4320), 1.0); assert!(w * h <= 3840 * 2160 && w * 9 / 16 == h); assert_eq!(fit((321, 181), 0.5), (320, 180)) }
}
