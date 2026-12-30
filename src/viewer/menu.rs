//! What lies on the picture: the speed in a corner, and a slim bar with menus that goes away when the mouse rests.
use crate::{rigs, window::{Input, Window}};
use std::time::{Duration, Instant};
use streetloom::street::Weather;

/// What the user can choose. `Open`: one of the menus of the bar.
#[derive(Clone, Copy, PartialEq, Debug)] pub enum Act { Open(usize), View(usize), Rig(usize), Image(usize), Weather(usize), Lens, Boxes, Lanes, Pilot, Restart, Keys, Full }
/// What is chosen now. `rig`: one more than its number, 0 for none.
pub struct Now { pub speed: f64, pub back: bool, pub manual: bool, pub fps: f64, pub view: Option<usize>, pub rig: usize, pub image: usize, pub lens: bool, pub boxes: bool, pub lanes: bool, pub weather: usize, pub note: Option<String> }

pub const VIEWS: [(&str, &str); 8] = [("Chase", "1"), ("Driver", "2"), ("Above", "3"), ("Free flight", "4"), ("Six cameras", "5"), ("Voxels", "7"), ("LiDAR", "8"), ("Point map", "9")];
pub const IMAGES: [&str; 7] = ["Colour", "Depth", "Classes", "Instances", "Panoptic", "Motion", "Surfaces"];
/// Only what no menu says.
const KEYS: [(&str, &str); 9] = [("W A S D", "Drive, also with the arrows"), ("Hold S", "Reverse, once at rest"), ("E  Q  Shift", "Free flight: up, down, faster"), ("Drag", "Look around"), ("Wheel", "Distance"), ("N", "Day or night"), ("H", "Show or hide this list"), ("Esc", "Close a menu, or quit"), (".xodr file", "Drop it here to drive on that map")];
const DARK: u32 = 0x12151a; const WHITE: u32 = 0xf4f6f8; const DIM: u32 = 0xa4adb8; const BLUE: u32 = 0x5cb0ff;
#[derive(Clone, Copy, PartialEq)] struct Area { x: i32, y: i32, w: i32, h: i32 }
impl Area { fn has(&self, p: [i32; 2]) -> bool { p[0] >= self.x && p[0] < self.x + self.w && p[1] >= self.y && p[1] < self.y + self.h } }
pub fn weather(n: usize) -> String { let s = Weather::NAMES[n].replace('_', " "); s[..1].to_uppercase() + &s[1..] }

pub struct Menu { open: Option<usize>, keys: bool, /** The bar stays at least until then. */ until: Instant, mouse: [i32; 2], /** Where things can be clicked, those on top last. */ areas: Vec<(Area, Option<Act>)> }
impl Menu {
    pub fn new() -> Menu { Menu { open: None, keys: false, until: Instant::now() + Duration::from_secs(6), mouse: [-1; 2], areas: vec![] } }
    pub fn toggle_keys(&mut self) { self.keys = !self.keys; self.open = None }
    /// Closes what is open. False: nothing was.
    pub fn close(&mut self) -> bool { let was = self.open.is_some() || self.keys; (self.open, self.keys) = (None, false); was }
    /// What was clicked. Clicks on the bar and its menus do not turn the view.
    pub fn input(&mut self, i: &mut Input) -> Option<Act> {
        self.mouse = i.mouse; let mut out = None; if i.moved && !i.held { self.until = Instant::now() + Duration::from_millis(2500) }
        if let Some(p) = i.click { match self.areas.iter().rev().find(|a| a.0.has(p)) {
            Some((_, act)) => { i.held = false; i.drag = [0; 2]; match *act { Some(Act::Open(k)) => { self.keys = false; self.open = if self.open == Some(k) { None } else { Some(k) } } Some(Act::Keys) => self.toggle_keys(), Some(a) => { self.open = None; out = Some(a) } None => {} } }
            None => self.open = None } }
        out
    }
    /// Whether something of the menu lay there in the last picture.
    pub fn covers(&self, x: i32, y: i32, w: i32, h: i32) -> bool { self.areas.iter().any(|(a, _)| x < a.x + a.w && x + w > a.x && y < a.y + a.h && y + h > a.y) }
    fn panel(&mut self, win: &mut Window, a: Area, act: Option<Act>) { let r = win.line() / 4; blend(win, a, r, DARK, 0.78); self.areas.push((a, act)) }
    /// A line that can be chosen: lighter under the mouse.
    fn row(&mut self, win: &mut Window, a: Area, act: Act) { if a.has(self.mouse) { blend(win, a, win.line() / 5, WHITE, 0.14) } self.areas.push((a, Some(act))) }
    pub fn draw(&mut self, win: &mut Window, n: &Now) {
        self.areas.clear(); let l = win.line(); let (pad, gap) = (l / 2, l / 3); let (wide, high) = (win.w as i32, win.ht as i32); let tall = l + l / 2; let mid = (tall - l) / 2 + l / 12;
        let bar = Area { x: 0, y: high - tall - 2 * gap, w: wide, h: tall + 2 * gap }; let shown = self.open.is_some() || self.keys || Instant::now() < self.until || (self.mouse[0] > 0 && bar.has(self.mouse) && !self.mouse.contains(&(wide - 1)) && self.mouse[1] < high - 1);
        // The corner: speed, who drives, and the note of the last seconds.
        let speed = format!("{:.0} km/h", n.speed); let mut dim = if n.back { "Reverse" } else if n.manual { "You drive" } else { "Autopilot" }.to_string(); if shown { dim += &format!("    {:.0} fps", n.fps) }
        let room = win.measure("888 km/h", true); let w = pad * 3 + room + win.measure(&dim, false); let a = Area { x: gap, y: gap, w, h: tall }; blend(win, a, l / 4, DARK, 0.6); win.label(a.x + pad, a.y + mid, &speed, true, WHITE); win.label(a.x + 2 * pad + room, a.y + mid, &dim, false, DIM);
        if let Some(s) = &n.note { let a = Area { x: gap, y: 2 * gap + tall, w: 2 * pad + win.measure(s, false), h: tall }; blend(win, a, l / 4, DARK, 0.6); win.label(a.x + pad, a.y + mid, s, false, WHITE) }
        if !shown { return }
        // The bar. Without room for everything it does without the names of the menus, then without the last buttons.
        let rig = if n.rig > 0 { rigs::NAMES[n.rig - 1].1 } else { "Off" };
        let mut items: Vec<(&str, String, Act)> = vec![("View", n.view.map_or("Rig", |v| VIEWS[v].0).into(), Act::Open(0)), ("Rig", rig.into(), Act::Open(1)), ("Image", IMAGES[n.image].into(), Act::Open(2)), ("Weather", weather(n.weather), Act::Open(3)), ("", if n.manual { "Autopilot" } else { "Drive" }.into(), Act::Pilot), ("", "New place".into(), Act::Restart), ("", "Keys".into(), Act::Keys), ("", "Full screen".into(), Act::Full)];
        let size = |win: &Window, i: &(&str, String, Act), names: bool| 2 * pad + win.measure(&i.1, true) + if !i.0.is_empty() { l * 2 / 3 + if names { win.measure(i.0, false) + pad / 2 } else { 0 } } else { 0 };
        let total = |win: &Window, items: &[(&str, String, Act)], names| items.iter().map(|i| size(win, i, names)).sum::<i32>(); let names = total(win, &items, true) <= wide - 2 * gap; if !names && n.rig == 0 { items[1].1 = "Rig off".into() } while items.len() > 1 && total(win, &items, names) > wide - 2 * gap { items.pop(); }
        let w = total(win, &items, names); let b = Area { x: (wide - w) / 2, y: high - tall - gap, w, h: tall }; self.panel(win, b, None); let (mut x, mut from) = (b.x, b.x);
        for i in &items {
            let w = size(win, i, names); let a = Area { x, y: b.y, w, h: tall }; self.row(win, a, i.2); let on = i.2 == Act::Keys && self.keys || matches!(i.2, Act::Open(k) if self.open == Some(k)); if matches!(i.2, Act::Open(k) if self.open == Some(k)) { from = x }
            let mut t = x + pad; if names && !i.0.is_empty() { win.label(t, b.y + mid, i.0, false, DIM); t += win.measure(i.0, false) + pad / 2 } win.label(t, b.y + mid, &i.1, true, if on { BLUE } else { WHITE });
            if !i.0.is_empty() { arrow(win, x + w - pad - l / 5, b.y + tall / 2, l / 5, if on { BLUE } else { DIM }) }
            x += w; if x < b.x + b.w { blend(win, Area { x, y: b.y + tall / 4, w: 1, h: tall / 2 }, 0, WHITE, 0.18) }
        }
        let room = b.y - 2 * gap;
        if let Some(k) = self.open {
            let rows: Vec<(String, &str, bool, Act)> = match k {
                0 => VIEWS.iter().enumerate().map(|(i, v)| (v.0.to_string(), v.1, n.view == Some(i), Act::View(i))).collect(),
                1 => rigs::NAMES.iter().enumerate().map(|(i, v)| (v.1.to_string(), if i == 0 { "6" } else { "" }, n.rig == i + 1, Act::Rig(i + 1))).collect(),
                2 => IMAGES.iter().enumerate().map(|(i, v)| (v.to_string(), if i == 0 { "V" } else { "" }, n.image == i, Act::Image(i))).chain([("3D boxes".into(), "B", n.boxes, Act::Boxes), ("Lane map".into(), "M", n.lanes, Act::Lanes), ("Lens effects".into(), "L", n.lens, Act::Lens)]).collect(),
                _ => (0..Weather::NAMES.len()).map(|i| (weather(i), if i == 0 { "T" } else { "" }, n.weather == i, Act::Weather(i))).collect() };
            let step = l + l / 4; let deep = (((room - gap) / step).max(1) as usize).min(rows.len()); let w = rows.iter().map(|r| win.measure(&r.0, r.2)).max().unwrap_or(0) + 3 * pad + l; let cols = rows.len().div_ceil(deep) as i32;
            let a = Area { x: from.min(wide - gap - w * cols).max(0), y: b.y - gap - deep as i32 * step - gap, w: w * cols, h: deep as i32 * step + gap }; self.panel(win, a, None);
            for (i, r) in rows.iter().enumerate() { let q = Area { x: a.x + (i / deep) as i32 * w + gap / 2, y: a.y + gap / 2 + (i % deep) as i32 * step, w: w - gap, h: step }; self.row(win, q, r.3); win.label(q.x + pad / 2, q.y + l / 6, &r.0, r.2, if r.2 { BLUE } else { WHITE }); win.label(q.x + q.w - pad / 2 - win.measure(r.1, false), q.y + l / 6, r.1, false, DIM) }
        } else if self.keys {
            let step = l + l / 6; let left = KEYS.iter().map(|k| win.measure(k.0, true)).max().unwrap_or(0); let w = left + KEYS.iter().map(|k| win.measure(k.1, false)).max().unwrap_or(0) + 3 * pad; let h = KEYS.len() as i32 * step + 2 * gap;
            let a = Area { x: (b.x + b.w - w).max(0), y: (b.y - gap - h).max(0), w, h }; self.panel(win, a, None); for (i, k) in KEYS.iter().enumerate() { let y = a.y + gap + i as i32 * step; win.label(a.x + pad, y, k.0, true, WHITE); win.label(a.x + 2 * pad + left, y, k.1, false, DIM) }
        }
    }
}
/// Lays a colour over part of the picture. `r`: how round the corners are.
fn blend(win: &mut Window, a: Area, r: i32, rgb: u32, share: f32) {
    let (wide, high) = (win.w as i32, win.ht as i32); let px = win.pixels(); let r = r as f32;
    for y in a.y.max(0)..(a.y + a.h).min(high) { for x in a.x.max(0)..(a.x + a.w).min(wide) {
        let out = |p: i32, from: i32, n: i32| { let m = (p - from) as f32 + 0.5; (r - m).max(m - (n as f32 - r)).max(0.0) }; let (u, v) = (out(x, a.x, a.w), out(y, a.y, a.h)); let k = if u > 0.0 && v > 0.0 { (r + 0.5 - u.hypot(v)).clamp(0.0, 1.0) } else { 1.0 };
        let s = (share * k * 256.0) as u32; let p = &mut px[(y * wide + x) as usize]; let two = |m: u32| ((*p & m) as u64 * (256 - s) as u64 + (rgb & m) as u64 * s as u64 >> 8) as u32 & m; *p = two(0xff00ff) | two(0x00ff00) } }
}
/// A small triangle pointing up: here a menu opens.
fn arrow(win: &mut Window, x: i32, y: i32, r: i32, rgb: u32) { for d in 0..=r { blend(win, Area { x: x - d, y: y - r / 2 + d, w: 2 * d + 1, h: 1 }, 0, rgb, 1.0) } }
