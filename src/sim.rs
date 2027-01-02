//! Traffic, signals, pedestrians and the ego vehicle on a lane network. Every world is independent and fully decided by its seed and actions.
//! A driver follows its lane and whoever is ahead. Before a junction it stops unless it holds a grant: no granted vehicle whose way
//! touches its own is still in the shared zone, the light allows it, nobody with priority is close, and there is room behind the junction.
use crate::{net::{wrap, Net, Path, Pose, Rule, BEYOND, NONE}, scene::{self, Instance, Rng, TILE}};
pub use crate::net::{overlap, Obb};
use std::{collections::VecDeque, f64::consts::{PI, TAU}};
pub mod body; pub mod dents; pub mod falls; mod lanes; pub mod orders; pub mod specks; pub mod tumble; pub mod tyres; pub use orders::{Patch, Stroll, ACTOR}; pub use lanes::{Ask, Swap, Will}; use lanes::{follow, shortest};

#[derive(Clone, Copy)] pub struct Kind { pub mesh: u32, pub l: f64, pub w: f64, pub h: f64, /** What the mirrors add to the width. */ pub mirrors: f64, pub heavy: bool, /** Of all cars on the road, for the heavy ones; the others share the rest. */ pub share: f64, /** Of the light ones: seen a quarter as often. */ pub rare: bool, /** See `Pack::wheels`. */ pub wheels: [f64; 4], /** Something on two wheels: its rider in `Cast::riders`. */ pub bike: Option<u8>, /** 1: scooter, 2: motorbike, 0: anything else. */ pub motor: u8 }
impl Kind { /** Whether somebody has to pedal. */ pub fn pedal(&self) -> bool { self.bike.is_some() && self.motor == 0 } }
/// Meshes the simulation needs: car kinds (0 is the ego's), pedestrians [character][pose], signal heads red, yellow, green.
pub struct Cast { /** Share of cyclists among light vehicles in streets. */ pub cyclists: f64, /** Share of motorbikes and scooters among light vehicles. */ pub motorbikes: f64, pub cars: Vec<Kind>, /** The outline of each kind of car at bumper height, which is what collides. */ pub shapes: Vec<body::Shape>, pub people: Vec<Vec<u32>>, /** So many of them are adults; the others, at the end, are children. */ pub adults: usize, /** How everybody falls to the left: meshes and where the trunk is. */ pub falls: Vec<Vec<(u32, crate::figures::spill::Frame)>>, pub riders: Vec<falls::Rider>, /** Length, width and height of each character. */ pub size: Vec<[f32; 3]>, /** A ferry. */ pub boat: Option<u32>, pub signal: [u32; 3] }

// A stable start phase prevents groups leaving a crossing in lockstep.
fn walk_frame(steps: usize, distance: f64, speed: f64, id: usize) -> usize {
    if speed == 0.0 { return steps }
    if steps == POSES { return (distance / CYCLE * steps as f64) as usize % steps }
    ((distance / CYCLE * steps as f64).round() as usize + id * 7) % steps
}
#[test]
fn gait_cycles() {
    for steps in [8, 16] {
        for id in 0..8 {
            assert_eq!(walk_frame(steps, 0.4, 0., id), steps);
            let mut frames: Vec<_> = (0..steps).map(|k| walk_frame(steps, k as f64 * CYCLE / steps as f64, 1., id)).collect();
            frames.sort();
            assert_eq!(frames, (0..steps).collect::<Vec<_>>());
        }
    }
    assert_ne!(walk_frame(16, 0., 1., 0), walk_frame(16, 0., 1., 1));
}
pub const CYCLE: f64 = 1.45; pub const POSES: usize = 8;
pub const HIT_CAR: u32 = 1; pub const HIT_PERSON: u32 = 2; pub const HIT_STATIC: u32 = 4; pub const OFF_ROAD: u32 = 8; pub const RED_LIGHT: u32 = 16; pub const OFF_ROUTE: u32 = 32; /** The road ends here. */ pub const TRIP_END: u32 = 64;
pub const EGO: usize = 15; pub const ROUTE: usize = 20; pub const OBJECTS: usize = 32; pub const OBJECT: usize = 8;

/// `go`: may enter the junction ahead. `halted`: has stood at the line. `prev`: the path it came from.
#[derive(Clone, Debug)] struct Car { path: u32, next: u32, prev: u32, s: f64, v: f64, kind: u8, seed: u32, brisk: f64, acc: f64, go: bool, halted: bool, wait: f64, /** Seconds since it last moved. */ still: f64, /** Metres left of the lane's centre, by choice. */ side: f64, swap: Option<Swap>, ask: Option<Ask>, /** No change of lane before this time. */ rest: f64, will: Will, luck: [f64; 4], /** Placed from outside: stays, however far away. */ pinned: bool, /** Not on a lane: goes straight on from here. */ free: Option<Pose>, wreck: bool, /** Placed without a height: it keeps to the ground. */ grounded: bool, /** An empty place. */ hidden: bool, /** Paths still to come, the last one first. */ route: Vec<u32>, /** Lamps set from outside, + 8. */ show: u32, /** Speed east and north and turning speed, while it slides after a crash. */ drift: Option<[f64; 3]>, /** Bicycles: seconds since it began to fall over, below 0 to the right, and whether its rider has come off. */ tip: f64, /** Has rolled over. */ roll: tumble::Roll, alone: bool, /** Metres it goes to the left per metre ahead while it swerves. */ veer: f64, sway: body::Sway, dents: dents::Dents }
impl Car {
    /// Stands here for good, not in a queue.
    fn stands(&self) -> bool { self.wreck || self.free.is_some() && self.v < 0.1 || self.will.cap <= 0.0 }
    fn ignores(&self, what: usize) -> bool { self.luck[what] < self.will.ignore[what] }
}
/// `on`: walks from the start of its walk to the end. `wait`: the crossing it wants to take next.
#[derive(Clone)] struct Ped { walk: u32, on: bool, s: f64, v: f64, pace: f64, walked: f64, who: u8, wait: Option<(u32, bool)>, /** Off the pavements. */ free: Option<Stroll>, fall: Option<falls::Fall>, /** The colours of their clothes, if they came off a bicycle. */ look: Option<u32>, pinned: bool, hidden: bool }
#[derive(Clone, Default)] pub struct Ego { /** Viewer-selected parking gear. Negative policy actions remain brakes. */ pub reverse: bool, pub x: f64, pub y: f64, pub z: f64, pub yaw: f64, /** Rise per metre ahead and to the left. */ pub slope: f64, pub bank: f64, pub v: f64, pub acc: f64, pub steer: f64, plan: VecDeque<u32>, s: f64, pub lateral: f64, pub progress: f64, slip: (f64, f64, f64), brisk: f64, prev: u32, go: bool, halted: bool, wait: f64, swap: Option<Swap>, ask: Option<Ask>, rest: f64, /** Speed to the left and turning speed, with `tyres`. */ pub vy: f64, pub spin: f64, /** Drives to a destination. */ routed: bool, /** How its autopilot drives. */ pub will: Will, /** As `Car::drift`. */ crash: Option<[f64; 3]>, /** Has hit something: the autopilot drives no further. */ dent: bool, pub sway: body::Sway, /** Engine and brakes, sliding tyres only. */ gear: tyres::Gear, /** Rolls over. */ pub roll: tumble::Roll, pub dents: dents::Dents }
/// `order`: cars by path and place. `hold`: who may touch a junction, as (way, place on it, car, granted but still outside). `on_road`: people on crossings, as (crossing, place, direction, pace).
#[derive(Clone)] pub struct World { pub seed: u64, r: Rng, pub time: f64, pub steps: u32, pub ego: Ego, cars: Vec<Car>, peds: Vec<Ped>, /** So many people have a place in this world, whether or not they are there. */ room: usize, order: Vec<(u32, f64, u16)>, hold: Vec<(u32, f64, u16)>, on_road: Vec<(u32, f64, f64, f64)>, /** What moves outside the lanes, and how fast: the ego when someone else drives it, cars and people placed freely. */ loose: Vec<(Obb, f64)>, pub flags: u32, /** Changes of lane so far. */ pub changes: u32, /** Grip of the road: 1 dry asphalt. */ pub grip: f64, /** Water that stands on the road, 0 to 1: fast tyres swim on it. */ pub water: f64, /** Brakes that do not lock, wheels that do not spin, and stability control. */ pub aids: bool, pub patches: Vec<Patch>, /** How wet the road is, 0 to 1. */ pub damp: f64, /** Traffic lights set from outside, whatever the clock says: (junction, phase, 0 green, 1 yellow or 2 red). */ lamps: Vec<(u32, u8, u8)>, specks: Vec<specks::Speck>, /** The dents of the ego and the cars one step ago. */ marks: Vec<dents::Dents> }
/// Read-only facts shared by all worlds.
pub struct Town { pub side: usize, pub size: f64, pub cast: Cast, pub net: Net, /** What stands in each tile, and which kind of car it is (255: none). */ tiles: Vec<Vec<(Obb, u8)>>, slots: usize, /** Ferries under way. */ boats: usize }
pub struct Sim { pub town: Town, pub worlds: Vec<World>, pub dt: f64, /** The ego slides when it asks too much of its tyres. */ pub tyres: bool, n_cars: usize, n_peds: usize }

const AMAX: [f64; 2] = [1.9, 1.1]; const BRAKE: f64 = 2.6;
/// Forward, left and up of a body on a slope. Slopes are metres of rise per metre; a bank above 1 is that of a car that has rolled over, see `tumble::bank_of`.
pub fn frame(yaw: f64, slope: f64, bank: f64) -> [[f64; 3]; 3] {
    let (s, c) = yaw.sin_cos(); if slope == 0.0 && bank == 0.0 { return [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]] }
    let n = (1.0 + slope * slope).sqrt(); let f = [c / n, s / n, slope / n]; let l = if bank.abs() <= 1.0 { [-s, c, bank] } else { let (up, on) = tumble::angle_of(bank).sin_cos(); [-s * on - f[2] * c * up, c * on - f[2] * s * up, up] }; let d = l[0] * f[0] + l[1] * f[1] + l[2] * f[2]; let l = [l[0] - d * f[0], l[1] - d * f[1], l[2] - d * f[2]]; let n = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt(); let l = l.map(|a| a / n);
    [f, l, [f[1] * l[2] - f[2] * l[1], f[2] * l[0] - f[0] * l[2], f[0] * l[1] - f[1] * l[0]]]
}

/// Has this driver waited so long that the others let them in?
fn due(c: &Car) -> bool { c.wait % 35.0 > 20.0 }
/// Seconds to drive `d` metres from speed `v` when accelerating gently up to `cap`.
fn pass(d: f64, v: f64, cap: f64) -> f64 { ((-v + (v * v + 2.4 * d).sqrt()) / 1.2).max(d / cap.max(v)) }

impl Town {
    fn path(&self, i: u32) -> &Path { &self.net.paths[i as usize] }
    /// What a traffic light shows in this world: 0 green, 1 yellow, 2 red. Set from outside, or by the clock.
    pub fn signal(&self, w: &World, j: u32, phase: u8) -> u8 { w.lamps.iter().find(|l| (l.0, l.1) == (j, phase)).map_or_else(|| self.net.signal(j, phase, w.time).0, |l| l.2) }
    fn until_green(&self, w: &World, j: u32, phase: u8) -> f64 { if w.lamps.iter().any(|l| (l.0, l.1) == (j, phase)) { f64::INFINITY } else { self.net.until_green(j, phase, w.time) } }
    fn light(&self, w: &World, way: u32) -> Option<u8> { let p = self.path(way); Some(self.signal(w, p.junction?, p.light?)) }
    fn near(&self, w: &World, x: f64, y: f64) -> f64 { wrap(x - w.ego.x, self.size).hypot(wrap(y - w.ego.y, self.size)) }
    fn reach(&self) -> f64 { (self.size * 0.5 - 20.0).min(300.0) }
    fn kind(&self, c: &Car) -> Kind { self.cast.cars[c.kind as usize] }
    /// Where to go after `path`. Turns are rarer than going on; long vehicles take the widest way.
    fn choose(&self, r: &mut Rng, path: u32, heavy: bool) -> u32 {
        let all = &self.path(path).next; let endless = all.iter().any(|k| self.path(*k).endless); let ok = |k: &&u32| !endless || self.path(**k).endless; if all.len() < 2 { return all.first().copied().unwrap_or(NONE) }
        if heavy { let roomy = |k: &u32| { let p = self.path(*k); p.width.min(p.next.first().map_or(9.0, |n| self.path(*n).width)) >= 2.9 }; return *all.iter().filter(ok).max_by(|a, b| roomy(a).cmp(&roomy(b)).then(self.path(**a).bend.total_cmp(&self.path(**b).bend))).unwrap() }
        let weight = |k: &u32| match self.path(*k).turn { 2 => 0.37, 3 => 0.39, _ => 1.0 }; let mut x = r.f() * all.iter().filter(ok).map(weight).sum::<f64>(); let mut last = NONE; for k in all.iter().filter(ok) { last = *k; x -= weight(k); if x < 0.0 { break } } last
    }
    /// A random entry of the lists of the cells around the ego.
    fn somewhere(&self, r: &mut Rng, lists: &[Vec<(u32, f64)>], x: f64, y: f64, hi: f64) -> Option<(u32, f64)> { let v = &lists[self.net.cell_at(self.net.cell(x + r.range(-hi, hi), y + r.range(-hi, hi)))]; if v.is_empty() { None } else { Some(v[r.below(v.len())]) } }
    /// How far a cyclist keeps to the right of the middle of the lane.
    fn kerb(&self, path: u32) -> f64 { -(0.5 * self.path(path).width - 0.7).clamp(0.0, 1.5) }
    fn spawn_car(&self, w: &mut World, lo: f64, hi: f64, tight: f64) -> Option<Car> {
        for _ in 0..90 {
            let (x, y) = (w.ego.x, w.ego.y); let Some((path, s)) = self.somewhere(&mut w.r, &self.net.places, x, y, hi) else { continue }; let p = self.path(path).pose(s); let d = self.near(w, p.x, p.y); if d < lo || d > hi || w.cars.iter().any(|c| !c.hidden && (c.free.is_some_and(|q| wrap(q.x - p.x, self.size).hypot(wrap(q.y - p.y, self.size)) < tight) || c.path == path && (c.s - s).abs() < tight || c.swap.is_some_and(|q| q.from == path && (q.s - s).abs() < tight + 4.0))) { continue }
            let q = w.r.f(); let all = &self.cast.cars; let mut sum = 0.0; let big = (0..all.len()).rev().filter(|i| all[*i].heavy).find(|i| { sum += all[*i].share; q < sum }); let kind = big.unwrap_or_else(|| { let car = |k: &Kind| !k.heavy && k.bike.is_none(); let often = |k: &Kind| if !car(k) { 0 } else if k.rare { 1 } else { 4 }; let mut n = w.r.below(all.iter().map(often).sum()); (0..all.len()).find(|i| { let o = often(&all[*i]); let hit = n < o; n -= o.min(n); hit }).unwrap() });
            // Some come on two wheels: motorbikes on all roads, scooters and bicycles in streets only.
            let street = self.path(path).limit <= 14.0; let (a, b) = (if street { self.cast.cyclists } else { 0.0 }, self.cast.motorbikes); let u = if all[kind].heavy || a + b <= 0.0 { 1.0 } else { w.r.f() * (a + b).max(1.0) };
            let kind = if u < a + b { let two: Vec<usize> = (0..all.len()).filter(|i| { let k = &all[*i]; if u < a { k.pedal() } else { k.motor == 2 || k.motor == 1 && street } }).collect(); if two.is_empty() { kind } else { two[w.r.below(two.len())] } } else { kind }; let k = self.cast.cars[kind]; if k.heavy && self.path(path).width < 2.9 { continue }
            // Nobody may be about to arrive from the paths before, or stand just beyond the end.
            let room = tight + 0.5 * k.l; let here = self.path(path); if s < room && here.prev.iter().any(|q| { let l = self.path(*q).len; w.cars.iter().any(|c| c.path == *q && l - c.s + s < room) }) || w.cars.iter().any(|c| c.path == path && (c.s - s).abs() < 0.5 * (k.l + self.kind(c).l) + 4.0) || self.tight(w, path, s, kind) { continue } let next = self.choose(&mut w.r, path, k.heavy); let v = w.r.range(4.0, 9.0f64) * (here.limit / 15.0).max(1.0); if here.limit > 15.0 && w.cars.iter().any(|c| c.path == path && c.s < s && s - c.s < tight + 0.4 * c.v + (c.v - v).max(0.0).powi(2) / 4.0) { continue } let v = v.min((5.0 * (self.path(path).stop - s - 0.5 * k.l).max(0.0)).sqrt()).min(self.path(path).bend);
            let (v, will) = if k.pedal() { (v.min(5.0), Will { offset: self.kerb(path), change: false, ..Default::default() }) } else if k.motor > 0 { let o = w.r.range(-0.6, 0.6); (v, Will { offset: o, ..Default::default() }) } else { (v, Will::default()) };
            return Some(Car { path, next, prev: NONE, s, v, kind: kind as u8, seed: w.r.next() as u32, brisk: w.r.range(0.72, 1.05), acc: 0.0, go: false, halted: false, wait: 0.0, still: 0.0, side: will.offset, swap: None, ask: None, rest: w.time + w.r.range(1.0, 6.0), will, luck: [1.0; 4], pinned: false, free: None, wreck: false, grounded: false, hidden: false, route: vec![], show: 0, drift: None, tip: 0.0, roll: Default::default(), alone: false, veer: 0.0, sway: Default::default(), dents: Default::default() })
        }
        None
    }
    fn spawn_ped(&self, w: &mut World, lo: f64, hi: f64) -> Option<Ped> {
        for _ in 0..90 { let (x, y) = (w.ego.x, w.ego.y); let Some((walk, s)) = self.somewhere(&mut w.r, &self.net.strolls, x, y, hi) else { continue }; let q = self.net.walks[walk as usize].at(s, true); let d = self.near(w, q[0], q[1]); if d < lo || d > hi { continue }
            let r = &mut w.r; let on = r.f() < 0.5; return Some(Ped { walk, on, s: if on { s } else { self.net.walks[walk as usize].len - s }, v: 0.0, pace: r.range(1.15, 1.6), walked: r.range(0.0, 9.0), who: self.anybody(r) as u8, wait: None, free: None, fall: None, look: None, pinned: false, hidden: false }) }
        None
    }
    /// One in six people in the street is a child.
    fn anybody(&self, r: &mut Rng) -> usize { let (a, n) = (self.cast.adults, self.cast.people.len()); let k = r.below(a * 2 + (n - a)); if k < 2 * a { k % a } else { k - a } }
    /// x, y, z, heading.
    fn ped_at(&self, p: &Ped) -> [f64; 4] { if let Some(f) = &p.free { let l = (f.to[0] - f.from[0]).hypot(f.to[1] - f.from[1]); let t = if l > 0.0 { (p.s / l).min(1.0) } else { 0.0 }; let m = |k: usize| f.from[k] + (f.to[k] - f.from[k]) * t; let (x, y) = (m(0), m(1)); return [x, y, if l > 0.0 { self.net.floor(x, y, m(2)).map_or(m(2), |g| g.0) } else { f.from[2] }, f.yaw] } let mut q = self.net.walks[p.walk as usize].at(p.s, p.on); if let Some((c, on)) = p.wait { let k = &self.net.walks[c as usize]; q[3] = k.at(0.0, on)[3] } q }
    pub fn ego_obb(&self, w: &World) -> Obb { let k = self.cast.cars[0]; Obb { x: w.ego.x, y: w.ego.y, z: w.ego.z, yaw: w.ego.yaw, hx: k.l * 0.5, hy: k.w * 0.5 } }
    #[cfg(test)] fn on_map(&self, c: &Car) -> [f64; 2] { let o = self.car_obb(c); [o.x - self.net.origin[0], o.y - self.net.origin[1]] }
    fn car_obb(&self, c: &Car) -> Obb { let (k, p) = (self.kind(c), self.car_pose(c)); Obb { x: p.x, y: p.y, z: p.z, yaw: p.yaw, hx: k.l * 0.5, hy: k.w * 0.5 } }

    fn reset(&self, w: &mut World, seed: u64, cars: usize, peds: usize) {
        *w = World { seed, r: Rng::new(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x5EED), ..World::blank() };
        w.time = w.r.range(0.0, 72.0).floor(); let places = &self.net.places; let far = if self.net.open { places.iter().flatten().map(|p| self.path(p.0).ahead - p.1).fold(0.0, f64::max).min(500.0) * 0.6 } else { 0.0 };
        let (path, s) = loop { let v = &places[w.r.below(places.len())]; if !v.is_empty() { let p = v[w.r.below(v.len())]; if self.path(p.0).ahead - p.1 >= far { break p } } };
        (w.ego.s, w.ego.prev) = (s, NONE); w.ego.plan.push_back(path); self.extend(w); let p = self.path(path).pose(s); (w.ego.x, w.ego.y, w.ego.yaw, w.ego.v, w.ego.brisk) = (p.x, p.y, p.yaw, 6f64.min(self.path(path).bend), 0.85); self.settle(w, true);
        let hi = self.reach(); for _ in 0..cars { let c = self.spawn_car(w, 14.0, hi, 13.0).or_else(|| self.spawn_car(w, 14.0, hi, 8.5)); if let Some(c) = c { w.cars.push(c) } }
        w.room = peds; for _ in 0..peds { if let Some(p) = self.spawn_ped(w, 0.0, hi.min(180.0)) { w.peds.push(p) } }
        self.sort(w);
    }
    fn extend(&self, w: &mut World) { while w.ego.plan.len() < 8 { let k = self.choose(&mut w.r, *w.ego.plan.back().unwrap(), false); if k == NONE { break } w.ego.plan.push_back(k) } }
    /// Keeps the ego's numbers small and puts it on the ground. `lane`: it is on its path.
    fn settle(&self, w: &mut World, lane: bool) {
        let g = &mut w.ego; let raised = tumble::offset(&self.cast.cars[0], g.roll.a); if raised != [0.0; 2] { let (sn, c) = g.yaw.sin_cos(); (g.x, g.y, g.z) = (g.x + sn * raised[0], g.y - c * raised[0], g.z - raised[1]); let a = std::mem::take(&mut g.roll.a); self.settle(w, lane); let g = &mut w.ego; g.roll.a = a; (g.x, g.y, g.z) = ((g.x - sn * raised[0]).rem_euclid(self.size), (g.y + c * raised[0]).rem_euclid(self.size), g.z + raised[1]); return }
        (g.x, g.y) = (g.x.rem_euclid(self.size), g.y.rem_euclid(self.size)); g.yaw -= (g.yaw / TAU).round() * TAU;
        let p = if lane { self.placed(g.plan[0], g.s, 0.0, &g.swap) } else { self.path(g.plan[0]).pose(g.s) }; let (sn, c) = g.yaw.sin_cos(); if lane && g.slip.0.hypot(g.slip.1) < 0.05 { (g.z, g.slope, g.bank, g.sway.twist) = (p.z, p.slope, p.bank, 0.0); return }
        // The plane of the lane, corrected by the ground under the four wheels.
        let (dx, dy) = (wrap(g.x - p.x, self.size), wrap(g.y - p.y, self.size)); let (ps, pc) = p.yaw.sin_cos(); let plane = |x: f64, y: f64| p.z + (x * pc + y * ps) * p.slope + (y * pc - x * ps) * p.bank; let _ = (sn, c);
        let near = dx.hypot(dy) < 15.0; let z = g.z; let ground = |x: f64, y: f64| self.net.stand(g.x + x, g.y + y, z).filter(|q| (q - z).abs() < 1.5).unwrap_or_else(|| if near { plane(dx + x, dy + y) } else { z });
        let s = body::stand(g.yaw, &self.cast.cars[0], &ground); (g.z, g.slope, g.bank, g.sway.twist) = (s[0], s[1], s[2], s[3])
    }
    /// Sorts the cars along their paths and lists who can touch a junction.
    fn sort(&self, w: &mut World) {
        w.order.clear(); w.hold.clear(); for (i, c) in w.cars.iter().enumerate() { if c.free.is_some() || c.hidden { continue } let i = i as u16; w.order.push((c.path, c.s, i)); if let Some(q) = c.swap.filter(|q| q.in_old_lane()) { w.order.push((q.from, q.s, i)) } let p = self.path(c.path); if p.junction.is_some() { w.hold.push((c.path, c.s, i)); if c.s < BEYOND && c.prev != NONE { let b = self.path(c.prev); let past = b.len + c.s; if b.junction.is_none() && past < BEYOND { for k in &b.prev { if self.path(*k).junction.is_some() { w.hold.push((*k, self.path(*k).len + past, i)) } } } } } else { if c.go { w.hold.push((c.next, c.s - p.len, i)) } if c.s < BEYOND && c.prev != NONE && self.path(c.prev).junction.is_some() { w.hold.push((c.prev, self.path(c.prev).len + c.s, i)) } } }
        w.order.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)))
    }
    fn on_path<'a>(&self, w: &'a World, path: u32) -> &'a [(u32, f64, u16)] { let a = w.order.partition_point(|o| o.0 < path); let n = w.order[a..].partition_point(|o| o.0 == path); &w.order[a..a + n] }
    /// First car on `path` beyond s: (its tail, speed, car).
    fn ahead(&self, w: &World, path: u32, s: f64, me: u16) -> Option<(f64, f64, u16)> { self.on_path(w, path).iter().find(|o| o.2 != me && o.1 >= s).map(|o| { let c = &w.cars[o.2 as usize]; (o.1 - 0.5 * self.kind(c).l, c.v, o.2) }) }
    /// Will someone on crossing `c` be in the lane that crosses it at `u` between `t0` and `t1` seconds from now?
    fn walker(&self, w: &World, c: u32, u: f64, t0: f64, t1: f64) -> bool { w.on_road.iter().any(|p| p.0 == c && { let d = (u - p.1) * p.2; d > -1.9 && (d - 1.9) / p.3 < t1 + 0.6 && (d + 1.9) / p.3 > t0 - 1.5 }) }

    /// Grants the right to enter junctions, one car at a time: whoever has waited longest first.
    fn grant(&self, w: &mut World, dt: f64) {
        let mut ask: Vec<(f64, u16)> = vec![];
        for i in 0..w.cars.len() { let c = &w.cars[i]; if c.free.is_some() || c.hidden || c.next == NONE || self.path(c.next).junction.is_none() || self.path(c.path).junction.is_some() { continue } let p = self.path(c.path); let gap = p.stop - c.s - 0.5 * self.kind(c).l; let can_stop = gap > c.v * c.v / 6.4;
            if c.go { if can_stop && gap > 0.0 && !c.ignores(0) && self.light(w, c.next).is_some_and(|l| l != 0) { w.cars[i].go = false; let i = i as u16; let k = w.cars[i as usize].next; w.hold.retain(|h| h.2 != i || h.0 != k) } continue }
            if gap > c.v * c.v / 5.2 + 6.0 || self.ahead(w, c.path, c.s, i as u16).is_some_and(|a| !w.cars[a.2 as usize].go) { continue } let red = self.light(w, c.next) == Some(2); let c = &mut w.cars[i]; if gap < 2.5 && c.v < 0.4 { c.halted = true; if !red { c.wait += dt } } ask.push((c.wait, i as u16)) }
        ask.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))); for (_, i) in ask { if self.refusal(w, i).is_none() { let c = &mut w.cars[i as usize]; c.go = true; let (k, s) = (c.next, c.s); let len = self.path(c.path).len; w.hold.push((k, s - len, i)) } }
    }
    fn refusal(&self, w: &World, me: u16) -> Option<&'static str> {
        let c = &w.cars[me as usize]; let (k, p, q) = (self.kind(c), self.path(c.path), self.path(c.next)); let gap = p.stop - c.s - 0.5 * k.l; let can_stop = gap > c.v * c.v / 6.4; let to_way = p.len - c.s;
        match self.light(w, c.next) { _ if c.ignores(0) => {} Some(2) => return Some("red"), Some(1) if can_stop && !(q.turn == 3 && c.wait > 6.0) => return Some("yellow"), _ => {} }
        if q.rule == Rule::Stop && q.light.is_none() && !c.halted && !c.ignores(1) { return Some("must stop first") }
        // Room behind the junction, also for those who were let in before.
        let out = q.next.first().copied().unwrap_or(NONE); if out != NONE { let mut need = k.l + 1.5; for x in &self.path(out).crossings { if x.0 < 8.0 { need = need.max(x.0 + 2.5 + k.l) } } for h in &w.hold { let o = &w.cars[h.2 as usize]; if h.2 != me && h.1 < self.path(h.0).len && self.path(h.0).next.first() == Some(&out) { need += self.kind(o).l + 2.0 } } if self.ahead(w, out, -1.0, me).is_some_and(|a| a.0 < need && a.1 < 3.0) { return Some("no room behind") } }
        // Seconds until I have left a point `x` metres into the way.
        let cap = q.bend.min(q.limit).max(3.0); let clear = |x: f64| pass((to_way + x).max(0.0), c.v, cap); let over = |x: f64| clear(x + 2.3 + 0.5 * k.l); let yields = |o: &Path| { let mine = q.rule != Rule::Free; let theirs = o.rule != Rule::Free; if mine != theirs { return mine && !theirs } q.turn == 3 && o.turn != 3 && (o.pose(0.0).yaw - q.pose(0.0).yaw).cos() < -0.5 };
        // A tight bend right behind the junction, with no room beside somebody who comes the other way: nobody can wait for them in the junction.
        if out != NONE && !c.ignores(2) { for x in &self.path(out).narrows { for (_, s, o) in self.on_path(w, x.other) { let a = &w.cars[*o as usize]; let z = x.zone[k.heavy as usize * 2 + self.kind(a).heavy as usize].map(|v| v as f64); if *o == me || a.stands() || z[0] > z[1] || z[0] > 8.0 + k.l || *s > z[3] { continue }
            if *s >= z[2] || c.wait < 15.0 && a.v > 0.3 && (z[2] - s) / a.v < clear(q.len + z[1]) + 1.0 { return Some("narrow bend behind") } } } }
        if !c.ignores(2) { for x in &q.conflicts { let o = self.path(x.other); let zone = |c: &Car| x.zone[k.heavy as usize * 2 + self.kind(c).heavy as usize]; let mine = |z: &[f32; 4]| z[0] <= z[1];
            for h in &w.hold { if h.0 == x.other && h.2 != me { let z = zone(&w.cars[h.2 as usize]); if mine(&z) && h.1 < z[3] as f64 { return Some("taken") } } }
            let state = self.light(w, x.other); if state == Some(2) { continue }
            // Whoever has waited very long gets a turn. Not without end, in case it is not we who hold it up.
            for from in &o.prev { if self.on_path(w, *from).iter().any(|a| { let a = &w.cars[a.2 as usize]; a.next == x.other && !a.go && a.wait > c.wait && due(a) }) { return Some("someone waited longer") } }
            if due(c) || !yields(o) || c.ignores(1) { continue }
            for from in &o.prev { let fp = self.path(*from); let coming = |a: &Car, d: f64| -> bool { let z = zone(a); if !mine(&z) { return false } if state == Some(1) && fp.stop - a.s > a.v * a.v / 6.4 && d < fp.len { return false } if a.v < 0.3 && a.wait > 2.0 && c.wait > 4.0 { return false } (d + z[2] as f64) / a.v.max(3.0) < clear(z[1] as f64) + 1.0 };
                for a in self.on_path(w, *from) { let a = &w.cars[a.2 as usize]; if a.next == x.other && coming(a, fp.len - a.s) { return Some("priority") } }
                if fp.len < 70.0 { for before in &fp.prev { for a in self.on_path(w, *before) { let a = &w.cars[a.2 as usize]; if coming(a, fp.len + self.path(*before).len - a.s) { return Some("priority") } } } } } } }
        // People on the crossings I would drive over.
        if !c.ignores(3) { for (s, x, u) in &p.crossings { if *s > p.stop && self.walker(w, *x, *u, 0.0, over(s - p.len)) { return Some("people before") } }
        if out != NONE { for (s, x, u) in self.path(out).crossings.iter().take_while(|x| x.0 < 8.0) { if self.walker(w, *x, *u, clear(q.len + s) - 2.0, clear(q.len + s) + 0.6) { return Some("people behind") } } } for (s, x, u) in &q.crossings { if self.walker(w, *x, *u, clear(*s) - 2.0, over(*s)) { return Some("people inside") } } }
        if !c.ignores(2) { for (g, v) in &w.loose { let (sn, cs) = g.yaw.sin_cos(); let j = &self.net.junctions[q.junction.unwrap() as usize]; if wrap(j.x - g.x, self.size).hypot(wrap(j.y - g.y, self.size)) < j.r + 25.0 { let mut s = 0.0; while s <= q.len { let e = q.pose(s); if (e.yaw - g.yaw).cos() < 0.8 && (e.z - g.z).abs() < 3.0 { for t in [0.0, 1.0, 2.0, 3.0] { let (dx, dy) = (wrap(g.x + cs * v * t - e.x, self.size), wrap(g.y + sn * v * t - e.y, self.size)); if dx * dx + dy * dy < 11.0 { return Some("ego") } } } s += 1.5 } } } }
        None
    }

    /// Acceleration of a lane-following driver. `plan`: paths after the current one, for the ego.
    fn drive(&self, w: &World, me: u16, plan: Option<&VecDeque<u32>>) -> f64 {
        let c = &w.cars[me as usize]; if c.hidden { return 0.0 } if c.wreck { return if c.v > 0.0 { -8.0 } else { 0.0 } } let cap = c.will.cap; if c.v > cap + 0.2 || cap <= 0.0 { return if c.v > 0.0 { -c.will.brake } else { 0.0 } } let (k, s, v) = (self.kind(c), c.s, c.v); let half = 0.5 * k.l; let amax = AMAX[k.heavy as usize]; let here = self.path(c.path); let mut acc: f64 = 9.0; let mut v0 = self.brisk(c, here.limit).min(here.bend).min(cap).max(1.0);
        let idm = |gap: f64, dv: f64, s0: f64, v0: f64| follow(c, k.heavy, gap, dv, s0, v0); let blind = c.ignores(2);
        let (mut cur, mut from, mut off) = (c.path, s, 0.0); let far = 60f64.max(v * v / 4.0 + 15.0); let mut lead: Option<(f64, f64, bool)> = None; let mut walk: [Option<(f64, u32, f64)>; 6] = [None; 6]; let mut nw = 0;
        for hop in 0..8 {
            let p = self.path(cur); for x in &p.crossings { let gap = off + x.0 - 2.3 - s - half; if gap > -0.6 && gap < far && nw < 6 { walk[nw] = Some((gap, x.1, x.2)); nw += 1 } }
            let mut see = |tail: f64, lv: f64, o: u16| if !blind && lead.is_none_or(|l| off + tail < l.0) { lead = Some((off + tail, lv, w.cars[o as usize].stands())) };
            if let Some(a) = self.ahead(w, cur, from, me) { see(a.0, a.1, a.2) }
            if hop == 0 { if let Some(q) = &c.swap { if let Some(a) = self.ahead(w, q.from, q.s, me) { let gap = a.0 - q.s - half; let need = self.apart(q, me, a.2, w); if need > 0.0 && gap < need + 0.3 { see(s + half + gap, a.1, a.2) } } } } // still in reach of the car ahead in the old lane
            for (t, together) in &p.twins { if from < *together { if let Some(a) = self.ahead(w, *t, from, me) { if a.0 < *together { see(a.0, a.1, a.2) } } if let Some(n) = self.path(*t).next.first() { if let Some(a) = self.ahead(w, *n, -1.0, me) { let tail = self.path(*t).len + a.0; if tail < *together { see(tail, a.1, a.2) } } } } } // they left the same lane and are not clear of ours yet
            if hop > 0 && p.junction.is_none() && p.prev.len() > 1 && self.path(p.prev[0]).junction.is_none() { let mine = off - s; for q in &p.prev { let len = self.path(*q).len; for o in self.on_path(w, *q) { let d = len - o.1; let ours = o.2 == me || *q == c.path; if !ours && d < 40.0 && (d, o.2) < (mine, me) { let q = &w.cars[o.2 as usize]; see(-d - 0.5 * self.kind(q).l, q.v, o.2) } } } } // lanes that merge
            if !blind && !p.narrows.is_empty() { if let Some(g) = self.squeeze(w, me, cur, off, v0) { acc = acc.min(if g > 0.0 || v < 0.1 { idm(g.max(0.05), v, 0.3, v0) } else { -6.0 }) } }
            off += p.len; if off - s > far { break }
            let nx = match plan { Some(p) => p.get(hop + 1).copied().unwrap_or(NONE), None => if hop == 0 { c.next } else { p.next.first().copied().unwrap_or(NONE) } }; if nx == NONE { break }
            let q = self.path(nx); let mut b = q.bend.min(self.brisk(c, q.limit)).min(cap).max(1.0);
            // A short piece of road before the next junction: arrive slowly enough to stop on it, firmly if the light is green, since the way may still be taken.
            if q.junction.is_none() && q.stop < 25.0 && q.next.iter().any(|w| self.path(*w).junction.is_some()) { let green = q.next.iter().all(|k| { let l = self.light(w, *k); l == Some(0) || l.is_some() && c.ignores(0) }); b = b.min((if green { 10.0 } else { 5.2 } * (q.stop - half).max(0.0)).sqrt().max(3.0)) }
            if b < v0 { v0 = v0.min((b * b + 3.2 * (off - s).max(0.0)).sqrt()) }
            if hop == 0 && q.junction.is_some() && p.junction.is_none() && !c.go { for t in q.twins.iter().map(|t| t.0).chain([nx]) { if let Some(a) = self.ahead(w, t, -1.0, me) { if !blind && a.0 < 1.0 && lead.is_none_or(|l| off + a.0 < l.0) { lead = Some((off + a.0, a.1, false)) } } } break } // the line, or the tail of someone who stands on it
            (cur, from) = (nx, -1.0);
        }
        if let Some((tail, lv, stands)) = lead { acc = acc.min(idm(tail - s - half, v - lv, if stands && !here.beside.is_empty() { 9.0 } else { c.will.room }, v0)) }
        // Lets in a car whose lane ends, if that takes no hard braking; and stops where the own lane ends.
        for (i, o) in w.cars.iter().enumerate() { if let Some(a) = o.ask.filter(|a| a.must && a.to == c.path && i != me as usize && o.free.is_none()) { if let Some(b) = self.path(o.path).beside.iter().find(|b| b.other == a.to && o.s >= b.from && o.s <= b.to) { let tail = b.at[0] + (o.s - b.from) / (b.to - b.from).max(1e-6) * (b.at[1] - b.at[0]) - 0.5 * self.kind(o).l; if tail > s && lead.is_none_or(|l| tail < l.0) { let x = idm(tail - s - half, v - o.v, 2.0, v0); if x > -1.6 { acc = acc.min(x) } } } } }
        if here.ends && c.next == NONE { let to = here.beside.iter().map(|b| { let o = self.path(b.other); if o.next.iter().any(|n| self.path(*n).junction.is_some()) { b.to.min(b.from + (o.stop - half - 1.5 - b.at[0]) * (b.to - b.from) / (b.at[1] - b.at[0]).max(1e-6)) } else { b.to } }).fold(0.0, f64::max); // there must be room for the change before the line of the other lane
            acc = acc.min(idm(to - shortest(k.heavy) - 2.0 - s, v, 0.8, v0)) }
        let halt = |gap: f64| idm(gap, v, 0.8, v0);
        if !c.go && here.junction.is_none() && c.next != NONE && self.path(c.next).junction.is_some() { let q = self.path(c.next); let gap = here.stop - s - half; let calm = match self.light(w, c.next) { Some(0) => q.rule != Rule::Stop, None => q.rule != Rule::Stop || c.ignores(1), _ => c.ignores(0) }; let near = if calm { v * v / 5.2 + 6.0 } else { 60.0 }; if gap < near { acc = acc.min(if gap > -1.5 { halt(gap) } else { -8.0 }) } }
        for (gap, x, u) in walk.iter().flatten().filter(|_| !c.ignores(3)) { if self.walker(w, *x, *u, gap.max(0.0) / v.max(2.5), pass(gap.max(0.0) + 4.6 + k.l, v, v0)) || lead.is_some_and(|l| l.1 < 2.0 && l.0 - s - half - gap < k.l + 4.3) { acc = acc.min(halt(*gap)) } } // someone crosses, or I would come to stand on the crossing
        if !w.loose.is_empty() { let p = self.car_pose(c); for (o, ov) in &w.loose { // whoever moves outside the lanes, along the path ahead
            let person = o.hx < 0.5; if c.ignores(if person { 3 } else { 2 }) || wrap(p.x - o.x, self.size).hypot(wrap(p.y - o.y, self.size)) > 45.0 { continue } let o = Obb { hx: o.hx + 0.2, hy: o.hy + 1.15, ..*o }; let (sn, cs) = o.yaw.sin_cos(); let o = if o.hx < 1.2 && (person || *ov < 0.1) { Obb { hx: o.hx + 1.1, ..o } } else { o }; // who stands or lies may be turned any way: room on every side
            let mut q = half; while q < half + 6.0 + v * v / 4.0 { let at = s + q; let p = if at < here.len || c.next == NONE { let ahead = c.swap.map(|w| Swap { at: (w.at + q).min(w.len), ..w }); self.placed(c.path, at, c.side, &ahead) } else { let nx = self.path(c.next); nx.pose((at - here.len).min(nx.len)) }; let (dx, dy) = (wrap(p.x - o.x, self.size), wrap(p.y - o.y, self.size));
                if (p.z - o.z).abs() < 3.0 && (dx * cs + dy * sn).abs() < o.hx && (dy * cs - dx * sn).abs() < o.hy { let along = if person { 0.0 } else { (p.yaw - o.yaw).cos() }; let stands = !person && *ov < 0.1 && !here.beside.is_empty() && w.steps > 0; acc = acc.min(idm(q - half - 0.4, v - ov * along, if stands { 7.0 } else { 1.8 }, v0)); break } q += 0.8 } } }
        if acc > 8.0 { acc = amax * (1.0 - (v / v0).powi(4)) } acc.clamp(-8.0, amax)
    }
    /// May someone step onto crossing `x`? The light must be red for long enough, and whoever comes must be able to stop.
    fn may_cross(&self, w: &World, x: u32, pace: f64) -> bool {
        let q = &self.net.crossings[x as usize]; let len = self.net.walks[q.walk as usize].len; let t = (len - 2.0 * q.kerb) / pace; if let Some((j, f)) = q.light { if self.signal(w, j, f) != 2 || self.until_green(w, j, f) < 0.85 * t + 1.0 { return false } }
        let safe = |d: f64, a: &Car| { let gap = d - 2.3 - 0.5 * self.kind(a).l; if d < -0.5 * self.kind(a).l - 1.6 { return true } gap > a.v * a.v / 5.0 + 1.0 || gap > 0.0 && a.v < 0.5 };
        for (path, s, _) in &q.hits { for o in self.on_path(w, *path) { if !safe(s - o.1, &w.cars[o.2 as usize]) { return false } } let p = self.path(*path); for k in &p.prev { let b = self.path(*k); for o in self.on_path(w, *k) { let a = &w.cars[o.2 as usize]; if a.next == *path && (p.junction.is_none() || a.go) && !safe(b.len - o.1 + s, a) { return false } } if b.len < 20.0 { for k2 in &b.prev { for o in self.on_path(w, *k2) { let a = &w.cars[o.2 as usize]; if a.next == *k && a.go && !safe(self.path(*k2).len - o.1 + b.len + s, a) { return false } } } } } }
        for (g, v) in w.loose.iter().filter(|g| g.0.hx > 0.5) { let c = self.net.walks[q.walk as usize].at(0.5 * len, true); let (dx, dy) = (wrap(c[0] - g.x, self.size), wrap(c[1] - g.y, self.size)); let (sn, cs) = g.yaw.sin_cos(); let (d, l) = (dx * cs + dy * sn, dy * cs - dx * sn); if l.abs() < 0.5 * len && d > -4.0 && d < v * v / 5.0 + 5.0 && (*v > 0.5 || d < 4.0) { return false } }
        true
    }

    fn step(&self, w: &mut World, dt: f64, action: Option<[f32; 2]>, tyres: bool) {
        w.flags = 0; w.steps += 1; w.time += dt; let k0 = self.cast.cars[0]; let manual = action.is_some(); let reach = self.reach();
        // On autopilot the ego is one of the lane drivers.
        if !manual { let g = &w.ego; let c = Car { path: g.plan[0], next: g.plan.get(1).copied().unwrap_or(NONE), prev: g.prev, s: g.s, v: g.v, kind: 0, seed: 0, brisk: g.brisk, acc: 0.0, go: g.go, halted: g.halted, wait: g.wait, still: 0.0, side: 0.0, swap: g.swap, ask: g.ask, rest: g.rest, will: g.will, luck: [0.5; 4], pinned: true, free: (g.crash.is_some() || g.dent).then(|| Pose { x: g.x, y: g.y, z: g.z, yaw: g.yaw, slope: g.slope, bank: g.bank }), wreck: g.crash.is_some() || g.dent, grounded: false, hidden: false, route: vec![], show: 0, drift: None, tip: 0.0, roll: g.roll, alone: false, veer: 0.0, sway: g.sway, dents: Default::default() }; w.cars.push(c); if w.ego.routed { w.cars.last_mut().unwrap().will.change = false } }
        w.loose.clear(); if manual { let o = self.ego_obb(w); w.loose.push((o, w.ego.v)) } for i in 0..w.cars.len() { if w.cars[i].free.is_some() && !w.cars[i].hidden { let o = self.car_obb(&w.cars[i]); w.loose.push((o, w.cars[i].v)) } } for p in &w.peds { if p.free.is_some() && !p.hidden { let (q, e) = self.body(p); let down = p.fall.is_some(); w.loose.push((Obb { x: q[0], y: q[1], z: q[2], yaw: q[3], hx: if down { 0.5 * e[0] } else { 0.3 }, hy: if down { 0.5 * e[1] } else { 0.3 } }, if down { 0.0 } else { p.v })) } }
        self.sort(w);
        // Pedestrians.
        w.on_road.clear(); let mut peds = std::mem::take(&mut w.peds);
        for p in &mut peds {
            if p.hidden { continue } if p.fall.is_some() { self.tumble(w, p, dt); continue } if let Some(f) = &p.free { let l = (f.to[0] - f.from[0]).hypot(f.to[1] - f.from[1]); let d = (p.pace * dt).min((l - p.s).max(0.0)); p.v = if l > 0.0 { d / dt } else { p.pace }; p.s += d; p.walked += if l > 0.0 { d } else { p.pace * dt }; continue }
            if let Some((k, on)) = p.wait { p.v = 0.0; let x = self.net.walks[k as usize].crossing.unwrap(); if self.may_cross(w, x, p.pace) { (p.walk, p.on, p.s, p.wait) = (k, on, 0.0, None) } }
            if p.wait.is_none() { p.v = p.pace; let step = p.v * dt; p.s += step; p.walked += step; let k = &self.net.walks[p.walk as usize];
                if p.s >= k.len { let node = k.ends[p.on as usize]; let ways = &self.net.nodes[node as usize]; let (was, crossed) = (p.walk, k.crossing.is_some()); let cross = |k: u32| self.net.walks[k as usize].crossing.is_some(); let list = |c: bool| ways.iter().filter(move |x| x.0 != was && cross(x.0) == c).copied(); let count = list(true).count();
                    if !crossed && count > 0 && w.r.f() < 0.45 { p.s = k.len; p.v = 0.0; p.wait = list(true).nth(w.r.below(count)) } else { let n = list(false).count(); let (k, on) = if n > 0 { list(false).nth(w.r.below(n)).unwrap() } else { (p.walk, !p.on) }; (p.walk, p.on, p.s) = (k, on, 0.0) } } }
            let k = &self.net.walks[p.walk as usize]; if let Some(x) = k.crossing { let kerb = self.net.crossings[x as usize].kerb; if p.s > kerb - 1.6 && p.s < k.len - kerb + 0.4 { let (u, d) = if p.on { (p.s, 1.0) } else { (k.len - p.s, -1.0) }; w.on_road.push((x, u, d, p.pace)) } }
        }
        w.peds = peds; for i in 0..w.peds.len() { if w.peds[i].pinned || w.peds[i].hidden { continue } let q = self.ped_at(&w.peds[i]); if self.near(w, q[0], q[1]) > reach.min(190.0) + 12.0 { if let Some(p) = self.spawn_ped(w, 90.0, reach.min(190.0)) { w.peds[i] = p } } }
        // Lane drivers.
        self.lanes(w, dt); let n = w.cars.len(); if !manual { let c = &w.cars[n - 1]; if c.path != w.ego.plan[0] { let (path, s) = (c.path, c.s); let g = &mut w.ego; g.plan.clear(); g.plan.push_back(path); (g.s, g.prev) = (s, NONE); self.extend(w); w.cars[n - 1].next = w.ego.plan.get(1).copied().unwrap_or(NONE) } }
        self.grant(w, dt);
        for i in 0..n { let a = self.drive(w, i as u16, if !manual && i == n - 1 { Some(&w.ego.plan) } else { None }); w.cars[i].acc = a }
        let last = if manual { None } else { let c = w.cars.pop().unwrap(); (w.ego.go, w.ego.halted, w.ego.wait, w.ego.swap, w.ego.ask, w.ego.rest) = (c.go, c.halted, c.wait, c.swap, c.ask, c.rest); w.order.retain(|o| (o.2 as usize) < n - 1); w.hold.retain(|o| (o.2 as usize) < n - 1); Some(c.acc) };
        let mut cars = std::mem::take(&mut w.cars);
        for c in &mut cars { if c.hidden { continue } if c.drift.is_some() { self.drift(w, c, dt); continue } let v = (c.v + c.acc * dt).max(0.0); let d = 0.5 * (c.v + v) * dt; if let Some(p) = &mut c.free { p.x += d * p.yaw.cos(); p.y += d * p.yaw.sin(); p.z += d * p.slope; if c.grounded && d > 0.0 { self.put_down(c) } continue } c.s += d; c.v = v; c.still = if v < 0.1 { c.still + dt } else { 0.0 }; on(&mut c.swap, d); if c.will.ignore[2] > 0.0 || c.kind as usize >= self.cast.shapes.len() - self.cast.riders.len() || c.veer != 0.0 { let to = ((c.will.offset - c.side) * 0.2).clamp(-0.28, 0.28); c.veer += (to - c.veer).clamp(-0.06 * d, 0.06 * d); if c.veer.abs() < 1e-4 && to.abs() < 1e-4 { c.veer = 0.0 } c.side += c.veer * d } else { c.side += (c.will.offset - c.side).clamp(-0.08 * d, 0.08 * d) } let len = self.path(c.path).len; if c.s >= len { if c.next == NONE { (c.s, c.v) = (len, 0.0); continue } c.s -= len; (c.prev, c.path) = (c.path, c.next); c.next = match c.route.pop() { Some(k) if self.path(c.path).next.contains(&k) => k, _ => { c.route.clear(); self.choose(&mut w.r, c.path, self.kind(c).heavy) } }; (c.go, c.halted, c.wait) = (false, false, 0.0); if !self.path(c.path).beside.iter().any(|b| c.ask.is_some_and(|a| a.to == b.other)) { c.ask = None } if c.will.ignore != [0.0; 4] { c.luck = std::array::from_fn(|_| w.r.f()) } } }
        w.cars = cars; self.crashes(w, dt); self.spills(w, dt); for i in 0..w.cars.len() { let c = &w.cars[i]; if c.pinned || c.hidden { continue } let p = self.path(c.path).pose(c.s); let gone = c.next == NONE && !self.path(c.path).ends && c.s + 0.5 * self.kind(c).l > self.path(c.path).len - 0.5; let far = self.near(w, p.x, p.y); let front = wrap(p.x - w.ego.x, self.size) * w.ego.yaw.cos() + wrap(p.y - w.ego.y, self.size) * w.ego.yaw.sin() > 0.0;
            let jam = c.still > 75.0 && c.free.is_none() && far > if front { (225.0 - c.still).max(40.0) } else { 40.0 }; // a jam that does not dissolve: this car goes on elsewhere, out of sight as long as possible
            if gone || jam || far > reach + 15.0 { let new = self.spawn_car(w, (reach * 0.6).min(180.0), reach, 14.0).or_else(|| if gone { self.spawn_car(w, 40.0, reach, 14.0) } else { None }); if let Some(c) = new { w.cars[i] = c } } }
        // Ego.
        let (p0, s0, next0) = (w.ego.plan[0], w.ego.s, w.ego.plan.get(1).copied().unwrap_or(NONE)); let front0 = s0 + 0.5 * k0.l;
        if manual && w.ego.crash.is_none() && w.ego.roll.a == 0.0 { w.ego.dent = false } let crashed = w.ego.crash.is_some() || w.ego.dent;
        if crashed { if w.ego.crash.is_some() { self.skid(w, dt) } else { (w.ego.v, w.ego.vy, w.ego.spin, w.ego.acc) = (0.0, 0.0, 0.0, 0.0) } self.settle(w, false); let o = self.ego_obb(w); w.flags |= self.touch(w, &o) & HIT_PERSON; w.flags |= self.bump(w, true, dt); self.follow_route(w)
        } else if let Some(acc) = last {
            let g = &mut w.ego; g.gear = Default::default(); let v = (g.v + acc * dt).max(0.0); let d = 0.5 * (g.v + v) * dt; g.s += d; on(&mut g.swap, d); (g.v, g.acc) = (v, acc); g.slip = (g.slip.0 * 0.92, g.slip.1 * 0.92, g.slip.2 * 0.9);
            let len = self.path(g.plan[0]).len; if g.s >= len { if g.plan.len() > 1 { g.s -= len; g.prev = g.plan.pop_front().unwrap(); (g.go, g.halted, g.wait) = (false, false, 0.0); self.extend(w) } } if g_ends(&w.ego, self) { let len = self.path(w.ego.plan[0]).len; let g = &mut w.ego; (g.s, g.v) = (g.s.min((len - 3.0).max(0.0)), 0.0) }
            let g = &mut w.ego; let p = self.placed(g.plan[0], g.s, 0.0, &g.swap); let y0 = g.yaw; (g.x, g.y, g.yaw) = (p.x + g.slip.0, p.y + g.slip.1, p.yaw + g.slip.2); g.steer = (wrap(g.yaw - y0, TAU) / dt * 2.8 / g.v.max(1.0)).atan() / 0.61; g.lateral = g.swap.map_or(0.0, |s| s.side().0); g.progress = v * dt; (g.spin, g.vy) = (wrap(g.yaw - y0, TAU) / dt, 0.0);
        } else if let Some([a, st]) = action {
            let g = &mut w.ego; (g.go, g.halted, g.wait, g.swap, g.ask) = (false, false, 0.0, None, None); let (a, st) = (if a.is_finite() { a as f64 } else { 0.0 }.clamp(-1.0, 1.0), if st.is_finite() { st as f64 } else { 0.0 }.clamp(-1.0, 1.0));
            let hill = if g.v > 0.05 || a > 0.0 { 9.81 * g.slope } else { 0.0 }; let quick = if tyres { 1.4 } else { 3.0 }; g.steer += (st - g.steer).clamp(-quick * dt, quick * dt); if tyres { let turn = g.steer * 0.61; self.slide(w, a, turn, dt) } else { g.acc = if a >= 0.0 { a * 3.5 * (1.0 - g.v / 45.0) } else { a * 8.0 } - 0.05 - 0.0006 * g.v * g.v - hill; let v = (g.v + g.acc * dt).max(0.0); let vm = 0.5 * (g.v + v); g.v = v;
            let k = ((g.steer * 0.61).tan() / 2.8).clamp(-8.0 / (vm * vm).max(1.0), 8.0 / (vm * vm).max(1.0)); let rear = (g.x - 1.4 * g.yaw.cos(), g.y - 1.4 * g.yaw.sin()); let mid = g.yaw + 0.5 * vm * k * dt; g.yaw += vm * k * dt; (g.x, g.y) = (rear.0 + vm * dt * mid.cos() + 1.4 * g.yaw.cos(), rear.1 + vm * dt * mid.sin() + 1.4 * g.yaw.sin()); (g.vy, g.spin) = (1.4 * vm * k, vm * k) }
            self.settle(w, false); let o = self.ego_obb(w); w.flags |= self.touch(w, &o); w.flags |= self.bump(w, true, dt); self.follow_route(w)
        }
        self.settle(w, !manual && !crashed); let o = self.ego_obb(w); if !manual && !crashed { w.flags |= self.touch(w, &o); w.flags |= self.bump(w, false, dt) } self.knocks(w); self.swing(w, dt); let o = self.ego_obb(w);
        let (sn, c) = o.yaw.sin_cos(); let (wx, wy) = (o.hx - 0.75, o.hy - 0.1); for (a, b) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] { if !self.net.floor(o.x + c * a * wx - sn * b * wy, o.y + sn * a * wx + c * b * wy, o.z).is_some_and(|g| g.1) { w.flags |= OFF_ROAD } }
        if w.ego.plan.len() == 1 && w.ego.s > self.path(w.ego.plan[0]).len - 6.0 { w.flags |= TRIP_END }
        let p = self.path(p0); if next0 != NONE && p.junction.is_none() { let front = if w.ego.plan[0] == p0 { w.ego.s } else { p.len + w.ego.s } + 0.5 * k0.l; if front0 <= p.stop + 1.0 && front > p.stop + 1.0 && self.light(w, next0) == Some(2) { w.flags |= RED_LIGHT } }
        self.specks(w, dt);
    }
    /// Progress of an ego that is not on its lane along the planned route.
    fn follow_route(&self, w: &mut World) {
        let g = &mut w.ego; let mut s_old = g.s; let (mut s, mut lat) = self.path(g.plan[0]).project(g.x, g.y, self.size, Some(g.s)); let len = self.path(g.plan[0]).len; let mut done = 0.0; if s >= len && g.plan.len() > 1 { done = len; g.prev = g.plan.pop_front().unwrap(); (s, lat) = self.path(g.plan[0]).project(g.x, g.y, self.size, Some(s - len)); s_old -= len; done -= len }
        if !s.is_finite() || s.abs() > 1e4 { s = 0.0 } g.progress = done + s - s_old; if g.progress.abs() > 5.0 { g.progress = 0.0 } g.s = s; g.lateral = lat; if lat.abs() > 8.0 { w.flags |= OFF_ROUTE } self.extend(w);
        let g = &mut w.ego; let p = self.path(g.plan[0]).pose(g.s); g.slip = (wrap(g.x - p.x, self.size), wrap(g.y - p.y, self.size), wrap(g.yaw - p.yaw, TAU));
    }
    fn touch(&self, w: &World, o: &Obb) -> u32 {
        let mut f = if w.peds.iter().any(|p| self.touches(o, p)) { HIT_PERSON } else { 0 };
        let shape = dents::outline(&w.ego.dents, &self.cast.shapes[0]); if self.tiles[tile(o.x, o.y, self.side)].iter().any(|(b, k)| body::meets((o, &shape), (b, &self.solid(b, *k)), self.size)) { f |= HIT_STATIC } f
    }
}
impl Town { fn ego_lamps(&self, w: &World) -> u32 { let g = &w.ego; let c = Car { path: g.plan[0], next: g.plan.get(1).copied().unwrap_or(NONE), s: g.s, v: g.v, acc: g.acc, swap: g.swap, ask: g.ask, ..self.blank_car() }; self.lamps(&c) } }
/// Goes on `d` metres with a change of lane.
fn on(s: &mut Option<Swap>, d: f64) { if let Some(q) = s { q.at += d; q.s += d; if q.at >= q.len { *s = None } } }
/// Is the ego about to leave the map?
fn g_ends(g: &Ego, t: &Town) -> bool { g.plan.len() == 1 && g.s >= t.path(g.plan[0]).len - 3.0 }
fn tile(x: f64, y: f64, side: usize) -> usize { let t = |a: f64| ((a / TILE).floor() as i64).rem_euclid(side as i64) as usize; t(y) * side + t(x) }
impl World { fn blank() -> World { World { seed: 0, r: Rng::new(0), time: 0.0, steps: 0, ego: Ego::default(), cars: vec![], peds: vec![], room: 0, order: vec![], hold: vec![], on_road: vec![], loose: vec![], flags: 0, changes: 0, grip: 1.0, water: 0.0, aids: true, patches: vec![], damp: 0.0, lamps: vec![], specks: vec![], marks: vec![] } } }

impl Sim {
    pub fn new(net: Net, cast: Cast, obstacles: &[Obb], worlds: usize, cars: usize, peds: usize, dt: f64) -> Sim {
        // Each obstacle goes into every tile from which the ego could touch it.
        let side = net.side; let mut tiles = vec![vec![]; side * side]; for o in obstacles { let r = o.hx.hypot(o.hy) + 4.0; let mut t: Vec<usize> = [(-r, -r), (-r, r), (r, -r), (r, r)].iter().map(|d| tile(o.x + d.0, o.y + d.1, side)).collect(); t.sort(); t.dedup(); let same = |a: f64, b: f64| (a - b).abs() < 1e-4; let k = cast.cars.iter().position(|k| same(2.0 * o.hx, k.l) && same(2.0 * o.hy, k.w + k.mirrors)).map_or(255, |k| k as u8); for t in t { tiles[t].push((*o, k)) } }   // parked cars are known by their size
        let town = Town { side, size: net.size, tiles, slots: net.slots(worlds <= 16), boats: if cast.boat.is_some() { net.ferries.len() } else { 0 }, cast, net };
        let mut s = Sim { town, worlds: (0..worlds).map(|_| World::blank()).collect(), dt, tyres: false, n_cars: cars, n_peds: peds }; for w in 0..worlds { s.reset(w, w as u64) } s
    }
    pub fn reset(&mut self, w: usize, seed: u64) { self.town.reset(&mut self.worlds[w], seed, self.n_cars, self.n_peds) }
    /// One step of `dt` for every world. Without actions the ego drives itself, and so does the ego of a world whose action is not a number.
    pub fn step(&mut self, actions: Option<&[f32]>) {
        let (town, dt, tyres) = (&self.town, self.dt, self.tyres); let n = self.worlds.len(); let one = |i: usize, w: &mut World| town.step(w, dt, actions.map(|a| [a[2 * i], a[2 * i + 1]]).filter(|a| !a[0].is_nan() && !a[1].is_nan()), tyres);
        let threads = if n * (self.n_cars + self.n_peds + 1) < 1500 { 1 } else { std::thread::available_parallelism().map_or(1, |t| t.get()).min(n) }; let chunk = n.div_ceil(threads);
        if threads == 1 { for (i, w) in self.worlds.iter_mut().enumerate() { one(i, w) } } else { std::thread::scope(|sc| { for (k, c) in self.worlds.chunks_mut(chunk).enumerate() { let one = &one; sc.spawn(move || for (i, w) in c.iter_mut().enumerate() { one(k * chunk + i, w) }); } }) }
    }
    /// Instances per world: ego, cars, pedestrians, the nearest signal heads.
    pub fn slots(&self) -> usize { 1 + self.n_cars + self.n_peds + self.town.boats + self.town.slots }
    /// Object numbers one world needs. A post takes two: one for itself and its lower light, one for the light on its arm.
    pub fn numbers(&self) -> usize { 1 + self.n_cars + self.n_peds + self.town.boats + 2 * self.town.net.posts.len() }
    /// What crashes have done to everybody, in the order of `write`. False if nobody has a dent.
    pub fn damage(&self, out: &mut [dents::Damage]) -> bool {
        let mut any = false; for (w, out) in self.worlds.iter().zip(out.chunks_exact_mut(self.slots())) { out.fill(Default::default()); out[0] = dents::Damage::of(&w.ego.dents); for (o, c) in out[1..].iter_mut().zip(&w.cars) { if !c.hidden { *o = dents::Damage::of(&c.dents) } } any |= out[..1 + self.n_cars].iter().any(|d| d.reach > 0.0) } any
    }
    pub fn write(&self, id_base: u32, out: &mut [Instance]) {
        let (t, slots) = (&self.town, self.slots()); let size = t.size;
        for (w, out) in self.worlds.iter().zip(out.chunks_exact_mut(slots)) {
            let put = |p: Pose, mesh: u32, id: u32, seed: u32| { let at = [p.x.rem_euclid(size).min(size - 1e-6), p.y.rem_euclid(size).min(size - 1e-6), p.z]; let mut i = scene::place(at, 1.0, p.yaw, mesh, id_base + id); i.material = seed; if p.slope != 0.0 || p.bank != 0.0 { let f = frame(p.yaw, p.slope, p.bank); for r in 0..3 { for c in 0..3 { i.rows[r][c] = f[c][r] as f32 } } } i };
            let g = &w.ego; let (slope, bank) = g.tilt(); out[0] = put(Pose { x: g.x, y: g.y, z: g.z + g.sway.lift, yaw: g.yaw, slope, bank }, t.cast.cars[0].mesh, 0, g.sway.look(7, &t.cast.cars[0], t.ego_lamps(w))); g.sway.hang(&t.cast.cars[0], &mut out[0]);
            let nil = Instance { mesh: t.cast.cars[0].mesh, ..Default::default() }; // zero scale: never visible
            for i in 0..self.n_cars { out[1 + i] = w.cars.get(i).filter(|c| !c.hidden).map_or(nil, |c| { let p = t.seen(c); let mut o = put(p, t.mesh(c), 1 + i as u32, c.sway.look(c.seed, &t.kind(c), t.lamps(c))); if c.tip != 0.0 { falls::roll(&mut o, p.yaw, t.tipped(c), 0.02) } o }); if let Some(c) = w.cars.get(i).filter(|c| !c.hidden && t.kind(c).bike.is_none()) { c.sway.hang(&t.kind(c), &mut out[1 + i]) } }
            let b = 1 + self.n_cars; for i in 0..self.n_peds { out[b + i] = w.peds.get(i).filter(|p| !p.hidden).map_or(nil, |p| { let q = t.ped_at(p); if let Some((mesh, g)) = t.spilt(p) { let mut o = put(Pose { x: q[0], y: q[1], z: q[2], yaw: q[3], slope: 0.0, bank: 0.0 }, mesh, (b + i) as u32, p.look.unwrap_or(77 + i as u32)); falls::lay(&mut o, q[3], &g); return o } let m = &t.cast.people[p.who as usize]; let f = walk_frame(m.len()-1, p.walked, p.v, i); let a = p.fall.map_or(0.0, |f| falls::angle(f.t, falls::FLAT) * f.side); let mut o = put(Pose { x: q[0], y: q[1], z: q[2], yaw: q[3], slope: 0.0, bank: 0.0 }, m[f], (b + i) as u32, p.look.unwrap_or(77 + i as u32)); if a != 0.0 { falls::roll(&mut o, q[3], a, 0.5 * t.cast.size[p.who as usize][1] as f64) } o }) }
            let b = b + self.n_peds; for (i, o) in out[b..b + t.boats].iter_mut().enumerate() { *o = put(crate::works::sail(&t.net.ferries[i], size, w.time + 37.0 * i as f64), t.cast.boat.unwrap(), (b + i) as u32, 0) }
            let b = b + t.boats; for (o, k) in out[b..].iter_mut().zip(t.net.posts_near(g.x, g.y)) { let p = &t.net.posts[*k as usize]; let st = t.signal(w, p.junction, p.phase); *o = put(Pose { x: p.x, y: p.y, z: p.z, yaw: p.yaw, slope: 0.0, bank: 0.0 }, t.cast.signal[[2, 1, 0][st as usize]], b as u32 + k, 0) }
        }
    }
    /// How many posts with traffic lights the whole map has.
    pub fn all_posts(&self) -> usize { self.town.net.posts.len() }
    /// How many of the last slots are traffic lights, which change places without moving.
    pub fn posts(&self) -> usize { self.town.slots }
    /// Headlights near the ego, nearest first, the ego's own included.
    pub fn headlights(&self, w: usize, n: usize) -> Vec<Pose> { let (t, w) = (&self.town, &self.worlds[w]); let g = &w.ego; let mut v: Vec<Pose> = w.cars.iter().filter(|c| !c.hidden).map(|c| { let mut p = t.seen(c); let d = t.kind(c).l * 0.45; p.x += d * p.yaw.cos(); p.y += d * p.yaw.sin(); p.z += d * p.slope; p }).collect(); let (slope, bank) = g.tilt(); v.push(Pose { x: g.x + 2.0 * g.yaw.cos(), y: g.y + 2.0 * g.yaw.sin(), z: g.z + 2.0 * slope, yaw: g.yaw, slope, bank }); v.sort_by(|a, b| t.near(w, a.x, a.y).total_cmp(&t.near(w, b.x, b.y))); v.truncate(n); v }
    /// Vector observations. ego: x, y, yaw, speed, acceleration, steer, lateral, heading error, speed limit, light (0 none, 1 green, 2 yellow, 3 red), metres to the stop line, progress this step, turning speed, speed to the left, grip of the road here.
    /// route: points every 4 m ahead, ego frame (x forward, y left). objects: kind (1 car, 2 person), x, y, yaw, speed, length, width, visible flag 1; nearest first.
    pub fn observe(&self, ego: &mut [f32], route: &mut [f32], objects: &mut [f32]) {
        let t = &self.town; for (w, ((eo, ro), oo)) in self.worlds.iter().zip(ego.chunks_exact_mut(EGO).zip(route.chunks_exact_mut(ROUTE * 2)).zip(objects.chunks_exact_mut(OBJECTS * OBJECT))) {
            let g = &w.ego; let (sn, c) = g.yaw.sin_cos(); let rel = |x: f64, y: f64| { let (dx, dy) = (wrap(x - g.x, t.size), wrap(y - g.y, t.size)); (dx * c + dy * sn, dy * c - dx * sn) }; let e = t.path(g.plan[0]); let here = e.pose(g.s);
            let light = if e.junction.is_none() { g.plan.get(1).and_then(|n| t.light(w, *n)) } else { None }; let (light, stop) = light.map_or((0.0, 0.0), |l| (l as f64 + 1.0, e.stop - g.s - 0.5 * t.cast.cars[0].l));
            for (o, v) in eo.iter_mut().zip([g.x, g.y, g.yaw, g.v, g.acc, g.steer, g.lateral, wrap(g.yaw - here.yaw, 2.0 * PI), e.limit.min(e.bend), light, stop, g.progress, g.spin, g.vy, t.grip(w, g.x, g.y)]) { *o = v as f32 }
            let (mut k, mut s) = (0, g.s); for p in ro.chunks_exact_mut(2) { s += 4.0; while k + 1 < g.plan.len() && s >= t.path(g.plan[k]).len { s -= t.path(g.plan[k]).len; k += 1 } let e = t.path(g.plan[k]); let q = e.pose(s.min(e.len)); let r = rel(q.x, q.y); (p[0], p[1]) = (r.0 as f32, r.1 as f32) }
            let mut v: Vec<[f64; 8]> = w.cars.iter().filter(|q| !q.hidden).map(|q| { let (p, kd) = (t.car_pose(q), t.kind(q)); let r = rel(p.x, p.y); [1.0, r.0, r.1, wrap(p.yaw - g.yaw, TAU), q.v, kd.l, kd.w, 1.0] }).chain(w.peds.iter().filter(|q| !q.hidden).map(|q| { let p = t.ped_at(q); let r = rel(p[0], p[1]); [2.0, r.0, r.1, wrap(p[3] - g.yaw, TAU), q.v, 0.5, 0.6, 1.0] })).collect();
            v.sort_by(|a, b| a[1].hypot(a[2]).total_cmp(&b[1].hypot(b[2]))); oo.fill(0.0); for (o, v) in oo.chunks_exact_mut(OBJECT).zip(&v) { for (o, v) in o.iter_mut().zip(v) { *o = *v as f32 } }
        }
    }
    /// Self-check numbers: pairs of traffic cars that overlap, cars standing still, people hit by traffic, mean speed.
    pub fn audit(&self) -> (usize, usize, usize, f64) {
        let t = &self.town; let (mut a, mut still, mut ph, mut v, mut n) = (0, 0, 0, 0.0, 0); for w in &self.worlds { ph += w.peds.iter().filter(|p| p.fall.is_some() && !p.hidden).count(); let o: Vec<Obb> = w.cars.iter().map(|c| if c.hidden { Obb { z: -1e6, ..Default::default() } } else { t.car_obb(c) }).collect(); for i in 0..o.len() { if w.cars[i].hidden { continue } for j in 0..i { a += overlap(&o[i], &o[j], t.size) as usize } still += (w.cars[i].v < 0.1) as usize; v += w.cars[i].v; n += 1;
            let (sn, c) = o[i].yaw.sin_cos(); for p in &w.peds { let q = t.ped_at(p); let (dx, dy) = (wrap(q[0] - o[i].x, t.size), wrap(q[1] - o[i].y, t.size)); ph += (p.fall.is_none() && (dx * c + dy * sn).abs() < o[i].hx && (dy * c - dx * sn).abs() < o[i].hy && (q[2] - o[i].z).abs() < 3.0) as usize } } } (a, still, ph, v / n.max(1) as f64)
    }
}

#[cfg(test)] pub(crate) mod tests {
    use super::*; use crate::net;
    fn sim_on(net: Net, worlds: usize, cars: usize, peds: usize) -> Sim { let k = |l, w, heavy| Kind { mesh: 0, l, w, h: 1.5, mirrors: 0.35, rare: false, heavy, share: if l > 9.0 { 0.05 } else { 0.04 }, wheels: [0.33, 2.7, 0.0, 0.75], bike: None, motor: 0 }; let kinds = vec![k(4.6, 1.85, false), k(3.9, 1.8, false), k(5.2, 2.0, false), k(7.6, 2.4, true), k(11.5, 2.5, true)]; Sim::new(net, Cast { cyclists: 0.0, motorbikes: 0.0, shapes: kinds.iter().map(|k| body::boxed(0.5 * k.l, 0.5 * k.w)).collect(), cars: kinds, people: vec![vec![0; 9]; 8], adults: 8, falls: vec![], riders: vec![], size: vec![[0.5, 0.6, 1.75]; 8], boat: None, signal: [0; 3] }, &[], worlds, cars, peds, 0.05) }
    pub fn on(net: Net, seed: u64) -> Sim { let mut s = sim_on(net, 1, 24, 24); s.reset(0, seed); s } pub fn plain(seed: u64) -> Sim { on(Net::grid(8), seed) }
    fn sim(worlds: usize, cars: usize, peds: usize) -> Sim { sim_on(Net::grid(8), worlds, cars, peds) }
    fn drive(s: Sim, steps: usize) { let r = run(s, steps); assert_eq!((r.0, r.1, r.2), (0, 0, 0)); assert!(r.3 > 2.0); assert!(r.4 < 2400) }
    /// Drives, and returns: overlapping pairs of cars, people hit, frames with an ego flag, mean speed of the egos, longest stand in frames.
    fn run(mut s: Sim, steps: usize) -> (usize, usize, u32, f64, u32) { let (nw, nc) = (s.worlds.len(), s.n_cars); let (mut hit, mut people, mut ego, mut dist, mut still) = (0, 0, 0u32, 0.0, 0); let mut kinds = [0; 6]; let mut seen = std::collections::HashSet::new(); let mut stuck = vec![0u32; nw * (nc + 1)]; let mut longest = 0; let mut hits = 0; let mut reasons: std::collections::HashMap<(usize, usize), std::collections::BTreeMap<Option<&'static str>, u32>> = Default::default();
        let mut trips = 0; for f in 0..steps { s.step(None); let a = s.audit(); hit += a.0; people += a.2; still += a.1; for w in 0..nw { if s.worlds[w].flags & TRIP_END != 0 { let g = &s.worlds[w].ego; let p = s.town.path(g.plan[0]); assert!(s.town.net.open, "{:?} s {} of {} ends {} endless {} next {:?} beside {:?} x {} y {} junction {:?}", g.plan, g.s, p.len, p.ends, p.endless, p.next, p.beside, g.x - s.town.net.origin[0], g.y - s.town.net.origin[1], p.junction); trips += 1; s.worlds[w].flags &= !TRIP_END; let f = s.worlds[w].flags; ego += (f != 0) as u32; s.reset(w, 1000 + trips) } } for (wi, w) in s.worlds.iter().enumerate() { if w.flags & 1 != 0 && ego < 3 { println!("f{f} w{wi}: the ego is hit at {:.1} m/s: {:?}, near it {:?}", w.ego.v, w.ego.plan.front().map(|p| (*p, w.ego.s)), w.cars.iter().filter(|c| { let p = s.town.car_pose(c); wrap(p.x - w.ego.x, s.town.size).hypot(wrap(p.y - w.ego.y, s.town.size)) < 9.0 }).map(|c| (c.path, c.next, c.s, c.v, c.kind)).collect::<Vec<_>>()) } ego += (w.flags != 0) as u32; for b in 0..6 { kinds[b] += w.flags >> b & 1 } dist += w.ego.progress }
            for (wi, w) in s.worlds.iter().enumerate() { for i in 0..=w.cars.len().min(nc) { let v = w.cars.get(i).map_or(w.ego.v, |c| c.v); let n = &mut stuck[wi * (nc + 1) + i]; *n = if v < 0.1 { *n + 1 } else { 0 }; if *n == 0 { if i < nc { reasons.remove(&(wi, i)); } } else if i < w.cars.len() && w.cars[i].next != NONE { *reasons.entry((wi, i)).or_default().entry(s.town.refusal(w, i as u16)).or_insert(0) += 1 } let why = reasons.get(&(wi, i)); if *n > longest { longest = *n; if *n == 2400 { println!("f{f} w{wi} car {i} stands for 120 s: {:?} {why:?}", w.cars.get(i)); if let Some(c) = w.cars.get(i) { for h in &w.hold { if c.next != NONE && s.town.path(h.0).junction == s.town.path(c.next).junction { println!("   holds {h:?} {:?}", w.cars.get(h.2 as usize)) } } } } } } }
            if a.2 > 0 && hits < 6 { hits += 1; for (wi, w) in s.worlds.iter().enumerate() { for c in &w.cars { let o = s.town.car_obb(c); let (sn, cs) = o.yaw.sin_cos(); for p in &w.peds { let q = s.town.ped_at(p); let (dx, dy) = (wrap(q[0] - o.x, s.town.size), wrap(q[1] - o.y, s.town.size)); if (dx * cs + dy * sn).abs() < o.hx && (dy * cs - dx * sn).abs() < o.hy { let k = &s.town.net.walks[p.walk as usize]; println!("f{f} w{wi} at {:.0?} person at {:.1} of {:.1}, crossing {:?} {:?}, waits {:?}, pace {:.2}, {:.2} ahead {:.2} left of {c:?}, way {:?} len {:.1}", s.town.on_map(c), p.s, k.len, k.crossing, k.crossing.map(|x| (s.town.net.crossings[x as usize].kerb, s.town.net.crossings[x as usize].light)), p.wait, p.pace, dx * cs + dy * sn, dy * cs - dx * sn, s.town.path(c.path).junction, s.town.path(c.path).len) } } } } }
            if a.0 > 0 && seen.len() < 6 { for (wi, w) in s.worlds.iter().enumerate() { let o: Vec<Obb> = w.cars.iter().map(|c| s.town.car_obb(c)).collect(); for i in 0..o.len() { for j in 0..i { if overlap(&o[i], &o[j], s.town.size) && seen.insert((wi, i, j)) { let show = |c: &Car| format!("at {:.0?} path {} next {} s {:.1} v {:.1} acc {:.1} kind {} from {} swap {:?} ask {:?}", s.town.on_map(c), c.path, c.next, c.s, c.v, c.acc, c.kind, c.prev, c.swap, c.ask); println!("f{f} w{wi}: {}\n        {}", show(&w.cars[i]), show(&w.cars[j])) } } } } } }
        println!("{nw} worlds x {:.0} s, {trips} trips ended: overlapping car pairs {hit}, people hit {people}, ego flags {ego} {kinds:?}, ego distance {dist:.0} m ({:.1} m/s), share standing {:.2}, longest stand {:.0} s, {} changes of lane", steps as f64 * 0.05, dist / (nw as f64 * steps as f64 * 0.05), still as f64 / (steps * nw * nc) as f64, longest as f64 * 0.05, s.worlds.iter().map(|w| w.changes).sum::<u32>()); (hit, people, ego, dist / (nw as f64 * steps as f64 * 0.05), longest) }
    #[test] fn traffic_flows_without_crashes() { drive(sim(8, 60, 60), 6000) }
    #[test] fn traffic_flows_on_a_map() { drive(sim_on(net::tests::hills(), 8, 40, 60), 6000) }
    /// Two lanes become one on a ring: everybody has to merge, nobody is left standing.
    fn narrows() -> Net { ring(true) }
    fn ring(narrow: bool) -> Net { let lane = |id: i32, link: &str| format!(r#"<lane id="{id}" type="driving">{link}<width sOffset="0" a="3.5" b="0" c="0" d="0"/><roadMark sOffset="0" type="{}"/></lane>"#, if id == -1 { "broken" } else { "solid" }); let l = "<link><predecessor id=\"-1\"/><successor id=\"-1\"/></link>"; let r = 150.0; let n = std::f64::consts::TAU * r; let half = n / 2.0;
        let road = |id: i32, other: i32, x: f64, y: f64, h: f64, secs: String| format!(r#"<road id="{id}" length="{half}" junction="-1"><link><predecessor elementType="road" elementId="{other}" contactPoint="end"/><successor elementType="road" elementId="{other}" contactPoint="start"/></link><planView><geometry s="0" x="{x}" y="{y}" hdg="{h}" length="{half}"><arc curvature="{}"/></geometry></planView><lanes>{secs}</lanes></road>"#, 1.0 / r);
        let sec = |s: f64, right: String| format!(r#"<laneSection s="{s}"><center><lane id="0" type="none"/></center><right>{right}</right></laneSection>"#); let two = sec(0.0, lane(-1, l) + &lane(-2, if narrow { "" } else { "<link><predecessor id=\"-2\"/><successor id=\"-2\"/></link>" })); let one = if narrow { sec(300.0, lane(-1, l)) } else { String::new() };
        Net::from_map(&crate::xodr::read(&format!("<OpenDRIVE>{}{}</OpenDRIVE>", road(1, 2, 0.0, -r, 0.0, two.clone() + &one), road(2, 1, 0.0, r, PI, two + &one))).unwrap()).unwrap() }
    #[test] fn traffic_merges_where_lanes_end() { let n = narrows(); println!("{:?}", n.paths.iter().map(|p| (p.len as i32, p.ends, p.endless, p.beside.len())).collect::<Vec<_>>()); assert_eq!(n.paths.iter().filter(|p| p.ends && p.endless).count(), 2); let s = sim_on(n, 8, 24, 0); let r = run(s, 6000); assert_eq!((r.0, r.2), (0, 0)); assert!(r.3 > 4.0 && r.4 < 1200) }
    /// Cars that have broken down: the others drive around them where there is a second lane.
    #[test] fn traffic_passes_what_stands_in_the_way() { for net in [|| Net::grid(8), (|| ring(false)) as fn() -> Net] { let mut s = sim_on(net(), 8, 40, 20); for w in &mut s.worlds { for c in w.cars.iter_mut().take(4) { c.will.cap = 0.0; c.pinned = true } } let r = run(s, 5000); assert_eq!((r.0, r.1, r.2), (0, 0, 0)); assert!(r.3 > 3.0) } }
    /// Buses and trucks meet oncoming ones in tight bends, 15 m in the middle of the road.
    #[test] fn long_ones_pass_each_other_in_bends() {
        for (radius, width) in [(15.0, 3.25), (15.0, 3.5), (20.0, 3.25)] {
            let lane = |id: i32| format!(r#"<lane id="{id}" type="driving"><link><predecessor id="{id}"/><successor id="{id}"/></link><width sOffset="0" a="{width}" b="0" c="0" d="0"/></lane>"#); let arc = radius * PI / 2.0; let (len, side) = (4.0 * (60.0 + arc), 60.0 + 2.0 * radius); let mut g = String::new(); let (mut x, mut y, mut h, mut s) = (0.0, 0.0, 0.0f64, 0.0);
            for _ in 0..4 { let (sn, c) = h.sin_cos(); g += &format!(r#"<geometry s="{s}" x="{x}" y="{y}" hdg="{h}" length="60"><line/></geometry>"#); (x, y, s) = (x + 60.0 * c, y + 60.0 * sn, s + 60.0); g += &format!(r#"<geometry s="{s}" x="{x}" y="{y}" hdg="{h}" length="{arc}"><arc curvature="{}"/></geometry>"#, 1.0 / radius); (x, y, s, h) = (x + radius * (c - sn), y + radius * (sn + c), s + arc, h + PI / 2.0) }
            assert!(x.hypot(y) < 1e-6 && side > 0.0); let map = format!(r#"<OpenDRIVE><road id="1" length="{len}" junction="-1"><link><predecessor elementType="road" elementId="1" contactPoint="end"/><successor elementType="road" elementId="1" contactPoint="start"/></link><planView>{g}</planView><lanes><laneSection s="0"><left>{}</left><center><lane id="0" type="none"/></center><right>{}</right></laneSection></lanes></road></OpenDRIVE>"#, lane(1), lane(-1));
            let mut s = sim_on(Net::from_map(&crate::xodr::read(&map).unwrap()).unwrap(), 4, 10, 0); for w in &mut s.worlds { for i in 0..w.cars.len() { let kind = 3 + i % 2; let (path, at) = (w.cars[i].path, w.cars[i].s); if i < 7 && !s.town.tight(w, path, at, kind) { w.cars[i].kind = kind as u8 } } } let r = run(s, 3000); println!("radius {radius} width {width}: {r:?}"); assert_eq!(r.0, 0, "radius {radius}, lanes {width}") }
    }
    /// Roads that simply end: traffic leaves there and comes back elsewhere, trips finish.
    #[test] fn traffic_on_a_road_with_two_ends() {
        let lane = |id: i32, kind: &str| format!(r#"<lane id="{id}" type="{kind}"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>"#);
        let map = format!(r#"<OpenDRIVE><road id="1" length="700" junction="-1"><planView><geometry s="0" x="0" y="0" hdg="0.3" length="300"><line/></geometry><geometry s="300" x="286.6" y="88.66" hdg="0.3" length="400"><arc curvature="0.004"/></geometry></planView><lanes><laneSection s="0"><left>{}{}</left><center><lane id="0" type="none"/></center><right>{}{}</right></laneSection></lanes></road></OpenDRIVE>"#, lane(2, "driving"), lane(1, "driving"), lane(-1, "driving"), lane(-2, "driving"));
        let n = Net::from_map(&crate::xodr::read(&map).unwrap()).unwrap(); assert!(n.open); drive(sim_on(n, 8, 20, 0), 4000) }
    /// Real maps, if some have been put into maps/external. A few frames may be wrong where a map draws two lanes over each other. A velodrome banked at 60 degrees is no road. `LS_MAP`: only files whose name contains this. `LS_SEED`: other traffic. `LS_MAPS`: another folder.
    #[test] #[ignore] fn traffic_flows_on_external_maps() {
        let only = std::env::var("LS_MAP").unwrap_or_default(); let mut files = vec![]; let mut dirs = vec![std::path::PathBuf::from(std::env::var("LS_MAPS").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/external").into()))]; while let Some(d) = dirs.pop() { for f in std::fs::read_dir(d).into_iter().flatten().flatten() { let f = f.path(); if f.is_dir() { dirs.push(f) } else if f.extension().is_some_and(|e| e == "xodr") && f.to_string_lossy().contains(&only) { files.push(f) } } } files.sort();
        let mut bad = vec![]; for f in files { let name = f.file_stem().unwrap().to_string_lossy().to_string(); let n = match crate::xodr::read(&std::fs::read_to_string(&f).unwrap()).and_then(|m| Net::from_map(&m)) { Ok(n) => n, Err(e) => { println!("{name}: {e}"); bad.push(name); continue } };
            let km = |f: &dyn Fn(&Path) -> bool| n.paths.iter().filter(|p| p.junction.is_none() && f(p)).map(|p| p.len).sum::<f64>() / 1e3; println!("== {name}: {} paths, {:.1} km of lanes, {:.1} km of them endless, {} junctions, {} lights, {} walks", n.paths.len(), km(&|_| true), km(&|p| p.endless), n.junctions.len(), n.posts.len(), n.walks.len());
            let mut q = sim_on(n, 4, 40, 40); if let Ok(v) = std::env::var("LS_SEED") { let v: u64 = v.parse().unwrap(); for w in 0..4 { q.reset(w, v * 100 + w as u64) } } let r = run(q, 2400); if r.0 + r.1 + r.2 as usize > 40 || r.3 < 2.0 || r.4 >= 2400 { bad.push(name) } } bad.retain(|n| n != "velodrome"); assert!(bad.is_empty(), "{bad:?}") }
    fn repeats(net: fn() -> Net) { let run = || { let mut s = sim_on(net(), 2, 40, 30); for i in 0..800 { let a = [0.4, (i as f32 * 0.01).sin() * 0.2, -0.1, 0.0]; s.step(if i % 200 < 100 { Some(&a) } else { None }) } let mut v = vec![Instance::default(); s.slots() * 2]; s.write(1, &mut v); bytemuck::cast_slice::<_, u8>(&v).to_vec() }; assert!(run() == run()) }
    #[test] fn same_seed_same_world() { repeats(|| Net::grid(8)); repeats(net::tests::hills) }
    #[test] fn manual_ego_is_judged() { for net in [|| Net::grid(8), net::tests::hills as fn() -> Net] { let mut s = sim_on(net(), 1, 0, 0); let mut f = 0; for _ in 0..200 { s.step(Some(&[1.0, 1.0])); f |= s.worlds[0].flags } assert!(f & OFF_ROAD != 0); let mut s = sim_on(net(), 4, 40, 0); let mut f = 0; let mut others = 0; for _ in 0..4000 { s.step(Some(&[-1.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0])); others += s.audit().0; for w in &s.worlds { f |= w.flags } } assert_eq!((f, others), (0, 0), "a parked ego must not be hit") } }
    #[test] fn wheels_find_road_on_every_lane() { let n = net::tests::hills(); let mut bad = vec![]; for (i, p) in n.paths.iter().enumerate() { let mut s = 2.0; while s < p.len - 2.0 { let o = p.pose(s); let (sn, c) = o.yaw.sin_cos(); for (a, b) in [(1.55, 0.825), (1.55, -0.825), (-1.55, 0.825), (-1.55, -0.825)] { let q = (o.x + c * a - sn * b, o.y + sn * a + c * b); if !n.ground(q.0, q.1).is_some_and(|g| g.1) { bad.push((i, p.junction, p.width, (s * 100.0).round() / 100.0, a, b, n.ground(q.0, q.1))) } } s += 0.02 } } println!("{} bad places {:?}", bad.len(), &bad[..bad.len().min(12)]); assert!(bad.is_empty()) }
    /// On its wheels: the car's body follows the road, up and down hill.
    /// Whoever takes the wheel on a road at the height 0 under a bridge stays on that road.
    #[test] fn under_a_bridge() {
        let m = crate::xodr::read(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/maps/region.xodr")).unwrap()).unwrap(); let (mut s, mut tried) = (sim_on(Net::from_map(&m).unwrap(), 1, 0, 0), 0);
        for i in 0..s.town.net.paths.len() as u32 { let p = s.town.path(i); let len = p.len; if p.junction.is_some() || len < 30.0 { continue } let mut at = 10.0; while at < len - 15.0 { let q = s.town.path(i).pose(at); let n = &s.town.net; at += 4.0; if q.z != 0.0 || !n.quads_at(q.x, q.y).any(|k| k.height(q.x.rem_euclid(n.size), q.y.rem_euclid(n.size)).is_some_and(|h| h > 4.0)) { continue }
            tried += 1; let g = &mut s.worlds[0].ego; *g = Ego { s: at - 4.0, prev: NONE, x: q.x, y: q.y, yaw: q.yaw, v: 8.0, brisk: 0.85, ..Ego::default() }; g.plan.push_back(i);
            for _ in 0..3 { s.step(Some(&[0.0, 0.0])); let w = &s.worlds[0]; assert!(w.flags & OFF_ROAD == 0 && w.ego.z.abs() < 0.3, "path {i} at {at}: z {} flags {}", w.ego.z, w.flags) } } }
        println!("{tried} places under bridges"); assert!(tried > 10)
    }
    #[test] fn ego_stays_on_the_ground() { let mut s = sim_on(net::tests::hills(), 4, 0, 0); let (mut worst, mut steep) = (0f64, 0f64); for _ in 0..4000 { s.step(None); for w in &s.worlds { let g = &w.ego; worst = worst.max((g.z - s.town.net.ground(g.x, g.y).unwrap().0).abs()); steep = steep.max(g.slope.abs()) } } println!("off the ground by {:.1} mm at most, steepest {:.1} %", worst * 1e3, steep * 100.0); assert!(worst < 0.03 && steep > 0.02) }
}
