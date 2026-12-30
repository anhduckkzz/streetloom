//! One Win32 window with a picture, some text, the keyboard and the mouse.
use std::{cell::RefCell, ffi::c_void, path::PathBuf, ptr::null_mut};

type H = *mut c_void;
#[repr(C)] #[derive(Clone, Copy, Default)] struct Point { x: i32, y: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct Rect { l: i32, t: i32, r: i32, b: i32 }
#[repr(C)] struct Msg { hwnd: H, message: u32, w: usize, l: isize, time: u32, pt: Point, private: u32 }
#[repr(C)] struct Class { size: u32, style: u32, proc: unsafe extern "system" fn(H, u32, usize, isize) -> isize, extra: i32, wextra: i32, inst: H, icon: H, cursor: H, brush: H, menu: *const u16, name: *const u16, small: H }
#[repr(C)] struct Bitmap { size: u32, w: i32, h: i32, planes: u16, bits: u16, compression: u32, bytes: u32, x: i32, y: i32, used: u32, important: u32, colour: u32 }
#[repr(C)] struct Placement { len: u32, flags: u32, show: u32, min: Point, max: Point, normal: Rect }
#[repr(C)] struct Monitor { size: u32, all: Rect, work: Rect, flags: u32 }

#[link(name = "user32")] extern "system" {
    fn RegisterClassExW(c: *const Class) -> u16; fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: H, menu: H, inst: H, p: H) -> H;
    fn DefWindowProcW(h: H, m: u32, w: usize, l: isize) -> isize; fn PeekMessageW(m: *mut Msg, h: H, a: u32, b: u32, r: u32) -> i32; fn TranslateMessage(m: *const Msg) -> i32; fn DispatchMessageW(m: *const Msg) -> isize; fn DestroyWindow(h: H) -> i32;
    fn GetClientRect(h: H, r: *mut Rect) -> i32; fn AdjustWindowRectExForDpi(r: *mut Rect, style: u32, menu: i32, ex: u32, dpi: u32) -> i32; fn GetDpiForWindow(h: H) -> u32; fn SetWindowPos(h: H, after: H, x: i32, y: i32, w: i32, hh: i32, f: u32) -> i32; fn SetProcessDpiAwarenessContext(c: isize) -> i32;
    fn LoadCursorW(i: H, n: usize) -> H; fn GetDC(h: H) -> H; fn ReleaseDC(h: H, d: H) -> i32; fn SetCapture(h: H) -> H; fn ReleaseCapture() -> i32; fn ShowWindow(h: H, c: i32) -> i32; fn ValidateRect(h: H, r: *const Rect) -> i32; fn FillRect(d: H, r: *const Rect, b: H) -> i32;
    fn GetWindowLongPtrW(h: H, i: i32) -> isize; fn SetWindowLongPtrW(h: H, i: i32, v: isize) -> isize; fn GetWindowPlacement(h: H, p: *mut Placement) -> i32; fn SetWindowPlacement(h: H, p: *const Placement) -> i32; fn MonitorFromWindow(h: H, f: u32) -> H; fn GetMonitorInfoW(m: H, i: *mut Monitor) -> i32; fn MessageBoxW(h: H, t: *const u16, c: *const u16, f: u32) -> i32;
}
#[link(name = "gdi32")] extern "system" {
    fn CreateCompatibleDC(d: H) -> H; fn CreateDIBSection(d: H, b: *const Bitmap, u: u32, bits: *mut *mut c_void, s: H, o: u32) -> H; fn SelectObject(d: H, o: H) -> H; fn DeleteObject(o: H) -> i32; fn DeleteDC(d: H) -> i32; fn GetStockObject(i: i32) -> H; fn GdiFlush() -> i32;
    fn StretchBlt(d: H, x: i32, y: i32, w: i32, h: i32, s: H, sx: i32, sy: i32, sw: i32, sh: i32, rop: u32) -> i32; fn SetStretchBltMode(d: H, m: i32) -> i32; fn SetTextColor(d: H, c: u32) -> u32; fn SetBkMode(d: H, m: i32) -> i32; fn GetTextExtentPoint32W(d: H, s: *const u16, n: i32, p: *mut Point) -> i32; fn TextOutW(d: H, x: i32, y: i32, s: *const u16, n: i32) -> i32;
    fn CreateFontW(h: i32, w: i32, e: i32, o: i32, weight: i32, i: u32, u: u32, s: u32, c: u32, op: u32, cp: u32, q: u32, p: u32, f: *const u16) -> H;
}
#[link(name = "shell32")] extern "system" { fn DragAcceptFiles(h: H, a: i32); fn DragQueryFileW(d: H, i: u32, s: *mut u16, n: u32) -> u32; fn DragFinish(d: H); }
#[link(name = "dwmapi")] extern "system" { fn DwmFlush() -> i32; }
#[link(name = "kernel32")] extern "system" { fn GetModuleHandleW(n: *const u16) -> H; }

/// What happened since the last look. `down` are the keys held now, `hit` those pressed since. `mouse` and `click` are places in the picture, `held`: the left button is.
#[derive(Default)] pub struct Input { pub down: Vec<u32>, pub hit: Vec<u32>, pub drag: [i32; 2], pub wheel: i32, pub dropped: Option<PathBuf>, pub closed: bool, pub held: bool, pub moved: bool, pub mouse: [i32; 2], pub click: Option<[i32; 2]>, at: [i32; 2] }
thread_local! { static IN: RefCell<Input> = RefCell::new(Input::default()) }
fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain([0]).collect() }
pub fn message(s: &str) { unsafe { MessageBoxW(null_mut(), wide(s).as_ptr(), wide("Streetloom").as_ptr(), 0x10); } }

unsafe extern "system" fn on(h: H, m: u32, w: usize, l: isize) -> isize {
    let at = [(l & 0xffff) as i16 as i32, (l >> 16 & 0xffff) as i16 as i32];
    match m {
        0x0010 | 0x0002 => IN.with(|i| i.borrow_mut().closed = true),
        0x0100 | 0x0104 if w != 0x73 => IN.with(|i| { let mut i = i.borrow_mut(); let k = w as u32; if !i.down.contains(&k) { i.down.push(k); i.hit.push(k) } }), // 0x73 is F4, so Alt+F4 still closes
        0x0101 | 0x0105 => IN.with(|i| i.borrow_mut().down.retain(|k| *k != w as u32)),
        0x0008 => IN.with(|i| { let mut i = i.borrow_mut(); i.down.clear(); i.held = false }), // another window has the keyboard now
        0x0201 => { SetCapture(h); IN.with(|i| { let mut i = i.borrow_mut(); i.held = true; i.at = at; i.click = Some(at) }) }
        0x0202 => { ReleaseCapture(); IN.with(|i| i.borrow_mut().held = false) }
        0x0200 => IN.with(|i| { let mut i = i.borrow_mut(); if i.held { for k in 0..2 { i.drag[k] += at[k] - i.at[k] } } i.moved |= i.at != at; i.at = at }),
        0x020A => IN.with(|i| i.borrow_mut().wheel += (w >> 16) as u16 as i16 as i32 / 120),
        0x0233 => { let d = w as H; let mut s = [0u16; 1024]; let n = DragQueryFileW(d, 0, s.as_mut_ptr(), 1024) as usize; DragFinish(d); IN.with(|i| i.borrow_mut().dropped = Some(String::from_utf16_lossy(&s[..n]).into())) }
        0x000F => { ValidateRect(h, std::ptr::null()); }
        0x0014 => return 1,
        _ => return DefWindowProcW(h, m, w, l),
    }
    0
}

const STYLE: u32 = 0x10CF_0000;
/// Height of the letters on a picture that is `ht` pixels high.
fn letters(ht: usize) -> i32 { (ht as i32 / 56).max(13) }
/// Memory for a picture, and letters that fit it.
fn canvas(w: usize, ht: usize) -> Result<(H, H, [H; 2], *mut u32), String> { unsafe {
    let dc = CreateCompatibleDC(null_mut()); let b = Bitmap { size: 40, w: w as i32, h: -(ht as i32), planes: 1, bits: 32, compression: 0, bytes: 0, x: 0, y: 0, used: 0, important: 0, colour: 0 }; let mut bits = null_mut(); let bmp = CreateDIBSection(dc, &b, 0, &mut bits, null_mut(), 0); if bmp.is_null() { DeleteDC(dc); return Err("not enough memory for the picture".into()) }
    SelectObject(dc, bmp); let fonts = [400, 600].map(|weight| CreateFontW(-letters(ht), 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0, wide("Segoe UI").as_ptr())); SetBkMode(dc, 1); Ok((dc, bmp, fonts, bits as *mut u32)) } }
pub struct Window { h: H, dc: H, bmp: H, /** Normal and bold. */ fonts: [H; 2], bits: *mut u32, pub w: usize, pub ht: usize, full: Option<Placement> }
impl Window {
    /// A window for pictures of `w` x `ht` pixels. The picture is scaled to fit; see `room` and `resize`.
    pub fn new(title: &str, w: usize, ht: usize) -> Result<Window, String> { unsafe {
        SetProcessDpiAwarenessContext(-4); let inst = GetModuleHandleW(std::ptr::null()); let name = wide("streetloom");
        let c = Class { size: size_of::<Class>() as u32, style: 3, proc: on, extra: 0, wextra: 0, inst, icon: null_mut(), cursor: LoadCursorW(null_mut(), 32512), brush: null_mut(), menu: std::ptr::null(), name: name.as_ptr(), small: null_mut() }; RegisterClassExW(&c);
        let h = CreateWindowExW(0, name.as_ptr(), wide(title).as_ptr(), STYLE & !0x1000_0000, i32::MIN, i32::MIN, 800, 600, null_mut(), null_mut(), inst, null_mut()); if h.is_null() { return Err("could not open a window".into()) }
        // As large as the picture if the screen has room for it.
        let mut m = Monitor { size: size_of::<Monitor>() as u32, all: Rect::default(), work: Rect::default(), flags: 0 }; GetMonitorInfoW(MonitorFromWindow(h, 2), &mut m); let mut e = Rect::default(); AdjustWindowRectExForDpi(&mut e, STYLE, 0, 0, GetDpiForWindow(h)); let (fx, fy) = (e.r - e.l, e.b - e.t); let (rw, rh) = (m.work.r - m.work.l, m.work.b - m.work.t);
        let k = (((rw - fx) as f64 * 0.95) / w as f64).min(((rh - fy) as f64 * 0.95) / ht as f64).min(1.0); let (cw, ch) = ((w as f64 * k) as i32 + fx, (ht as f64 * k) as i32 + fy); SetWindowPos(h, null_mut(), m.work.l + (rw - cw) / 2, m.work.t + (rh - ch) / 2, cw, ch, 4); DragAcceptFiles(h, 1); ShowWindow(h, 5);
let (dc, bmp, fonts, bits) = canvas(w, ht)?; Ok(Window { h, dc, bmp, fonts, bits, w, ht, full: None }) } }
    /// Room for the picture in the window, in pixels of the screen. Nothing while the window is minimized.
    pub fn room(&self) -> Option<(usize, usize)> { let mut r = Rect::default(); unsafe { GetClientRect(self.h, &mut r); } (r.r >= 320 && r.b >= 180).then_some((r.r as usize, r.b as usize)) }
    /// Changes how many pixels the picture has.
    pub fn resize(&mut self, w: usize, ht: usize) -> Result<(), String> { let (dc, bmp, fonts, bits) = canvas(w, ht)?; unsafe { DeleteDC(self.dc); DeleteObject(self.bmp); for f in self.fonts { DeleteObject(f); } } (self.dc, self.bmp, self.fonts, self.bits, self.w, self.ht) = (dc, bmp, fonts, bits, w, ht); Ok(()) }
    /// Handles what Windows has sent and says what the user did.
    pub fn input<T>(&self, f: impl FnOnce(&mut Input) -> T) -> T { unsafe { let mut m: Msg = std::mem::zeroed(); while PeekMessageW(&mut m, null_mut(), 0, 0, 1) != 0 { TranslateMessage(&m); DispatchMessageW(&m); } }
        IN.with(|i| { let mut i = i.borrow_mut(); let (k, x, y) = self.place(); let there = |p: [i32; 2]| [((p[0] - x) as f64 / k) as i32, ((p[1] - y) as f64 / k) as i32]; i.mouse = there(i.at); i.click = i.click.map(there); let r = f(&mut i); i.hit.clear(); (i.moved, i.click) = (false, None); (i.drag, i.wheel, i.dropped) = ([0; 2], 0, None); r }) }
    /// How much larger than the picture it is shown, and where in the window.
    fn place(&self) -> (f64, i32, i32) { let mut r = Rect::default(); unsafe { GetClientRect(self.h, &mut r); } let k = (r.r as f64 / self.w as f64).min(r.b as f64 / self.ht as f64).max(1e-6); (k, (r.r - (self.w as f64 * k).round() as i32) / 2, (r.b - (self.ht as f64 * k).round() as i32) / 2) }
    /// The picture, one 0xRRGGBB number per pixel, row by row from the top.
    pub fn pixels(&mut self) -> &mut [u32] { unsafe { GdiFlush(); std::slice::from_raw_parts_mut(self.bits, self.w * self.ht) } }
    pub fn line(&self) -> i32 { letters(self.ht) * 4 / 3 }
    pub fn measure(&self, s: &str, bold: bool) -> i32 { let v: Vec<u16> = s.encode_utf16().collect(); let mut p = Point::default(); unsafe { SelectObject(self.dc, self.fonts[bold as usize]); GetTextExtentPoint32W(self.dc, v.as_ptr(), v.len() as i32, &mut p); } p.x }
    /// Text in a colour, 0xRRGGBB, for places that are dark already.
    pub fn label(&self, x: i32, y: i32, s: &str, bold: bool, rgb: u32) { let v: Vec<u16> = s.encode_utf16().collect(); unsafe { SelectObject(self.dc, self.fonts[bold as usize]); SetTextColor(self.dc, rgb.swap_bytes() >> 8); TextOutW(self.dc, x, y, v.as_ptr(), v.len() as i32); } }
    /// White text with a shadow.
    pub fn text(&self, x: i32, y: i32, s: &str) { for (d, c) in [(1, 0x000000), (0, 0xffffff)] { self.label(x + d, y + d, s, true, c) } }
    /// Puts the picture on the screen. `wait`: until the next refresh, for pictures that come faster than the screen can show them.
    pub fn show(&self, wait: bool) { unsafe {
        let mut r = Rect::default(); GetClientRect(self.h, &mut r); if r.r > 0 && r.b > 0 { let d = GetDC(self.h); let k = (r.r as f64 / self.w as f64).min(r.b as f64 / self.ht as f64); let (w, h) = ((self.w as f64 * k).round() as i32, (self.ht as f64 * k).round() as i32); let (x, y) = ((r.r - w) / 2, (r.b - h) / 2);
            let black = GetStockObject(4); for q in [Rect { r: x, ..r }, Rect { l: x + w, ..r }, Rect { b: y, ..r }, Rect { t: y + h, ..r }] { if q.r > q.l && q.b > q.t { FillRect(d, &q, black); } }
            SetStretchBltMode(d, if k == 1.0 { 3 } else { 4 }); StretchBlt(d, x, y, w, h, self.dc, 0, 0, self.w as i32, self.ht as i32, 0x00CC_0020); ReleaseDC(self.h, d); }
        if wait && DwmFlush() != 0 { std::thread::sleep(std::time::Duration::from_millis(5)) } } }
    pub fn fullscreen(&mut self) { unsafe { match self.full.take() {
        Some(p) => { SetWindowLongPtrW(self.h, -16, STYLE as isize); SetWindowPlacement(self.h, &p); SetWindowPos(self.h, null_mut(), 0, 0, 0, 0, 0x27); }
        None => { let mut p: Placement = std::mem::zeroed(); p.len = size_of::<Placement>() as u32; GetWindowPlacement(self.h, &mut p); let mut m = Monitor { size: size_of::<Monitor>() as u32, all: Rect::default(), work: Rect::default(), flags: 0 }; GetMonitorInfoW(MonitorFromWindow(self.h, 2), &mut m); let a = m.all;
            SetWindowLongPtrW(self.h, -16, GetWindowLongPtrW(self.h, -16) & !0x00CF_0000); SetWindowPos(self.h, null_mut(), a.l, a.t, a.r - a.l, a.b - a.t, 0x24); self.full = Some(p) } } } }
}
impl Drop for Window { fn drop(&mut self) { unsafe { DeleteDC(self.dc); DeleteObject(self.bmp); for f in self.fonts { DeleteObject(f); } DestroyWindow(self.h); } } }
