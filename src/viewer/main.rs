//! A window onto the running city: watch the traffic, drive a car or fly around.
#![windows_subsystem = "windows"]
#[cfg(windows)] mod window;
#[cfg(windows)] mod app;
#[cfg(windows)] mod menu;
#[cfg(windows)] mod rigs;
#[cfg(windows)] mod voxels;
#[cfg(windows)] mod cloud;

#[cfg(windows)] fn main() { if let Err(e) = app::run() { window::message(&e.to_string()); std::process::exit(1) } }
#[cfg(not(windows))] fn main() { eprintln!("The viewer needs Windows."); std::process::exit(1) }
