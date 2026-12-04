//! Luma's native terminal entry point.
mod gguf;
mod policy;
mod welcome;

#[cfg(target_os = "linux")]
include!("linux/entry.rs");

#[cfg(not(target_os = "linux"))]
include!("windows.rs");
