#[allow(unexpected_cfgs)]
mod frb_generated;

pub mod api;
#[cfg(target_os = "android")]
mod android_hooks;
#[cfg(not(target_os = "android"))]
mod desktop_platform;
