use image::DynamicImage;
use jni::objects::{Global, JByteArray, JIntArray, JObject, JValue};
use jni::{jni_sig, jni_str, Env, EnvUnowned, JavaVM};
use lumen_core::{LumenError, MediaMetadata, Result as LumenResult};
use lumen_media::{set_media_hooks, MediaHooks};
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct AndroidHandle {
    vm: JavaVM,
    activity: Global<JObject<'static>>,
}

impl AndroidHandle {
    fn with_env<T>(
        &self,
        f: impl FnOnce(&mut Env<'_>, &JObject<'_>) -> jni::errors::Result<T>,
    ) -> Result<T, String> {
        let act = self.activity.as_ref();
        self.vm
            .attach_current_thread(|env| f(env, act))
            .map_err(|e| format!("JNI error: {e}"))
    }
}

struct AndroidMediaHooks {
    handle: Arc<RwLock<Option<Arc<AndroidHandle>>>>,
}

impl AndroidMediaHooks {
    fn current_handle(&self) -> Option<Arc<AndroidHandle>> {
        self.handle.read().clone()
    }

    fn decode_png_bytes(
        &self,
        method: &str,
        args: impl FnOnce(&mut Env<'_>, &JObject<'_>) -> jni::errors::Result<Vec<u8>>,
    ) -> Option<LumenResult<DynamicImage>> {
        let handle = self.current_handle()?;
        match handle.with_env(args) {
            Ok(bytes) if !bytes.is_empty() => Some(
                image::load_from_memory(&bytes).map_err(|e| {
                    LumenError::MediaDecode {
                        path: PathBuf::from(method),
                        message: format!("Android image decode failed: {e}"),
                    }
                }),
            ),
            Ok(_) => None,
            Err(err) => {
                tracing::warn!(method, error = %err, "Android media hook failed");
                None
            }
        }
    }
}

impl MediaHooks for AndroidMediaHooks {
    fn probe_video(&self, path: &Path) -> Option<LumenResult<MediaMetadata>> {
        let handle = self.current_handle()?;
        let p = path.to_string_lossy().into_owned();
        let vals = handle
            .with_env(|env, act| {
                let jpath = env.new_string(&p)?;
                let obj = env
                    .call_method(
                        act,
                        jni_str!("probeVideo"),
                        jni_sig!((java.lang.String) -> [int]),
                        &[JValue::Object(&jpath)],
                    )?
                    .l()?;
                if obj.is_null() {
                    return Ok(None);
                }
                let arr = JIntArray::cast_local(env, obj)?;
                let mut buf = [0i32; 4];
                arr.get_region(env, 0, &mut buf)?;
                Ok(Some(buf))
            })
            .ok()
            .flatten()?;

        let mut meta = MediaMetadata::default();
        if vals[0] > 0 {
            meta.width = Some(vals[0] as u32);
        }
        if vals[1] > 0 {
            meta.height = Some(vals[1] as u32);
        }
        if vals[2] > 0 {
            meta.duration_ms = Some(vals[2] as u64);
        }
        let rot = vals[3].rem_euclid(360);
        if rot == 90 || rot == 270 {
            std::mem::swap(&mut meta.width, &mut meta.height);
        }
        Some(Ok(meta))
    }

    fn extract_video_poster(&self, path: &Path, max_edge: u32) -> Option<LumenResult<DynamicImage>> {
        let p = path.to_string_lossy().into_owned();
        self.decode_png_bytes("extractVideoFramePng", |env, act| {
            let jpath = env.new_string(&p)?;
            let obj = env
                .call_method(
                    act,
                    jni_str!("extractVideoFramePng"),
                    jni_sig!((java.lang.String, long, int) -> [byte]),
                    &[
                        JValue::Object(&jpath),
                        JValue::Long(500_000),
                        JValue::Int(max_edge as i32),
                    ],
                )?
                .l()?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            let arr = JByteArray::cast_local(env, obj)?;
            env.convert_byte_array(&arr)
        })
    }

    fn extract_video_frames(
        &self,
        path: &Path,
        duration_ms: Option<u64>,
        max_frames: usize,
        max_edge: u32,
    ) -> Option<LumenResult<Vec<DynamicImage>>> {
        if max_frames == 0 {
            return Some(Ok(Vec::new()));
        }
        let dur_us = duration_ms.unwrap_or(1000) as i64 * 1000;
        let step = (dur_us / max_frames.max(1) as i64).max(1_000_000);
        let mut frames = Vec::new();
        let mut t = 0i64;
        let mut attempts = 0usize;
        let max_attempts = max_frames.max(1);
        let mut consecutive_misses = 0usize;
        while frames.len() < max_frames && attempts < max_attempts && (attempts == 0 || t < dur_us) {
            attempts += 1;
            let p = path.to_string_lossy().into_owned();
            if let Some(Ok(img)) = self.decode_png_bytes("extractVideoFramePng", |env, act| {
                let jpath = env.new_string(&p)?;
                let obj = env
                    .call_method(
                        act,
                        jni_str!("extractVideoFramePng"),
                        jni_sig!((java.lang.String, long, int) -> [byte]),
                        &[
                            JValue::Object(&jpath),
                            JValue::Long(t),
                            JValue::Int(max_edge as i32),
                        ],
                    )?
                    .l()?;
                if obj.is_null() {
                    return Ok(Vec::new());
                }
                let arr = JByteArray::cast_local(env, obj)?;
                env.convert_byte_array(&arr)
            }) {
                frames.push(img);
                consecutive_misses = 0;
            } else {
                consecutive_misses += 1;
                if consecutive_misses >= 2 {
                    break;
                }
            }
            t += step;
        }
        Some(Ok(frames))
    }

    fn decode_image_fallback(&self, path: &Path) -> Option<LumenResult<DynamicImage>> {
        let p = path.to_string_lossy().into_owned();
        self.decode_png_bytes("decodeImageFallbackPng", |env, act| {
            let jpath = env.new_string(&p)?;
            let obj = env
                .call_method(
                    act,
                    jni_str!("decodeImageFallbackPng"),
                    jni_sig!((java.lang.String) -> [byte]),
                    &[JValue::Object(&jpath)],
                )?
                .l()?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            let arr = JByteArray::cast_local(env, obj)?;
            env.convert_byte_array(&arr)
        })
    }

    fn load_os_thumbnail(&self, path: &Path, max_edge: u32) -> Option<DynamicImage> {
        let p = path.to_string_lossy().into_owned();
        self.decode_png_bytes("loadOsThumbnailPng", |env, act| {
            let jpath = env.new_string(&p)?;
            let obj = env
                .call_method(
                    act,
                    jni_str!("loadOsThumbnailPng"),
                    jni_sig!((java.lang.String, int) -> [byte]),
                    &[JValue::Object(&jpath), JValue::Int(max_edge as i32)],
                )?
                .l()?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            let arr = JByteArray::cast_local(env, obj)?;
            env.convert_byte_array(&arr)
        })
        .and_then(|r| r.ok())
    }
}

fn active_handle_slot() -> &'static Arc<RwLock<Option<Arc<AndroidHandle>>>> {
    static SLOT: std::sync::OnceLock<Arc<RwLock<Option<Arc<AndroidHandle>>>>> =
        std::sync::OnceLock::new();
    SLOT.get_or_init(|| Arc::new(RwLock::new(None)))
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_jacky2060_lumen_MainActivity_nativeInitHooks<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    activity: JObject<'caller>,
) {
    let slot = active_handle_slot();
    let _ = unowned_env.with_env(|env| -> jni::errors::Result<()> {
        let vm = env.get_java_vm()?;
        let global = env.new_global_ref(activity)?;
        let handle = Arc::new(AndroidHandle {
            vm,
            activity: global,
        });
        let mut guard = slot.write();
        let was_empty = guard.is_none();
        *guard = Some(handle);
        drop(guard);
        if was_empty {
            set_media_hooks(Arc::new(AndroidMediaHooks {
                handle: slot.clone(),
            }));
        }
        Ok(())
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_jacky2060_lumen_MainActivity_nativeClearHooks<'caller>(
    mut unowned_env: EnvUnowned<'caller>,
    activity: JObject<'caller>,
) {
    let slot = active_handle_slot();
    let _ = unowned_env.with_env(|env| -> jni::errors::Result<()> {
        let mut guard = slot.write();
        let should_clear = guard
            .as_ref()
            .is_some_and(|existing| {
                env.is_same_object(&existing.activity, &activity)
                    .unwrap_or(false)
            });
        if should_clear {
            *guard = None;
        }
        Ok(())
    });
}
