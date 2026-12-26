use image::DynamicImage;
use jni::objects::{GlobalRef, JByteArray, JIntArray, JObject, JValue};
use jni::{JNIEnv, JavaVM};
use lumen_core::{LumenError, MediaMetadata, Result as LumenResult};
use lumen_media::{set_media_hooks, MediaHooks};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

struct AndroidHandle {
    vm: JavaVM,
    activity: GlobalRef,
}

impl AndroidHandle {
    fn with_env<T>(
        &self,
        f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut env = self
            .vm
            .attach_current_thread()
            .map_err(|e| format!("JNI attach failed: {e}"))?;
        let obj = self.activity.as_obj();
        let res = f(&mut env, obj);
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_describe();
            let _ = env.exception_clear();
            if res.is_ok() {
                return Err("Android Java exception occurred".into());
            }
        }
        res
    }
}

struct AndroidMediaHooks {
    handle: Arc<AndroidHandle>,
}

impl AndroidMediaHooks {
    fn decode_png_bytes(
        &self,
        method: &str,
        args: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>) -> Result<Vec<u8>, String>,
    ) -> Option<LumenResult<DynamicImage>> {
        match self.handle.with_env(args) {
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
        let p = path.to_string_lossy().into_owned();
        let vals = self
            .handle
            .with_env(|env, act| {
                let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
                let obj = env
                    .call_method(
                        act,
                        "probeVideo",
                        "(Ljava/lang/String;)[I",
                        &[JValue::Object(&jpath)],
                    )
                    .map_err(|e| e.to_string())?
                    .l()
                    .map_err(|e| e.to_string())?;
                if obj.is_null() {
                    return Ok(None);
                }
                let arr = JIntArray::from(obj);
                let mut buf = [0i32; 4];
                env.get_int_array_region(&arr, 0, &mut buf)
                    .map_err(|e| e.to_string())?;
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
            let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
            let obj = env
                .call_method(
                    act,
                    "extractVideoFramePng",
                    "(Ljava/lang/String;JI)[B",
                    &[
                        JValue::Object(&jpath),
                        JValue::Long(500_000),
                        JValue::Int(max_edge as i32),
                    ],
                )
                .map_err(|e| e.to_string())?
                .l()
                .map_err(|e| e.to_string())?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            env.convert_byte_array(JByteArray::from(obj))
                .map_err(|e| e.to_string())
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
                let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
                let obj = env
                    .call_method(
                        act,
                        "extractVideoFramePng",
                        "(Ljava/lang/String;JI)[B",
                        &[
                            JValue::Object(&jpath),
                            JValue::Long(t),
                            JValue::Int(max_edge as i32),
                        ],
                    )
                    .map_err(|e| e.to_string())?
                    .l()
                    .map_err(|e| e.to_string())?;
                if obj.is_null() {
                    return Ok(Vec::new());
                }
                env.convert_byte_array(JByteArray::from(obj))
                    .map_err(|e| e.to_string())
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
            let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
            let obj = env
                .call_method(
                    act,
                    "decodeImageFallbackPng",
                    "(Ljava/lang/String;)[B",
                    &[JValue::Object(&jpath)],
                )
                .map_err(|e| e.to_string())?
                .l()
                .map_err(|e| e.to_string())?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            env.convert_byte_array(JByteArray::from(obj))
                .map_err(|e| e.to_string())
        })
    }

    fn load_os_thumbnail(&self, path: &Path, max_edge: u32) -> Option<DynamicImage> {
        let p = path.to_string_lossy().into_owned();
        self.decode_png_bytes("loadOsThumbnailPng", |env, act| {
            let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
            let obj = env
                .call_method(
                    act,
                    "loadOsThumbnailPng",
                    "(Ljava/lang/String;I)[B",
                    &[JValue::Object(&jpath), JValue::Int(max_edge as i32)],
                )
                .map_err(|e| e.to_string())?
                .l()
                .map_err(|e| e.to_string())?;
            if obj.is_null() {
                return Ok(Vec::new());
            }
            env.convert_byte_array(JByteArray::from(obj))
                .map_err(|e| e.to_string())
        })
        .and_then(|r| r.ok())
    }
}

static REGISTERED: OnceLock<()> = OnceLock::new();

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_jacky2060_lumen_MainActivity_nativeInitHooks(
    env: JNIEnv<'_>,
    activity: JObject<'_>,
) {
    if REGISTERED.get().is_some() {
        return;
    }
    let Ok(vm) = env.get_java_vm() else {
        return;
    };
    let Ok(global) = env.new_global_ref(activity) else {
        return;
    };
    let handle = Arc::new(AndroidHandle {
        vm,
        activity: global,
    });
    set_media_hooks(Arc::new(AndroidMediaHooks { handle }));
    let _ = REGISTERED.set(());
}
