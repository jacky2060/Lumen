#![cfg(target_os = "android")]

use image::DynamicImage;
use jni::objects::{GlobalRef, JByteArray, JIntArray, JObject, JObjectArray, JString, JValue};
use jni::{JNIEnv, JavaVM};
use lumen_core::{ExecutionPreference, LumenConfig, LumenPaths, MediaMetadata, Result as LumenResult};
use lumen_media::{set_media_hooks, MediaHooks};
use lumen_ui::{
    add_watched_dir_impl, add_watched_dirs_batch, init_ui, shutdown_ui,
    start_background_scan_all, start_background_services, MainWindow, PlatformBridge, UiContext,
};
use parking_lot::Mutex;
use slint::ComponentHandle;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

struct AndroidHandle {
    vm: JavaVM,
    activity: GlobalRef,
}

impl AndroidHandle {
    fn with_env<T>(&self, f: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>) -> Result<T, String>) -> Result<T, String> {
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

struct AndroidPlatformBridge {
    handle: Arc<AndroidHandle>,
}

impl AndroidPlatformBridge {
    fn call_void_with_path(&self, method: &str, path: &Path) -> Result<(), String> {
        let p = path.to_string_lossy().into_owned();
        self.handle.with_env(|env, act| {
            let jpath = env
                .new_string(&p)
                .map_err(|e| format!("JNI new_string failed: {e}"))?;
            env.call_method(act, method, "(Ljava/lang/String;)V", &[JValue::Object(&jpath)])
                .map_err(|e| format!("{method} failed: {e}"))?;
            Ok(())
        })
    }

    fn get_public_media_dirs(&self) -> Vec<PathBuf> {
        self.handle
            .with_env(|env, act| {
                let val = env
                    .call_method(act, "getPublicMediaDirs", "()[Ljava/lang/String;", &[])
                    .map_err(|e| format!("getPublicMediaDirs failed: {e}"))?;
                let obj = val.l().map_err(|e| format!("JNI l() failed: {e}"))?;
                if obj.is_null() {
                    return Ok(Vec::new());
                }
                let arr = JObjectArray::from(obj);
                let len = env.get_array_length(&arr).map_err(|e| e.to_string())?;
                let mut out = Vec::new();
                for i in 0..len {
                    let elem = env.get_object_array_element(&arr, i).map_err(|e| e.to_string())?;
                    if !elem.is_null() {
                        let s: String = env
                            .get_string(&JString::from(elem))
                            .map_err(|e| e.to_string())?
                            .into();
                        out.push(PathBuf::from(s));
                    }
                }
                Ok(out)
            })
            .unwrap_or_default()
    }

    fn get_insets_dp(&self) -> [f32; 5] {
        self.handle
            .with_env(|env, act| {
                let val = env
                    .call_method(act, "getInsetsDp", "()[F", &[])
                    .map_err(|e| e.to_string())?;
                let obj = val.l().map_err(|e| e.to_string())?;
                if obj.is_null() {
                    return Ok([0.0; 5]);
                }
                let arr = jni::objects::JFloatArray::from(obj);
                let mut buf = [0.0f32; 5];
                let len = env.get_array_length(&arr).map_err(|e| e.to_string())?.min(5);
                env.get_float_array_region(&arr, 0, &mut buf[..len as usize])
                    .map_err(|e| e.to_string())?;
                Ok(buf)
            })
            .unwrap_or([0.0; 5])
    }

    fn request_insets_refresh(&self) {
        let _ = self.handle.with_env(|env, act| {
            env.call_method(act, "requestInsetsRefresh", "()V", &[])
                .map_err(|e| e.to_string())?;
            Ok(())
        });
    }
}

impl PlatformBridge for AndroidPlatformBridge {
    fn pick_folder(&self) -> Option<PathBuf> {
        let _ = self.handle.with_env(|env, act| {
            env.call_method(act, "openFolderPicker", "()V", &[])
                .map_err(|e| e.to_string())?;
            Ok(())
        });
        None
    }

    fn copy_image(
        &self,
        path: &Path,
        _width: u32,
        _height: u32,
        _rgba: Vec<u8>,
    ) -> Result<(), String> {
        self.call_void_with_path("copyImageToClipboard", path)
    }

    fn share_file(&self, path: &Path) -> Result<(), String> {
        self.call_void_with_path("shareFile", path)
    }

    fn open_external(&self, path: &Path) -> Result<(), String> {
        self.call_void_with_path("openExternal", path)
    }

    fn trash_file(&self, path: &Path) -> Result<(), String> {
        let p = path.to_string_lossy().into_owned();
        self.handle.with_env(|env, act| {
            let jpath = env.new_string(&p).map_err(|e| e.to_string())?;
            let ok = env
                .call_method(act, "trashFile", "(Ljava/lang/String;)Z", &[JValue::Object(&jpath)])
                .map_err(|e| format!("trashFile failed: {e}"))?
                .z()
                .map_err(|e| e.to_string())?;
            if ok {
                Ok(())
            } else {
                Err("Android refused or canceled moving file to Trash.".into())
            }
        })
    }

    fn is_android(&self) -> bool {
        true
    }

    fn has_media_permission(&self) -> bool {
        self.handle
            .with_env(|env, act| {
                env.call_method(act, "hasMediaPermission", "()Z", &[])
                    .map_err(|e| e.to_string())?
                    .z()
                    .map_err(|e| e.to_string())
            })
            .unwrap_or(false)
    }

    fn request_media_permission(&self) {
        let _ = self.handle.with_env(|env, act| {
            env.call_method(act, "requestMediaPermission", "()V", &[])
                .map_err(|e| e.to_string())?;
            Ok(())
        });
    }
}

struct AndroidMediaHooks {
    handle: Arc<AndroidHandle>,
}

impl AndroidMediaHooks {
    fn decode_png_bytes(&self, method: &str, args: impl FnOnce(&mut JNIEnv<'_>, &JObject<'_>) -> Result<Vec<u8>, String>) -> Option<LumenResult<DynamicImage>> {
        let res = self.handle.with_env(args);
        match res {
            Ok(bytes) if !bytes.is_empty() => Some(
                image::load_from_memory_with_format(&bytes, image::ImageFormat::Png).map_err(|e| {
                    lumen_core::LumenError::MediaDecode {
                        path: PathBuf::from(method),
                        message: format!("Android PNG decode failed: {e}"),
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
                    .call_method(act, "probeVideo", "(Ljava/lang/String;)[I", &[JValue::Object(&jpath)])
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
            let arr = JByteArray::from(obj);
            env.convert_byte_array(arr).map_err(|e| e.to_string())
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
        while frames.len() < max_frames && (t < dur_us || frames.is_empty()) {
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
                let arr = JByteArray::from(obj);
                env.convert_byte_array(arr).map_err(|e| e.to_string())
            }) {
                frames.push(img);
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
            let arr = JByteArray::from(obj);
            env.convert_byte_array(arr).map_err(|e| e.to_string())
        })
    }
}

struct AppState {
    window: slint::Weak<MainWindow>,
    ctx: Arc<UiContext>,
    bridge: Arc<AndroidPlatformBridge>,
}

static APP_STATE: OnceLock<Mutex<Option<AppState>>> = OnceLock::new();

fn app_state() -> &'static Mutex<Option<AppState>> {
    APP_STATE.get_or_init(|| Mutex::new(None))
}

fn apply_insets(window: &MainWindow, insets: [f32; 5]) {
    window.set_safe_top(insets[0].max(0.0));
    window.set_safe_bottom(insets[1].max(0.0));
    window.set_safe_left(insets[2].max(0.0));
    window.set_safe_right(insets[3].max(0.0));
    window.set_ime_bottom(insets[4].max(0.0));
}

#[unsafe(no_mangle)]
fn android_main(app: slint::android::AndroidApp) {
    let data_root = app
        .internal_data_path()
        .unwrap_or_else(|| PathBuf::from("/data/user/0/io.lumen.app/files"));
    let paths = LumenPaths::from_root(&data_root);
    let _ = paths.ensure_dirs();

    slint::android::init(app.clone()).expect("failed to initialize Slint Android backend");

    // SAFETY: AndroidApp guarantees valid JavaVM and Activity jobject pointers for the app lifetime.
    let vm = unsafe { JavaVM::from_raw(app.vm_as_ptr() as *mut _) }
        .expect("failed to obtain JavaVM from AndroidApp");
    let activity_ref = {
        let env = vm.attach_current_thread().expect("JNI attach failed");
        let raw_act = unsafe { JObject::from_raw(app.activity_as_ptr() as *mut _) };
        let global = env.new_global_ref(&raw_act).expect("global ref failed");
        std::mem::forget(raw_act);
        global
    };
    let handle = Arc::new(AndroidHandle {
        vm,
        activity: activity_ref,
    });

    set_media_hooks(Arc::new(AndroidMediaHooks {
        handle: handle.clone(),
    }));

    let bridge = Arc::new(AndroidPlatformBridge { handle });
    let mut config = LumenConfig::load_or_default(&paths.config_file()).unwrap_or_default();
    if config.default_execution_provider == ExecutionPreference::WebGpuThenCpu {
        config.default_execution_provider = ExecutionPreference::Auto;
    }
    if config.watched_dirs.is_empty() && bridge.has_media_permission() {
        config.watched_dirs = bridge.get_public_media_dirs();
        let _ = config.save(&paths.config_file());
    }

    let (window, ctx) = init_ui(
        paths.db_file(),
        paths.cache_dir.clone(),
        paths.config_file(),
        config,
        bridge.clone(),
    )
    .expect("failed to initialize Lumen UI");

    apply_insets(&window, bridge.get_insets_dp());
    let has_perm = bridge.has_media_permission();
    window.set_media_permission_granted(has_perm);

    *app_state().lock() = Some(AppState {
        window: window.as_weak(),
        ctx: ctx.clone(),
        bridge: bridge.clone(),
    });

    // Re-request WindowInsets now that APP_STATE is ready to receive nativeOnInsetsChanged.
    bridge.request_insets_refresh();

    start_background_services(window.as_weak(), ctx.clone(), has_perm);
    let _ = window.run();
    *app_state().lock() = None;
    shutdown_ui(&ctx);
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_lumen_app_MainActivity_nativeOnInsetsChanged(
    _env: JNIEnv<'_>,
    _class: JObject<'_>,
    top: f32,
    bottom: f32,
    left: f32,
    right: f32,
    ime_bottom: f32,
) {
    let weak_opt = app_state().lock().as_ref().map(|s| s.window.clone());
    if let Some(weak) = weak_opt {
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak.upgrade() {
                apply_insets(&w, [top, bottom, left, right, ime_bottom]);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_lumen_app_MainActivity_nativeOnPermissionResult(
    _env: JNIEnv<'_>,
    _class: JObject<'_>,
    granted: jni::sys::jboolean,
) {
    let granted = granted != 0;
    let payload = app_state()
        .lock()
        .as_ref()
        .map(|s| (s.window.clone(), s.ctx.clone(), s.bridge.clone()));
    if let Some((weak, ctx, bridge)) = payload {
        let _ = slint::invoke_from_event_loop(move || {
            if let Some(w) = weak.upgrade() {
                w.set_media_permission_granted(granted);
            }
            if granted {
                if ctx.config.lock().watched_dirs.is_empty() {
                    let dirs = bridge.get_public_media_dirs();
                    add_watched_dirs_batch(&weak, &ctx, &dirs);
                }
                start_background_scan_all(weak, ctx, false);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_lumen_app_MainActivity_nativeOnFolderPicked(
    mut env: JNIEnv<'_>,
    _class: JObject<'_>,
    path: JString<'_>,
) {
    let Ok(path_str) = env.get_string(&path).map(String::from) else {
        return;
    };
    let payload = app_state()
        .lock()
        .as_ref()
        .map(|s| (s.window.clone(), s.ctx.clone()));
    if let Some((weak, ctx)) = payload {
        let _ = slint::invoke_from_event_loop(move || {
            add_watched_dir_impl(&weak, &ctx, &path_str);
        });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_lumen_app_MainActivity_nativeTriggerRescan(
    _env: JNIEnv<'_>,
    _class: JObject<'_>,
) {
    let payload = app_state()
        .lock()
        .as_ref()
        .map(|s| (s.window.clone(), s.ctx.clone()));
    if let Some((weak, ctx)) = payload {
        if !ctx.config.lock().watched_dirs.is_empty() {
            start_background_scan_all(weak, ctx, true);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_io_lumen_app_MainActivity_nativeOnBackPressed(
    _env: JNIEnv<'_>,
    _class: JObject<'_>,
) -> jni::sys::jboolean {
    let weak_opt = app_state().lock().as_ref().map(|s| s.window.clone());
    let Some(weak) = weak_opt else {
        return 0;
    };
    let handled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let handled2 = handled.clone();
    if slint::invoke_from_event_loop(move || {
        if let Some(w) = weak.upgrade() {
            handled2.store(w.invoke_handle_back(), std::sync::atomic::Ordering::Release);
        }
        let _ = tx.send(());
    })
    .is_err()
    {
        return 0;
    }
    let _ = rx.recv_timeout(std::time::Duration::from_millis(120));
    u8::from(handled.load(std::sync::atomic::Ordering::Acquire))
}
