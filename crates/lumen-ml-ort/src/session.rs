use lumen_core::ExecutionPreference;
use lumen_ml_api::MlError;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::path::Path;
use std::sync::OnceLock;

/// Process-wide ORT environment shared across all sessions.
pub fn shared_env() -> Result<&'static Environment, MlError> {
    static ENV: OnceLock<Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("lumen")
        .build()
        .map_err(|e| MlError::Runtime(format!("failed to initialize ORT environment: {e}")))?;
    Ok(ENV.get_or_init(|| env))
}

/// Builds an ONNX Runtime session using the requested execution preference,
/// falling back cleanly to CPU when WebGPU is unavailable or fails initialization.
/// Returns `(session, active_ep_name)`.
#[cfg_attr(not(feature = "webgpu"), allow(unused_variables))]
pub fn create_session(
    model_path: &Path,
    preference: ExecutionPreference,
    intra_threads: usize,
) -> Result<(Session, &'static str), MlError> {
    if !model_path.exists() {
        return Err(MlError::ModelNotAvailable(model_path.display().to_string()));
    }
    let threads = intra_threads.clamp(1, 16);

    #[cfg(feature = "webgpu")]
    let try_webgpu = if cfg!(target_os = "android") {
        // Opt-in only on Android: Auto defaults to XNNPACK for stability.
        preference == ExecutionPreference::WebGpuThenCpu
    } else {
        matches!(preference, ExecutionPreference::WebGpuThenCpu | ExecutionPreference::Auto)
    };
    #[cfg(feature = "webgpu")]
    if try_webgpu {
        match build_with_webgpu(model_path, threads) {
            Ok(session) => {
                tracing::info!(model = %model_path.display(), ep = "webgpu", "loaded ORT session");
                return Ok((session, "webgpu"));
            }
            Err(err) => {
                tracing::warn!(
                    model = %model_path.display(),
                    error = %err,
                    "WebGPU EP unavailable or failed; falling back to CPU/XNNPACK EP"
                );
            }
        }
    }

    #[cfg(feature = "xnnpack")]
    if matches!(preference, ExecutionPreference::Auto | ExecutionPreference::WebGpuThenCpu) {
        match build_with_xnnpack(model_path, threads) {
            Ok(session) => {
                tracing::info!(model = %model_path.display(), ep = "xnnpack", "loaded ORT session");
                return Ok((session, "xnnpack"));
            }
            Err(err) => {
                tracing::warn!(
                    model = %model_path.display(),
                    error = %err,
                    "XNNPACK EP unavailable or failed; falling back to CPU EP"
                );
            }
        }
    }

    let session = build_cpu_only(model_path, threads)?;
    tracing::info!(model = %model_path.display(), ep = "cpu", "loaded ORT session");
    Ok((session, "cpu"))
}

#[cfg(feature = "xnnpack")]
fn build_with_xnnpack(model_path: &Path, threads: usize) -> Result<Session, MlError> {
    use ort::ep::XNNPACK;
    let env = shared_env()?;
    // Per ORT XNNPACK docs, keep intra_op threads = 1 and disable spinning so XNNPACK owns the pool.
    let ep = XNNPACK::default()
        .with_intra_op_num_threads(std::num::NonZeroUsize::new(threads).unwrap())
        .build();
    Session::builder(env)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_intra_threads(1)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_execution_providers([ep])
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .commit_from_file(model_path)
        .map_err(|e| MlError::Runtime(e.to_string()))
}

#[cfg(feature = "webgpu")]
fn build_with_webgpu(model_path: &Path, threads: usize) -> Result<Session, MlError> {
    use ort::ep::WebGPU;
    let env = shared_env()?;
    Session::builder(env)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_intra_threads(threads)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_execution_providers([WebGPU::default().build()])
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .commit_from_file(model_path)
        .map_err(|e| MlError::Runtime(e.to_string()))
}

fn build_cpu_only(model_path: &Path, threads: usize) -> Result<Session, MlError> {
    let env = shared_env()?;
    Session::builder(env)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .with_intra_threads(threads)
        .map_err(|e| MlError::Runtime(e.to_string()))?
        .commit_from_file(model_path)
        .map_err(|e| MlError::Runtime(e.to_string()))
}

/// Probes whether the WebGPU execution provider can execute `f16` kernels on the active GPU.
/// Cached process-wide so the check runs at most once per process when an `f16` graph is loaded.
#[cfg(feature = "webgpu")]
pub fn webgpu_supports_f16() -> bool {
    static SUPPORTS_F16: OnceLock<bool> = OnceLock::new();
    *SUPPORTS_F16.get_or_init(|| {
        use ort::ep::WebGPU;
        use ort::value::Tensor;

        const PROBE_ONNX: &[u8] = include_bytes!("../assets/probe_f16.onnx");
        let run_probe = || -> Result<(), MlError> {
            let env = shared_env()?;
            let mut session = Session::builder(env)
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level1)
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .with_intra_threads(1)
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .with_execution_providers([WebGPU::default().build()])
                .map_err(|e| MlError::Runtime(e.to_string()))?
                .commit_from_memory(PROBE_ONNX)
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let x = Tensor::from_array(([1usize], vec![1.0f32]))
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            let _ = session
                .run(ort::inputs!["x" => x])
                .map_err(|e| MlError::Runtime(e.to_string()))?;
            Ok(())
        };

        match run_probe() {
            Ok(()) => {
                tracing::info!("WebGPU f16 probe succeeded");
                true
            }
            Err(err) => {
                if cfg!(target_os = "linux") {
                    tracing::warn!(
                        error = %err,
                        "WebGPU device lacks shader-f16 support; fp16 graphs will run on CPU (AMD Polaris/GCN4 users can opt into radv_enable_float16_gfx8=true)"
                    );
                } else {
                    tracing::warn!(
                        error = %err,
                        "WebGPU device lacks shader-f16 support; fp16 graphs will run on CPU"
                    );
                }
                false
            }
        }
    })
}

/// Fallback when compiled without the `webgpu` feature.
#[cfg(not(feature = "webgpu"))]
pub fn webgpu_supports_f16() -> bool {
    false
}

/// Best-effort physical CPU core count (deduplicating SMT/Hyper-Threading siblings on Linux).
pub fn physical_core_count() -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Some(count) = linux_physical_core_count() {
        return count.max(1);
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .max(1)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_physical_core_count() -> Option<usize> {
    use std::collections::HashSet;
    let mut cores = HashSet::new();
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else { continue };
        let Some(rest) = name_str.strip_prefix("cpu") else { continue };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let path = entry.path();
        if let Ok(online) = std::fs::read_to_string(path.join("online")) {
            if online.trim() == "0" {
                continue;
            }
        }
        let topo = path.join("topology");
        let pkg = std::fs::read_to_string(topo.join("physical_package_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())?;
        let core = std::fs::read_to_string(topo.join("core_id"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())?;
        cores.insert((pkg, core));
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Recommended intra-op thread count for heavy encoders (`physical_cores.clamp(1, 8)`).
pub fn encoder_thread_count() -> usize {
    physical_core_count().clamp(1, 8)
}

/// Recommended intra-op thread count for lightweight models (`physical_cores.clamp(1, 4)`).
pub fn lightweight_thread_count() -> usize {
    physical_core_count().clamp(1, 4)
}

/// Resolves an optional user thread override, falling back to `default_fn`.
pub fn resolve_intra_threads(user_override: Option<usize>, max_threads: usize) -> usize {
    match user_override {
        Some(n) if n > 0 => n.clamp(1, 16),
        _ => physical_core_count().clamp(1, max_threads),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_counts_respect_physical_bounds() {
        let phys = physical_core_count();
        assert!(phys >= 1);
        let enc = encoder_thread_count();
        let light = lightweight_thread_count();
        assert!((1..=8).contains(&enc));
        assert!((1..=4).contains(&light));
        assert!(light <= enc);
        assert_eq!(resolve_intra_threads(Some(3), 8), 3);
        assert_eq!(resolve_intra_threads(Some(0), 8), enc);
    }
}
