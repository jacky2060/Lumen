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

/// Recommended intra-op thread count (`4..=8` for encoders, `2..=4` for lightweight models).
pub fn encoder_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(4, 8))
        .unwrap_or(4)
}
