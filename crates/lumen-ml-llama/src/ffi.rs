use lumen_core::ExecutionPreference;
use lumen_ml_api::{MlError, RgbFrame};
use parking_lot::Mutex;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::ptr::{self, NonNull};

#[repr(C)]
struct LumenLlamaEngineRaw {
    _private: [u8; 0],
}

#[repr(C)]
struct LumenLlamaParams {
    model_path: *const c_char,
    mmproj_path: *const c_char,
    n_gpu_layers: i32,
    n_ctx: i32,
    n_batch: i32,
    n_ubatch: i32,
    n_threads: i32,
    flash_attn: i32,
    embeddings: i32,
    pooling_type: i32,
    image_max_tokens: i32,
    image_min_tokens: i32,
    mmproj_use_gpu: i32,
}

#[repr(C)]
struct LumenLlamaEmbResult {
    data: *mut f32,
    n_tokens: i32,
    n_embd_out: i32,
    vis_start: i32,
    vis_count: i32,
    grid_w: i32,
    grid_h: i32,
}

#[repr(C)]
struct LumenLlamaRgbImage {
    rgb: *const u8,
    width: u32,
    height: u32,
}

#[repr(C)]
pub struct D1RawResult {
    pub p_noul: f32,
    pub logit_yes: f32,
    pub logit_no: f32,
    pub temperature: f32,
}

unsafe extern "C" {
    fn lumen_llama_backend_init();
    fn lumen_llama_has_gpu() -> i32;
    fn lumen_llama_load(
        params: *const LumenLlamaParams,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut LumenLlamaEngineRaw;
    fn lumen_llama_free(eng: *mut LumenLlamaEngineRaw);
    fn lumen_llama_embd_out(eng: *const LumenLlamaEngineRaw) -> i32;
    fn lumen_llama_used_gpu(eng: *const LumenLlamaEngineRaw) -> i32;
    fn lumen_llama_n_ubatch(eng: *const LumenLlamaEngineRaw) -> i32;
    fn lumen_llama_embed_text(
        eng: *mut LumenLlamaEngineRaw,
        text: *const c_char,
        out: *mut LumenLlamaEmbResult,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn lumen_llama_embed_image_rgb(
        eng: *mut LumenLlamaEngineRaw,
        prefix: *const c_char,
        suffix: *const c_char,
        rgb: *const u8,
        width: u32,
        height: u32,
        out: *mut LumenLlamaEmbResult,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn lumen_llama_embed_images_rgb(
        eng: *mut LumenLlamaEngineRaw,
        prefix: *const c_char,
        suffix: *const c_char,
        images: *const LumenLlamaRgbImage,
        n_images: usize,
        is_video: i32,
        out: *mut LumenLlamaEmbResult,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn lumen_llama_verify_lfm3_d1_rgb(
        eng: *mut LumenLlamaEngineRaw,
        query: *const c_char,
        rgb: *const u8,
        width: u32,
        height: u32,
        out: *mut D1RawResult,
        err: *mut c_char,
        err_len: usize,
    ) -> i32;
    fn lumen_llama_free_emb(out: *mut LumenLlamaEmbResult);
}

fn err_buf_to_string(buf: &[u8]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned()
}

pub fn has_gpu_backend() -> bool {
    unsafe {
        lumen_llama_backend_init();
        lumen_llama_has_gpu() != 0
    }
}

pub fn resolve_use_gpu(ep: ExecutionPreference) -> bool {
    if ep == ExecutionPreference::CpuOnly {
        return false;
    }
    has_gpu_backend()
}

pub(crate) enum EmbedImagesError {
    TooManyTokens,
    Other(MlError),
}

pub struct EmbOutput {
    pub data: Vec<f32>,
    pub n_tokens: usize,
    pub n_embd_out: usize,
    pub vis_start: Option<usize>,
    pub vis_count: usize,
    pub grid_w: u32,
    pub grid_h: u32,
}

pub struct EngineConfig<'a> {
    pub model_path: &'a Path,
    pub mmproj_path: Option<&'a Path>,
    pub use_gpu: bool,
    pub n_ctx: i32,
    pub n_batch: i32,
    pub n_ubatch: i32,
    pub n_threads: i32,
    pub embeddings: bool,
    pub pooling_type: i32,
    pub image_max_tokens: i32,
}

struct SendPtr(NonNull<LumenLlamaEngineRaw>);
unsafe impl Send for SendPtr {}

impl Drop for SendPtr {
    fn drop(&mut self) {
        unsafe {
            lumen_llama_free(self.0.as_ptr());
        }
    }
}

pub struct LlamaEngine {
    inner: Mutex<SendPtr>,
    active_ep: String,
    n_embd_out: usize,
}

impl LlamaEngine {
    pub fn load(cfg: EngineConfig<'_>) -> Result<Self, MlError> {
        let model_c = CString::new(cfg.model_path.to_string_lossy().as_bytes())
            .map_err(|e| MlError::InvalidInput(format!("invalid model_path: {e}")))?;
        let mmproj_c = match cfg.mmproj_path {
            Some(p) => Some(
                CString::new(p.to_string_lossy().as_bytes())
                    .map_err(|e| MlError::InvalidInput(format!("invalid mmproj_path: {e}")))?,
            ),
            None => None,
        };

        let gpu_layers = if cfg.use_gpu { 99 } else { 0 };
        let params = LumenLlamaParams {
            model_path: model_c.as_ptr(),
            mmproj_path: mmproj_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            n_gpu_layers: gpu_layers,
            n_ctx: cfg.n_ctx,
            n_batch: cfg.n_batch,
            n_ubatch: cfg.n_ubatch,
            n_threads: cfg.n_threads,
            flash_attn: 1,
            embeddings: if cfg.embeddings { 1 } else { 0 },
            pooling_type: cfg.pooling_type,
            image_max_tokens: cfg.image_max_tokens,
            image_min_tokens: 0,
            mmproj_use_gpu: if cfg.use_gpu { 1 } else { 0 },
        };

        let mut err = [0u8; 512];
        let raw = unsafe {
            lumen_llama_load(&params, err.as_mut_ptr() as *mut c_char, err.len())
        };
        let nn = NonNull::new(raw)
            .ok_or_else(|| MlError::Runtime(format!("llama load failed: {}", err_buf_to_string(&err))))?;
        let n_embd_out = unsafe { lumen_llama_embd_out(nn.as_ptr()) }.max(0) as usize;
        let used_gpu = unsafe { lumen_llama_used_gpu(nn.as_ptr()) } != 0;
        let active_ep = if used_gpu {
            if cfg!(target_os = "macos") {
                "metal"
            } else {
                "vulkan"
            }
        } else {
            "cpu"
        }
        .to_string();

        Ok(Self {
            inner: Mutex::new(SendPtr(nn)),
            active_ep,
            n_embd_out,
        })
    }

    pub fn active_ep(&self) -> &str {
        &self.active_ep
    }

    pub fn n_embd_out(&self) -> usize {
        self.n_embd_out
    }

    pub fn n_ubatch(&self) -> usize {
        let guard = self.inner.lock();
        unsafe { lumen_llama_n_ubatch(guard.0.as_ptr()) }.max(0) as usize
    }

    pub fn embed_text(&self, text: &str) -> Result<EmbOutput, MlError> {
        let text_c = CString::new(text)
            .map_err(|e| MlError::InvalidInput(format!("text contains NUL: {e}")))?;
        let mut out = LumenLlamaEmbResult {
            data: ptr::null_mut(),
            n_tokens: 0,
            n_embd_out: 0,
            vis_start: -1,
            vis_count: 0,
            grid_w: 0,
            grid_h: 0,
        };
        let mut err = [0u8; 512];
        let guard = self.inner.lock();
        let rc = unsafe {
            lumen_llama_embed_text(
                guard.0.as_ptr(),
                text_c.as_ptr(),
                &mut out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            unsafe { lumen_llama_free_emb(&mut out) };
            return Err(MlError::Runtime(format!(
                "llama embed_text failed ({rc}): {}",
                err_buf_to_string(&err)
            )));
        }
        Ok(copy_and_free_emb(out))
    }

    pub fn embed_image(
        &self,
        prefix: &str,
        suffix: &str,
        rgb: &RgbFrame,
    ) -> Result<EmbOutput, MlError> {
        let prefix_c = CString::new(prefix)
            .map_err(|e| MlError::InvalidInput(format!("prefix contains NUL: {e}")))?;
        let suffix_c = CString::new(suffix)
            .map_err(|e| MlError::InvalidInput(format!("suffix contains NUL: {e}")))?;
        let mut out = LumenLlamaEmbResult {
            data: ptr::null_mut(),
            n_tokens: 0,
            n_embd_out: 0,
            vis_start: -1,
            vis_count: 0,
            grid_w: 0,
            grid_h: 0,
        };
        let mut err = [0u8; 512];
        let guard = self.inner.lock();
        let rc = unsafe {
            lumen_llama_embed_image_rgb(
                guard.0.as_ptr(),
                prefix_c.as_ptr(),
                suffix_c.as_ptr(),
                rgb.data.as_ptr(),
                rgb.width,
                rgb.height,
                &mut out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            unsafe { lumen_llama_free_emb(&mut out) };
            return Err(MlError::Runtime(format!(
                "llama embed_image failed ({rc}): {}",
                err_buf_to_string(&err)
            )));
        }
        Ok(copy_and_free_emb(out))
    }

    pub(crate) fn embed_images(
        &self,
        prefix: &str,
        suffix: &str,
        frames: &[RgbFrame],
        is_video: bool,
    ) -> Result<EmbOutput, EmbedImagesError> {
        if frames.is_empty() {
            return Err(EmbedImagesError::Other(MlError::InvalidInput(
                "empty image slice".into(),
            )));
        }
        let prefix_c = CString::new(prefix).map_err(|e| {
            EmbedImagesError::Other(MlError::InvalidInput(format!("prefix contains NUL: {e}")))
        })?;
        let suffix_c = CString::new(suffix).map_err(|e| {
            EmbedImagesError::Other(MlError::InvalidInput(format!("suffix contains NUL: {e}")))
        })?;
        let raw_imgs: Vec<LumenLlamaRgbImage> = frames
            .iter()
            .map(|f| LumenLlamaRgbImage {
                rgb: f.data.as_ptr(),
                width: f.width,
                height: f.height,
            })
            .collect();
        let mut out = LumenLlamaEmbResult {
            data: ptr::null_mut(),
            n_tokens: 0,
            n_embd_out: 0,
            vis_start: -1,
            vis_count: 0,
            grid_w: 0,
            grid_h: 0,
        };
        let mut err = [0u8; 512];
        let guard = self.inner.lock();
        let rc = unsafe {
            lumen_llama_embed_images_rgb(
                guard.0.as_ptr(),
                prefix_c.as_ptr(),
                suffix_c.as_ptr(),
                raw_imgs.as_ptr(),
                raw_imgs.len(),
                if is_video { 1 } else { 0 },
                &mut out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            unsafe { lumen_llama_free_emb(&mut out) };
            let msg = err_buf_to_string(&err);
            if rc == -10 {
                return Err(EmbedImagesError::TooManyTokens);
            }
            return Err(EmbedImagesError::Other(MlError::Runtime(format!(
                "llama embed_images failed ({rc}): {msg}"
            ))));
        }
        Ok(copy_and_free_emb(out))
    }

    pub fn verify_lfm3_d1(&self, query: &str, rgb: &RgbFrame) -> Result<D1RawResult, MlError> {
        let query_c = CString::new(query)
            .map_err(|e| MlError::InvalidInput(format!("query contains NUL: {e}")))?;
        let mut out = D1RawResult {
            p_noul: 0.0,
            logit_yes: 0.0,
            logit_no: 0.0,
            temperature: 1.0,
        };
        let mut err = [0u8; 512];
        let guard = self.inner.lock();
        let rc = unsafe {
            lumen_llama_verify_lfm3_d1_rgb(
                guard.0.as_ptr(),
                query_c.as_ptr(),
                rgb.data.as_ptr(),
                rgb.width,
                rgb.height,
                &mut out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if rc != 0 {
            return Err(MlError::Runtime(format!(
                "llama verify_lfm3_d1 failed ({rc}): {}",
                err_buf_to_string(&err)
            )));
        }
        Ok(out)
    }
}

fn copy_and_free_emb(mut out: LumenLlamaEmbResult) -> EmbOutput {
    let n_tokens = out.n_tokens.max(0) as usize;
    let n_embd_out = out.n_embd_out.max(0) as usize;
    let len = n_tokens * n_embd_out;
    let data = if !out.data.is_null() && len > 0 {
        unsafe { std::slice::from_raw_parts(out.data, len).to_vec() }
    } else {
        Vec::new()
    };
    let vis_start = (out.vis_start >= 0).then_some(out.vis_start as usize);
    let vis_count = out.vis_count.max(0) as usize;
    let grid_w = out.grid_w.max(0) as u32;
    let grid_h = out.grid_h.max(0) as u32;
    unsafe { lumen_llama_free_emb(&mut out) };
    EmbOutput {
        data,
        n_tokens,
        n_embd_out,
        vis_start,
        vis_count,
        grid_w,
        grid_h,
    }
}
