use lumen_core::ExecutionPreference;
use lumen_ml_api::{EmbeddingEngine, MultiVectorEmbeddingEngine, RgbFrame, SearchVerifier};
use lumen_ml_llama::{
    LlamaColQwen35Engine, LlamaD1OmniVerifier, LlamaEmbeddingGemma2Engine, LlamaPplxLateEngine,
};
use std::path::Path;

fn load_rgb(rel: &str) -> RgbFrame {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
    let img = image::open(&path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()))
        .to_rgb8();
    let (w, h) = img.dimensions();
    RgbFrame::new(w, h, img.into_raw()).unwrap()
}

fn maxsim(q: &[f32], q_tokens: usize, d: &[f32], d_tokens: usize, dim: usize) -> f32 {
    let mut sum = 0.0f32;
    for qi in 0..q_tokens {
        let qr = &q[qi * dim..(qi + 1) * dim];
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_tokens {
            let dr = &d[di * dim..(di + 1) * dim];
            let dot: f32 = qr.iter().zip(dr.iter()).map(|(a, b)| a * b).sum();
            if dot > best {
                best = dot;
            }
        }
        sum += best;
    }
    sum
}

#[test]
#[ignore = "requires local GGUF weights under /home/jacky/AI/Models and dist/wikimedia-demo"]
fn smoke_colqwen35_gguf_parity() {
    let model = Path::new("/home/jacky/AI/Models/colqwen3.5-4.5B-v3-GGUF/colqwen3.5-4.5B-v3-q4_k_m-headbf16.gguf");
    let mmproj = Path::new("/home/jacky/AI/Models/colqwen3.5-4.5B-v3-GGUF/mmproj-colqwen3.5-4.5B-v3-q8_0.gguf");
    assert!(model.exists() && mmproj.exists());

    let eng = LlamaColQwen35Engine::load_from_paths(model, mmproj, ExecutionPreference::WebGpuThenCpu, 384).unwrap();
    let (dim, q) = eng.embed_query_tokens("yummy food").unwrap();
    assert_eq!(dim, 320);
    let q_n = q.len() / dim;
    assert!(q_n >= 11, "expected query + pad tokens, got {q_n}");

    let cake = eng.embed_image_tokens(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg")).unwrap();
    let sign = eng.embed_image_tokens(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg")).unwrap();
    assert_eq!(cake.dim, 320);
    assert_eq!((cake.grid_w * cake.grid_h) as usize, cake.tokens.len() / 320);
    let s_cake = maxsim(&q, q_n, &cake.tokens, cake.tokens.len() / dim, dim);
    let s_sign = maxsim(&q, q_n, &sign.tokens, sign.tokens.len() / dim, dim);
    eprintln!("ColQwen3.5 GGUF: ep={} cake={s_cake:.3} ({}x{}) sign={s_sign:.3} ({}x{})",
        eng.descriptor().active_ep, cake.grid_w, cake.grid_h, sign.grid_w, sign.grid_h);
    assert!(s_cake > s_sign, "expected cake ({s_cake}) > sign ({s_sign})");
}

#[test]
#[ignore = "requires pplx-embed-v2-late-0.6b GGUF weights (set PPLX_GGUF_DIR) and dist/wikimedia-demo"]
fn smoke_pplx_late_gguf_parity() {
    let dir = std::env::var("PPLX_GGUF_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::PathBuf::from("/home/jacky/AI/Models/pplx-embed-v2-late-0.6b-GGUF")
        });
    let model = dir.join("pplx-late-Q8_0.gguf");
    let mmproj = dir.join("pplx-late-mmproj-Q8_0.gguf");
    assert!(model.exists() && mmproj.exists(), "missing weights under {}", dir.display());

    let eng = LlamaPplxLateEngine::load_from_paths(&model, &mmproj, ExecutionPreference::WebGpuThenCpu, 384).unwrap();
    assert_eq!(eng.query_pad_tokens(), 0);
    let (dim, q) = eng.embed_query_tokens("yummy food").unwrap();
    assert_eq!(dim, 128);
    let q_n = q.len() / dim;
    assert!(q_n >= 3, "expected [Q] + query tokens, got {q_n}");

    let cake = eng.embed_image_tokens(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg")).unwrap();
    let sign = eng.embed_image_tokens(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg")).unwrap();
    assert_eq!(cake.dim, 128);
    assert_eq!((cake.grid_w * cake.grid_h) as usize, cake.tokens.len() / 128);
    let s_cake = maxsim(&q, q_n, &cake.tokens, cake.tokens.len() / dim, dim);
    let s_sign = maxsim(&q, q_n, &sign.tokens, sign.tokens.len() / dim, dim);
    eprintln!(
        "pplx-late-0.6b GGUF: ep={} cake={s_cake:.3} ({}x{}) sign={s_sign:.3} ({}x{})",
        eng.descriptor().active_ep,
        cake.grid_w,
        cake.grid_h,
        sign.grid_w,
        sign.grid_h
    );
    assert!(s_cake > s_sign, "expected cake ({s_cake}) > sign ({s_sign})");
}

#[test]
#[ignore = "requires local GGUF weights under /home/jacky/AI/Models and dist/wikimedia-demo"]
fn smoke_d1_omni_gguf_parity() {
    let model = Path::new("/home/jacky/AI/Models/LiquidAI/d1-Omni-2B-GGUF/d1-Omni-2B-Q8_0.gguf");
    let mmproj = Path::new("/home/jacky/AI/Models/LiquidAI/d1-Omni-2B-GGUF/mmproj-d1-Omni-2B-Q8_0.gguf");
    assert!(model.exists() && mmproj.exists());

    let ver = LlamaD1OmniVerifier::load_from_paths(model, mmproj, ExecutionPreference::WebGpuThenCpu).unwrap();
    let cake = ver.verify_candidate(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg"), "yummy food", None).unwrap();
    let sign = ver.verify_candidate(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg"), "yummy food", None).unwrap();
    eprintln!("d1-Omni-2B GGUF: ep={} cake={:.4} sign={:.4}", ver.active_ep(), cake.p_yes, sign.p_yes);
    assert!(cake.p_yes > 0.70, "expected cake > 0.70, got {}", cake.p_yes);
    assert!(sign.p_yes < 0.25, "expected sign < 0.25, got {}", sign.p_yes);
}

#[test]
#[ignore = "requires local GGUF weights under /home/jacky/AI/Models and dist/wikimedia-demo"]
fn smoke_eg2_gguf_parity() {
    let model = Path::new("/home/jacky/AI/Models/Embedding/embeddinggemma-2-Q8_0.gguf");
    let mmproj = Path::new("/home/jacky/AI/Models/Embedding/mmproj-BF16-embeddinggemma-2.gguf");
    assert!(model.exists() && mmproj.exists());

    let eng = LlamaEmbeddingGemma2Engine::load_from_paths(model, mmproj, ExecutionPreference::WebGpuThenCpu).unwrap();
    let q = eng.embed_text("yummy food").unwrap();
    assert_eq!(q.len(), 768);
    let cake = eng.embed_image(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg")).unwrap();
    let sign = eng.embed_image(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg")).unwrap();
    let s_cake: f32 = q.iter().zip(cake.iter()).map(|(a, b)| a * b).sum();
    let s_sign: f32 = q.iter().zip(sign.iter()).map(|(a, b)| a * b).sum();
    eprintln!("EG2 GGUF: ep={} cake={s_cake:.4} sign={s_sign:.4}", eng.descriptor().active_ep);
    assert!(s_cake > s_sign, "expected cake ({s_cake}) > sign ({s_sign})");
}

#[test]
#[ignore = "requires local GGUF weights under /home/jacky/AI/Models and dist/wikimedia-demo"]
fn smoke_eg2_gguf_video_parity() {
    use std::time::Instant;
    let model = Path::new("/home/jacky/AI/Models/Embedding/embeddinggemma-2-Q8_0.gguf");
    let mmproj = Path::new("/home/jacky/AI/Models/Embedding/mmproj-BF16-embeddinggemma-2.gguf");
    assert!(model.exists() && mmproj.exists());

    let cake_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg");
    let sign_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg");
    let resize_uniform = |p: &Path| -> RgbFrame {
        let img = image::open(p)
            .unwrap()
            .resize_exact(512, 384, image::imageops::FilterType::Triangle)
            .to_rgb8();
        RgbFrame::new(512, 384, img.into_raw()).unwrap()
    };
    let cake_f = resize_uniform(&cake_path);
    let sign_f = resize_uniform(&sign_path);
    let frames_12: Vec<RgbFrame> = (0..12).map(|_| cake_f.clone()).collect();
    let sign_frames_6: Vec<RgbFrame> = (0..6).map(|_| sign_f.clone()).collect();
    let frames_20: Vec<RgbFrame> = (0..20).map(|i| if i % 2 == 0 { cake_f.clone() } else { sign_f.clone() }).collect();

    let eng = LlamaEmbeddingGemma2Engine::load_from_paths(model, mmproj, ExecutionPreference::WebGpuThenCpu).unwrap();
    let q_food = eng.embed_text("yummy food").unwrap();

    // 1. Single-pass 12 uniform frames (must fit inside n_ubatch=4096 at 280 tokens/frame).
    let t0 = Instant::now();
    let v12 = eng.embed_video(&frames_12).unwrap();
    let dt12 = t0.elapsed();
    let norm12: f32 = v12.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm12 - 1.0).abs() < 1e-3, "expected unit norm, got {norm12}");

    let v_sign = eng.embed_video(&sign_frames_6).unwrap();
    let s_cake: f32 = q_food.iter().zip(v12.iter()).map(|(a, b)| a * b).sum();
    let s_sign: f32 = q_food.iter().zip(v_sign.iter()).map(|(a, b)| a * b).sum();

    // Compare against single-image embedding of the same uniform frame.
    let t1 = Instant::now();
    let v1 = eng.embed_image(&cake_f).unwrap();
    let dt1 = t1.elapsed();
    let cos_12_vs_1: f32 = v12.iter().zip(v1.iter()).map(|(a, b)| a * b).sum();

    // 2. Window fallback: 20 frames exceed n_ubatch=4096 and must split cleanly.
    let t2 = Instant::now();
    let v20 = eng.embed_video(&frames_20).unwrap();
    let dt20 = t2.elapsed();
    let norm20: f32 = v20.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm20 - 1.0).abs() < 1e-3, "expected unit norm for 20-frame fallback, got {norm20}");

    eprintln!(
        "EG2 video: ep={} 12f={:.2}s ({:.0}ms/f) 1f={:.2}s cake={s_cake:.4} sign={s_sign:.4} cos(12f,1f)={cos_12_vs_1:.4} 20f_windowed={:.2}s",
        eng.descriptor().active_ep,
        dt12.as_secs_f64(),
        dt12.as_secs_f64() * 1000.0 / 12.0,
        dt1.as_secs_f64(),
        dt20.as_secs_f64(),
    );
    assert!(s_cake > s_sign, "expected cake video ({s_cake}) > sign video ({s_sign})");
}

#[test]
#[ignore = "requires local GGUF weights under /home/jacky/AI/Models and dist/wikimedia-demo"]
fn smoke_stripped_mmproj_parity() {
    use lumen_ml_ort::strip_gguf_audio_encoder_in_place;
    let tmp = std::env::temp_dir().join("lumen-strip-smoke");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. EG2 BF16 mmproj strip + Vulkan parity
    let eg2_src = Path::new("/home/jacky/AI/Models/Embedding/mmproj-BF16-embeddinggemma-2.gguf");
    let eg2_dst = tmp.join("mmproj-eg2-vision.gguf");
    std::fs::copy(eg2_src, &eg2_dst).unwrap();
    let eg2_stats = strip_gguf_audio_encoder_in_place(&eg2_dst).unwrap().unwrap();
    eprintln!(
        "Stripped EG2 mmproj: {:.1} MB -> {:.1} MB (removed {} tensors, kept {})",
        eg2_stats.original_bytes as f64 / 1e6,
        eg2_stats.stripped_bytes as f64 / 1e6,
        eg2_stats.removed_tensors,
        eg2_stats.kept_tensors
    );
    let eg2 = LlamaEmbeddingGemma2Engine::load_from_paths(
        Path::new("/home/jacky/AI/Models/Embedding/embeddinggemma-2-Q8_0.gguf"),
        &eg2_dst,
        ExecutionPreference::WebGpuThenCpu,
    )
    .unwrap();
    let q = eg2.embed_text("yummy food").unwrap();
    let cake = eg2.embed_image(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg")).unwrap();
    let sign = eg2.embed_image(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg")).unwrap();
    let s_cake: f32 = q.iter().zip(cake.iter()).map(|(a, b)| a * b).sum();
    let s_sign: f32 = q.iter().zip(sign.iter()).map(|(a, b)| a * b).sum();
    eprintln!("EG2 stripped: ep={} cake={s_cake:.4} sign={s_sign:.4}", eg2.descriptor().active_ep);
    assert!((s_cake - 0.6311).abs() < 0.002, "EG2 cake drift: {s_cake}");
    assert!((s_sign - 0.6013).abs() < 0.002, "EG2 sign drift: {s_sign}");
    drop(eg2);

    // 2. d1-Omni Q8_0 mmproj strip + Vulkan parity
    let d1_src = Path::new("/home/jacky/AI/Models/LiquidAI/d1-Omni-2B-GGUF/mmproj-d1-Omni-2B-Q8_0.gguf");
    let d1_dst = tmp.join("mmproj-d1-vision.gguf");
    std::fs::copy(d1_src, &d1_dst).unwrap();
    let d1_stats = strip_gguf_audio_encoder_in_place(&d1_dst).unwrap().unwrap();
    eprintln!(
        "Stripped d1-Omni mmproj: {:.1} MB -> {:.1} MB (removed {} tensors, kept {})",
        d1_stats.original_bytes as f64 / 1e6,
        d1_stats.stripped_bytes as f64 / 1e6,
        d1_stats.removed_tensors,
        d1_stats.kept_tensors
    );
    let d1 = LlamaD1OmniVerifier::load_from_paths(
        Path::new("/home/jacky/AI/Models/LiquidAI/d1-Omni-2B-GGUF/d1-Omni-2B-Q8_0.gguf"),
        &d1_dst,
        ExecutionPreference::WebGpuThenCpu,
    )
    .unwrap();
    let dc = d1.verify_candidate(&load_rgb("dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg"), "yummy food", None).unwrap();
    let ds = d1.verify_candidate(&load_rgb("dist/wikimedia-demo/Signs/Bar-neon-sign-11291208084Hn6.jpg"), "yummy food", None).unwrap();
    eprintln!("d1-Omni stripped: ep={} cake={:.4} sign={:.4}", d1.active_ep(), dc.p_yes, ds.p_yes);
    assert!((dc.p_yes - 0.9312).abs() < 0.005, "d1 cake drift: {}", dc.p_yes);
    assert!((ds.p_yes - 0.0809).abs() < 0.005, "d1 sign drift: {}", ds.p_yes);
    let _ = std::fs::remove_dir_all(&tmp);
}
