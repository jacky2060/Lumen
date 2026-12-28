//! Manual WebGPU smoke test against local ONNX bundles (Intel Arc / ORT 1.31.0+webgpu).
//!
//! Configure paths via environment variables:
//!   LUMEN_D1_MODEL_DIR=/path/to/d1-2B-ONNX \
//!   LUMEN_COLQWEN_MODEL_DIR=/path/to/colqwen3.5-4.5B-v3-ONNX \
//!   LUMEN_DEMO_DIR=/path/to/wikimedia-demo \
//!   cargo test -p lumen-ml-ort --test gpu_smoke -- --ignored --nocapture

use lumen_core::{ExecutionPreference, SearchEngineKind};
use lumen_ml_api::{MultiVectorEmbeddingEngine, RgbFrame, SearchVerifier};
use lumen_ml_ort::{open_embedding_engine, ColQwen35Engine, D1Verifier, ModelManager};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn env_path(var: &str) -> PathBuf {
    let raw = std::env::var(var)
        .unwrap_or_else(|_| panic!("set {var} to run this ignored GPU smoke test"));
    let p = PathBuf::from(raw);
    assert!(p.exists(), "{var} path does not exist: {}", p.display());
    p
}

fn demo_dir() -> PathBuf {
    if let Ok(raw) = std::env::var("LUMEN_DEMO_DIR") {
        let p = PathBuf::from(raw);
        assert!(p.exists(), "LUMEN_DEMO_DIR path does not exist: {}", p.display());
        return p;
    }
    let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../dist/wikimedia-demo");
    assert!(
        fallback.exists(),
        "missing {}; set LUMEN_DEMO_DIR to run this test",
        fallback.display()
    );
    fallback
}

fn load_rgb(path: &Path) -> RgbFrame {
    let img = image::open(path)
        .unwrap_or_else(|e| panic!("failed to decode {}: {e}", path.display()))
        .to_rgb8();
    let (w, h) = img.dimensions();
    RgbFrame::new(w, h, img.into_raw()).unwrap()
}

#[test]
#[ignore]
fn smoke_d1_webgpu_intel_arc() {
    let dir = env_path("LUMEN_D1_MODEL_DIR");
    let demo = demo_dir();

    let t0 = Instant::now();
    let verifier = D1Verifier::load_from_hf_dir(&dir, ExecutionPreference::WebGpuThenCpu)
        .expect("D1Verifier load failed");
    println!(
        "d1 loaded in {:.2}s (ep={})",
        t0.elapsed().as_secs_f32(),
        verifier.active_ep()
    );

    let burger = load_rgb(&demo.join("Food/Big_Mac_hamburger.jpg"));
    let sign = load_rgb(&demo.join("Signs/Light-sign-typography-lighting_24298939656_cropped_2_.jpg"));

    let t1 = Instant::now();
    let s_burger = verifier
        .verify_candidate(&burger, "yummy food", Some((1, 1)))
        .unwrap();
    println!(
        "burger 'yummy food': {:?} in {:.2}s",
        s_burger,
        t1.elapsed().as_secs_f32()
    );

    let t2 = Instant::now();
    let s_burger_cached = verifier
        .verify_candidate(&burger, "coffee", Some((1, 1)))
        .unwrap();
    println!(
        "burger 'coffee' (cached vis): {:?} in {:.2}s",
        s_burger_cached,
        t2.elapsed().as_secs_f32()
    );

    let t3 = Instant::now();
    let s_sign = verifier
        .verify_candidate(&sign, "yummy food", Some((2, 1)))
        .unwrap();
    println!(
        "thank-you sign 'yummy food': {:?} in {:.2}s",
        s_sign,
        t3.elapsed().as_secs_f32()
    );

    assert!(
        s_burger.score > 0.75,
        "expected burger high score, got {}",
        s_burger.score
    );
    assert!(
        s_sign.score < 0.30,
        "expected thank-you sign low score, got {}",
        s_sign.score
    );
}

#[test]
#[ignore]
fn smoke_colqwen35_webgpu_intel_arc() {
    let dir = env_path("LUMEN_COLQWEN_MODEL_DIR");
    let demo = demo_dir();

    let t0 = Instant::now();
    let engine = ColQwen35Engine::load_from_dir(&dir, ExecutionPreference::WebGpuThenCpu, true)
        .expect("ColQwen35Engine load failed");
    println!(
        "colqwen35 loaded in {:.2}s (ep={})",
        t0.elapsed().as_secs_f32(),
        engine.descriptor().active_ep
    );

    let cake = load_rgb(&demo.join("Food/Apple_cake_with_vanilla_ice_cream_2.jpg"));
    let bridge = load_rgb(&demo.join("Cities/Sz_chenyi_Chain_Bridge_in_Budapest_at_night.jpg"));

    let tq = Instant::now();
    let (dim, q_food) = engine.embed_query_tokens("yummy food").unwrap();
    println!(
        "query 'yummy food': dim={dim} toks={} in {:.2}s",
        q_food.len() / dim,
        tq.elapsed().as_secs_f32()
    );

    let ti = Instant::now();
    let d_cake = engine.embed_image_tokens(&cake).unwrap();
    println!(
        "cake: {}x{} ({} toks) in {:.2}s",
        d_cake.grid_h,
        d_cake.grid_w,
        d_cake.tokens.len() / dim,
        ti.elapsed().as_secs_f32()
    );

    let tb = Instant::now();
    let d_bridge = engine.embed_image_tokens(&bridge).unwrap();
    println!(
        "bridge: {}x{} ({} toks) in {:.2}s",
        d_bridge.grid_h,
        d_bridge.grid_w,
        d_bridge.tokens.len() / dim,
        tb.elapsed().as_secs_f32()
    );

    let maxsim = |q: &[f32], d: &[f32]| -> f32 {
        let ql = q.len() / dim;
        let dl = d.len() / dim;
        let mut total = 0.0f32;
        for qi in 0..ql {
            let mut best = f32::NEG_INFINITY;
            for di in 0..dl {
                let s: f32 = (0..dim).map(|k| q[qi * dim + k] * d[di * dim + k]).sum();
                if s > best {
                    best = s;
                }
            }
            total += best;
        }
        total
    };
    let sc_cake = maxsim(&q_food, &d_cake.tokens);
    let sc_bridge = maxsim(&q_food, &d_bridge.tokens);
    println!("MaxSim('yummy food'): cake={sc_cake:.4} bridge={sc_bridge:.4}");
    assert!(
        sc_cake > sc_bridge,
        "cake ({sc_cake}) should outscore bridge ({sc_bridge}) for 'yummy food'"
    );
}

#[test]
#[ignore]
fn smoke_siglip2_patch32_w8a8() {
    let models_dir = env_path("LUMEN_MODELS_DIR");
    let demo = demo_dir();
    let mgr = ModelManager::new(models_dir).expect("ModelManager init failed");
    let engine = open_embedding_engine(
        &mgr,
        SearchEngineKind::Siglip2Patch32W8A8,
        ExecutionPreference::WebGpuThenCpu,
        &BTreeMap::new(),
        true,
    )
    .expect("Siglip2Patch32Engine load failed");

    assert_eq!(engine.descriptor().stored_dim, 768);
    assert_eq!(engine.descriptor().active_ep, "cpu");

    let cake = load_rgb(&demo.join("Food/Apple_cake_with_vanilla_ice_cream_2.jpg"));
    let sign = load_rgb(&demo.join("Signs/Light-sign-typography-lighting_24298939656_cropped_2_.jpg"));

    let q_en = engine.embed_text("yummy food").unwrap();
    let q_uk = engine.embed_text("смачна їжа").unwrap();
    let d_cake = engine.embed_image(&cake).unwrap();
    let d_sign = engine.embed_image(&sign).unwrap();
    let v_cake = engine.embed_video(&[cake.clone(), cake]).unwrap();

    for (name, vec) in [
        ("q_en", &q_en),
        ("q_uk", &q_uk),
        ("d_cake", &d_cake),
        ("d_sign", &d_sign),
        ("v_cake", &v_cake),
    ] {
        assert_eq!(vec.len(), 768, "{name} dim mismatch");
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "{name} not normalized: {norm}");
    }

    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() };
    let en_cake = dot(&q_en, &d_cake);
    let en_sign = dot(&q_en, &d_sign);
    let uk_cake = dot(&q_uk, &d_cake);
    let uk_sign = dot(&q_uk, &d_sign);
    println!("SigLIP2 p32-256 w8a8 (ep={}): EN cake={en_cake:.4} sign={en_sign:.4} | UK cake={uk_cake:.4} sign={uk_sign:.4}", engine.descriptor().active_ep);
    assert!(en_cake > en_sign, "EN cake ({en_cake}) should outscore sign ({en_sign})");
    assert!(uk_cake > uk_sign, "UK cake ({uk_cake}) should outscore sign ({uk_sign})");
}
