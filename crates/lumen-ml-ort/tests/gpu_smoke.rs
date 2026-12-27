//! Manual WebGPU smoke test against local ONNX bundles (Intel Arc / ORT 1.31.0+webgpu).
//!
//! Run with:
//!   cargo test -p lumen-ml-ort --test gpu_smoke -- --ignored --nocapture

use lumen_core::ExecutionPreference;
use lumen_ml_api::{MultiVectorEmbeddingEngine, RgbFrame, SearchVerifier};
use lumen_ml_ort::{ColQwen35Engine, D1Verifier};
use std::path::Path;
use std::time::Instant;

fn load_rgb(path: &Path) -> RgbFrame {
    let py = "/home/jacky/.gemini/antigravity-cli/brain/0a31c622-5388-47b9-87a0-a8985ee9fcb7/scratch/ml-venv/bin/python";
    let raw = std::process::Command::new(py)
        .args([
            "-c",
            &format!(
                "from PIL import Image; import sys; im=Image.open({:?}).convert('RGB'); sys.stdout.buffer.write(f'{{im.width}} {{im.height}}\\n'.encode()); sys.stdout.buffer.write(im.tobytes())",
                path.to_string_lossy()
            ),
        ])
        .output()
        .expect("python3 PIL decode failed");
    assert!(raw.status.success(), "PIL decode failed: {}", String::from_utf8_lossy(&raw.stderr));
    let nl = raw.stdout.iter().position(|&b| b == b'\n').unwrap();
    let header = std::str::from_utf8(&raw.stdout[..nl]).unwrap();
    let mut parts = header.split_whitespace();
    let w: u32 = parts.next().unwrap().parse().unwrap();
    let h: u32 = parts.next().unwrap().parse().unwrap();
    RgbFrame::new(w, h, raw.stdout[nl + 1..].to_vec()).unwrap()
}

#[test]
#[ignore]
fn smoke_d1_webgpu_intel_arc() {
    let dir = Path::new("/home/jacky/AI/Models/d1-2B-ONNX");
    assert!(dir.exists(), "missing {}", dir.display());

    let t0 = Instant::now();
    let verifier = D1Verifier::load_from_hf_dir(dir, ExecutionPreference::WebGpuThenCpu)
        .expect("D1Verifier load failed");
    println!("d1 loaded in {:.2}s (ep={})", t0.elapsed().as_secs_f32(), verifier.active_ep());

    let burger = load_rgb(Path::new("/home/jacky/Dev/Lumen/dist/wikimedia-demo/Food/Big_Mac_hamburger.jpg"));
    let sign = load_rgb(Path::new("/home/jacky/Dev/Lumen/dist/wikimedia-demo/Signs/Light-sign-typography-lighting_24298939656_cropped_2_.jpg"));

    let t1 = Instant::now();
    let s_burger = verifier.verify_candidate(&burger, "yummy food", Some((1, 1))).unwrap();
    println!("burger 'yummy food': {:?} in {:.2}s", s_burger, t1.elapsed().as_secs_f32());

    let t2 = Instant::now();
    let s_burger_cached = verifier.verify_candidate(&burger, "coffee", Some((1, 1))).unwrap();
    println!("burger 'coffee' (cached vis): {:?} in {:.2}s", s_burger_cached, t2.elapsed().as_secs_f32());

    let t3 = Instant::now();
    let s_sign = verifier.verify_candidate(&sign, "yummy food", Some((2, 1))).unwrap();
    println!("thank-you sign 'yummy food': {:?} in {:.2}s", s_sign, t3.elapsed().as_secs_f32());

    assert!(s_burger.score > 0.75, "expected burger high score, got {}", s_burger.score);
    assert!(s_sign.score < 0.30, "expected thank-you sign low score, got {}", s_sign.score);
}

#[test]
#[ignore]
fn smoke_colqwen35_webgpu_intel_arc() {
    let dir = Path::new("/home/jacky/AI/Models/colqwen3.5-4.5B-v3-ONNX");
    assert!(dir.exists(), "missing {}", dir.display());

    let t0 = Instant::now();
    let engine = ColQwen35Engine::load_from_dir(dir, ExecutionPreference::WebGpuThenCpu, true)
        .expect("ColQwen35Engine load failed");
    println!("colqwen35 loaded in {:.2}s (ep={})", t0.elapsed().as_secs_f32(), engine.descriptor().active_ep);

    let cake = load_rgb(Path::new("/home/jacky/Dev/Lumen/dist/wikimedia-demo/Food/Apple_cake_with_vanilla_ice_cream_2.jpg"));
    let bridge = load_rgb(Path::new("/home/jacky/Dev/Lumen/dist/wikimedia-demo/Cities/Sz_chenyi_Chain_Bridge_in_Budapest_at_night.jpg"));

    let tq = Instant::now();
    let (dim, q_food) = engine.embed_query_tokens("yummy food").unwrap();
    println!("query 'yummy food': dim={dim} toks={} in {:.2}s", q_food.len() / dim, tq.elapsed().as_secs_f32());

    let ti = Instant::now();
    let d_cake = engine.embed_image_tokens(&cake).unwrap();
    println!("cake: {}x{} ({} toks) in {:.2}s", d_cake.grid_h, d_cake.grid_w, d_cake.tokens.len() / dim, ti.elapsed().as_secs_f32());

    let tb = Instant::now();
    let d_bridge = engine.embed_image_tokens(&bridge).unwrap();
    println!("bridge: {}x{} ({} toks) in {:.2}s", d_bridge.grid_h, d_bridge.grid_w, d_bridge.tokens.len() / dim, tb.elapsed().as_secs_f32());

    let maxsim = |q: &[f32], d: &[f32]| -> f32 {
        let ql = q.len() / dim;
        let dl = d.len() / dim;
        let mut total = 0.0f32;
        for qi in 0..ql {
            let mut best = f32::NEG_INFINITY;
            for di in 0..dl {
                let s: f32 = (0..dim).map(|k| q[qi * dim + k] * d[di * dim + k]).sum();
                if s > best { best = s; }
            }
            total += best;
        }
        total
    };
    let sc_cake = maxsim(&q_food, &d_cake.tokens);
    let sc_bridge = maxsim(&q_food, &d_bridge.tokens);
    println!("MaxSim('yummy food'): cake={sc_cake:.4} bridge={sc_bridge:.4}");
    assert!(sc_cake > sc_bridge, "cake ({sc_cake}) should outscore bridge ({sc_bridge}) for 'yummy food'");
}
