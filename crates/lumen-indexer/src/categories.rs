use lumen_core::{Result, SearchEngineKind};
use lumen_ml_api::{EmbeddingEngine, MlError};
use lumen_ml_preprocess::l2_normalize;
use lumen_store::{LumenStore, StoredCategory, VectorIndex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const ENSEMBLE_BATCH_CHUNK: usize = 16;

fn default_true() -> bool {
    true
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> std::result::Result<(), MlError> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        Err(MlError::Cancelled)
    } else {
        Ok(())
    }
}

/// Default built-in smart categories seeded into SQLite.
pub const BUILTIN_CATEGORIES: &[(&str, &str, &str, f32)] = &[
    (
        "cat-screenshots",
        "Screenshots",
        "screenshot, app interface, phone screen, desktop window",
        0.50,
    ),
    (
        "cat-documents",
        "Documents",
        "document, receipt, invoice, printed page, paper text",
        0.50,
    ),
    (
        "cat-nature",
        "Nature",
        "forest, mountain, landscape, trees, lake, sunset",
        0.50,
    ),
    (
        "cat-food",
        "Food",
        "food, meal, dish, restaurant plate, dessert, coffee",
        0.50,
    ),
    (
        "cat-animals",
        "Animals",
        "dog, cat, pet, bird, wildlife animal",
        0.50,
    ),
    (
        "cat-vehicles",
        "Vehicles",
        "car, truck, motorcycle, bicycle, train, airplane",
        0.50,
    ),
    (
        "cat-night",
        "Night",
        "night sky, dark street lights, city at night, moonlight",
        0.50,
    ),
];

/// ReFra's 6 prompt templates for category text ensembling.
pub const CATEGORY_PROMPT_TEMPLATES: &[&str] = &[
    "a photo of {}.",
    "a picture of {}.",
    "an image of {}.",
    "a close-up photo of {}.",
    "a photo showing {}.",
    "a phone photo of {}.",
];

/// Fixed 15-category anchor bank used for background mean subtraction.
/// Kept fixed regardless of which categories the user creates, edits, or removes.
pub const CATEGORY_BANK_TERMS: &[(&str, &str)] = &[
    (
        "Nature",
        "nature, landscape, forest, trees, plants, flowers, garden, outdoor scenery",
    ),
    (
        "Animals",
        "animals, pets, dogs, cats, wildlife, birds, fish, zoo",
    ),
    (
        "People",
        "people, portrait, selfie, group photo, family, friends, faces",
    ),
    (
        "Food",
        "food, meal, dish, cooking, restaurant, cuisine, eating, dinner, lunch",
    ),
    (
        "Travel",
        "travel, vacation, trip, tourism, landmark, monument, sightseeing, adventure",
    ),
    (
        "Architecture",
        "architecture, building, house, city, urban, skyline, structure, interior design",
    ),
    (
        "Art",
        "art, painting, drawing, sculpture, museum, gallery, creative, artistic",
    ),
    (
        "Sports",
        "sports, fitness, exercise, gym, athletics, game, match, competition",
    ),
    (
        "Events",
        "event, party, celebration, wedding, birthday, concert, festival, gathering",
    ),
    (
        "Documents",
        "document, text, paper, screenshot, receipt, letter, form, certificate",
    ),
    (
        "Vehicles",
        "car, vehicle, motorcycle, bike, transport, automobile, truck, boat",
    ),
    (
        "Night",
        "night, dark, stars, moon, nighttime, evening, lights, city at night",
    ),
    (
        "Beach",
        "beach, ocean, sea, coast, sand, waves, tropical, seaside, summer",
    ),
    (
        "Mountains",
        "mountain, hiking, peak, summit, alpine, hills, climbing, trail",
    ),
    (
        "Sunset",
        "sunset, sunrise, golden hour, sky, dusk, dawn, colorful sky",
    ),
];

pub const CONFUSER_LAMBDA: f32 = 0.25;

#[derive(Debug, Clone, Copy)]
struct EngineCalibration {
    default_slope: f32,
    user_base_threshold: f32,
    user_slope: f32,
    use_joined_for_user: bool,
}

fn engine_calibration(kind: SearchEngineKind) -> EngineCalibration {
    match kind {
        SearchEngineKind::ClipVitB32 => EngineCalibration {
            default_slope: 0.027_178_816,
            user_base_threshold: 0.040_541_467,
            user_slope: 0.027_178_816,
            use_joined_for_user: false,
        },
        SearchEngineKind::EmbeddingGemma2 | SearchEngineKind::EmbeddingGemma2Gguf => EngineCalibration {
            default_slope: 0.034_731_045,
            user_base_threshold: 0.048_195_645,
            user_slope: 0.057_794_23,
            use_joined_for_user: true,
        },
        SearchEngineKind::Siglip2NaflexBaseInt8 | SearchEngineKind::Siglip2Patch32W8A8 => {
            EngineCalibration {
                default_slope: 0.035,
                user_base_threshold: 0.035,
                user_slope: 0.045,
                use_joined_for_user: false,
            }
        }
        SearchEngineKind::ColQwen35
        | SearchEngineKind::ColQwen35Gguf
        | SearchEngineKind::PplxEmbedV2LateGguf => EngineCalibration {
            default_slope: 0.035,
            user_base_threshold: 0.035,
            user_slope: 0.045,
            use_joined_for_user: false,
        },
    }
}

/// Maps a category's calibrated `(base_threshold, slope)` and Lumen's sensitivity slider `[0.0, 1.0]`.
/// Preserves Lumen's slider direction: higher sensitivity => lower threshold (more inclusive),
/// with the default `0.50` landing directly on the calibrated `base_threshold`.
pub fn calibrated_threshold(base_threshold: f32, slope: f32, sensitivity: f32) -> f32 {
    let s = sensitivity.clamp(0.0, 1.0);
    base_threshold - (s - 0.50) * slope
}

/// Backwards-compatible generic threshold helper centered around `0.0` relative bank-subtracted score.
pub fn calibration_threshold(kind: SearchEngineKind, sensitivity: f32) -> f32 {
    let cal = engine_calibration(kind);
    calibrated_threshold(cal.user_base_threshold, cal.user_slope, sensitivity)
}

#[derive(Debug, Clone, Copy)]
struct BuiltinCalibration {
    bank_key: Option<&'static str>,
    base_threshold: f32,
    confusers: &'static [&'static str],
}

fn builtin_calibration(kind: SearchEngineKind, cat: &StoredCategory) -> Option<BuiltinCalibration> {
    if cat.is_custom {
        return None;
    }
    let kind = match kind {
        SearchEngineKind::EmbeddingGemma2Gguf => SearchEngineKind::EmbeddingGemma2,
        SearchEngineKind::Siglip2Patch32W8A8 => SearchEngineKind::Siglip2NaflexBaseInt8,
        other => other,
    };
    match (kind, cat.id.as_str(), cat.name.as_str()) {
        // Per-engine thresholds calibrated via bank-subtracted sweep on dist/wikimedia-demo.
        // Nature
        (SearchEngineKind::ClipVitB32, "cat-nature", _)
        | (SearchEngineKind::ClipVitB32, _, "Nature") => Some(BuiltinCalibration {
            bank_key: Some("Nature"),
            base_threshold: 0.0107,
            confusers: &["Food", "Art"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-nature", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Nature") => Some(BuiltinCalibration {
            bank_key: Some("Nature"),
            base_threshold: 0.0184,
            confusers: &["Animals", "Food"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-nature", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Nature") => Some(BuiltinCalibration {
            bank_key: Some("Nature"),
            base_threshold: 0.025,
            confusers: &["Animals", "Food"],
        }),

        // Animals
        (SearchEngineKind::ClipVitB32, "cat-animals", _)
        | (SearchEngineKind::ClipVitB32, _, "Animals") => Some(BuiltinCalibration {
            bank_key: Some("Animals"),
            base_threshold: 0.0054,
            confusers: &["Food", "Nature"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-animals", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Animals") => Some(BuiltinCalibration {
            bank_key: Some("Animals"),
            base_threshold: 0.0186,
            confusers: &["Food", "Nature"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-animals", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Animals") => Some(BuiltinCalibration {
            bank_key: Some("Animals"),
            base_threshold: 0.025,
            confusers: &["Food", "Nature"],
        }),

        // Food
        (SearchEngineKind::ClipVitB32, "cat-food", _)
        | (SearchEngineKind::ClipVitB32, _, "Food") => Some(BuiltinCalibration {
            bank_key: Some("Food"),
            base_threshold: 0.0346,
            confusers: &["Animals", "Architecture"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-food", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Food") => Some(BuiltinCalibration {
            bank_key: Some("Food"),
            base_threshold: 0.0207,
            confusers: &["Documents", "Architecture"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-food", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Food") => Some(BuiltinCalibration {
            bank_key: Some("Food"),
            base_threshold: 0.028,
            confusers: &["Documents", "Architecture"],
        }),

        // Documents
        (SearchEngineKind::ClipVitB32, "cat-documents", _)
        | (SearchEngineKind::ClipVitB32, _, "Documents") => Some(BuiltinCalibration {
            bank_key: Some("Documents"),
            base_threshold: 0.0408,
            confusers: &["Art", "People"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-documents", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Documents") => Some(BuiltinCalibration {
            bank_key: Some("Documents"),
            base_threshold: 0.0424,
            confusers: &["Art", "People"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-documents", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Documents") => Some(BuiltinCalibration {
            bank_key: Some("Documents"),
            base_threshold: 0.035,
            confusers: &["Art", "People"],
        }),

        // Vehicles
        (SearchEngineKind::ClipVitB32, "cat-vehicles", _)
        | (SearchEngineKind::ClipVitB32, _, "Vehicles") => Some(BuiltinCalibration {
            bank_key: Some("Vehicles"),
            base_threshold: 0.0175,
            confusers: &["Animals", "Architecture"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-vehicles", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Vehicles") => Some(BuiltinCalibration {
            bank_key: Some("Vehicles"),
            base_threshold: 0.0102,
            confusers: &["Architecture", "Art"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-vehicles", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Vehicles") => Some(BuiltinCalibration {
            bank_key: Some("Vehicles"),
            base_threshold: 0.025,
            confusers: &["Architecture", "Art"],
        }),

        // Night
        (SearchEngineKind::ClipVitB32, "cat-night", _)
        | (SearchEngineKind::ClipVitB32, _, "Night") => Some(BuiltinCalibration {
            bank_key: Some("Night"),
            base_threshold: 0.0471,
            confusers: &["Animals", "Vehicles"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-night", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Night") => Some(BuiltinCalibration {
            bank_key: Some("Night"),
            base_threshold: 0.0427,
            confusers: &["Vehicles", "Animals"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-night", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Night") => Some(BuiltinCalibration {
            bank_key: Some("Night"),
            base_threshold: 0.035,
            confusers: &["Vehicles", "Animals"],
        }),

        // Screenshots (kept separate from Documents; uses its own ensemble against the bank)
        (SearchEngineKind::ClipVitB32, "cat-screenshots", _)
        | (SearchEngineKind::ClipVitB32, _, "Screenshots") => Some(BuiltinCalibration {
            bank_key: None,
            base_threshold: 0.0405,
            confusers: &["Nature", "Animals", "Food"],
        }),
        (SearchEngineKind::EmbeddingGemma2, "cat-screenshots", _)
        | (SearchEngineKind::EmbeddingGemma2, _, "Screenshots") => Some(BuiltinCalibration {
            bank_key: None,
            base_threshold: 0.0482,
            confusers: &["Nature", "Animals", "Food"],
        }),
        (SearchEngineKind::Siglip2NaflexBaseInt8, "cat-screenshots", _)
        | (SearchEngineKind::Siglip2NaflexBaseInt8, _, "Screenshots") => Some(BuiltinCalibration {
            bank_key: None,
            base_threshold: 0.035,
            confusers: &["Nature", "Animals", "Food"],
        }),

        _ => None,
    }
}

fn category_bank_fingerprint() -> String {
    let mut h = Sha256::new();
    for tmpl in CATEGORY_PROMPT_TEMPLATES {
        h.update(tmpl.as_bytes());
        h.update([0]);
    }
    h.update([1]);
    for &(name, terms) in CATEGORY_BANK_TERMS {
        h.update(name.as_bytes());
        h.update([0]);
        h.update(terms.as_bytes());
        h.update([0]);
    }
    hex::encode(&h.finalize()[..8])
}

/// Shared anchor vectors for one embedding engine/revision/dimension.
/// Persisted to disk so cold-start rescans skip ~700+ text-encoder calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryAnchors {
    pub model_id: String,
    pub revision_tag: String,
    pub dim: usize,
    #[serde(default)]
    pub bank_fingerprint: String,
    pub bank_pooled: HashMap<String, Vec<f32>>,
    pub ensemble_bank: Vec<f32>,
    pub joined_bank: Option<Vec<f32>>,
    #[serde(default)]
    pub extra_pooled: HashMap<String, Vec<f32>>,
    #[serde(default = "default_true")]
    pub bank_complete: bool,
}

impl CategoryAnchors {
    pub fn matches_partial(&self, model_id: &str, revision_tag: &str, dim: usize) -> bool {
        self.model_id == model_id
            && self.revision_tag == revision_tag
            && self.dim == dim
            && self.bank_fingerprint == category_bank_fingerprint()
    }

    pub fn matches(&self, model_id: &str, revision_tag: &str, dim: usize) -> bool {
        self.bank_complete && self.matches_partial(model_id, revision_tag, dim)
    }

    pub fn bank_direction(&self, name: &str) -> Option<Vec<f32>> {
        let pooled = self.bank_pooled.get(name)?;
        Some(subtract_vec(pooled, &self.ensemble_bank))
    }

    pub fn load_from_file(path: &Path, model_id: &str, revision_tag: &str, dim: usize) -> Option<Self> {
        let parsed = Self::load_partial_from_file(path, model_id, revision_tag, dim)?;
        if parsed.bank_complete {
            Some(parsed)
        } else {
            None
        }
    }

    /// Loads any matching anchor file including incomplete checkpoints from an interrupted build.
    pub fn load_partial_from_file(
        path: &Path,
        model_id: &str,
        revision_tag: &str,
        dim: usize,
    ) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        let parsed: Self = serde_json::from_str(&raw).ok()?;
        if parsed.matches_partial(model_id, revision_tag, dim) {
            Some(parsed)
        } else {
            None
        }
    }

    pub fn save_to_file(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string(self)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

fn split_terms(search_terms: &str) -> Vec<&str> {
    search_terms
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect()
}

fn mean_vec(vectors: &[Vec<f32>]) -> Vec<f32> {
    let dim = vectors.first().map(|v| v.len()).unwrap_or(0);
    let mut out = vec![0.0f32; dim];
    if vectors.is_empty() || dim == 0 {
        return out;
    }
    for v in vectors {
        for (dst, &src) in out.iter_mut().zip(v.iter()) {
            *dst += src;
        }
    }
    let inv = 1.0 / vectors.len() as f32;
    for x in &mut out {
        *x *= inv;
    }
    out
}

fn pooled_vec(vectors: &[Vec<f32>]) -> Vec<f32> {
    l2_normalize(&mean_vec(vectors))
}

fn subtract_vec(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b.iter()).map(|(x, y)| x - y).collect()
}

fn ensemble_prompts(search_terms: &str) -> Vec<String> {
    let terms = split_terms(search_terms);
    let mut prompts = Vec::with_capacity(terms.len() * CATEGORY_PROMPT_TEMPLATES.len());
    for term in terms {
        if term.is_ascii() {
            for tmpl in CATEGORY_PROMPT_TEMPLATES {
                prompts.push(tmpl.replace("{}", term));
            }
        } else {
            // Avoid wrapping non-English custom terms in English prompt templates.
            prompts.push(term.to_string());
        }
    }
    if prompts.is_empty() {
        prompts.push(search_terms.to_string());
    }
    prompts
}

fn fit_embedding(mut v: Vec<f32>, target_dim: usize) -> Vec<f32> {
    if target_dim > 0 && target_dim < v.len() {
        v.truncate(target_dim);
    }
    l2_normalize(&v)
}

fn embed_fitted(
    engine: &dyn EmbeddingEngine,
    text: &str,
    target_dim: usize,
) -> std::result::Result<Vec<f32>, MlError> {
    Ok(fit_embedding(engine.embed_text(text)?, target_dim))
}

fn embed_ensemble_with_hooks(
    engine: &dyn EmbeddingEngine,
    search_terms: &str,
    target_dim: usize,
    cancel: Option<&AtomicBool>,
    on_step: &mut dyn FnMut(usize),
) -> std::result::Result<Vec<f32>, MlError> {
    let prompts = ensemble_prompts(search_terms);
    let mut vecs = Vec::with_capacity(prompts.len());
    for chunk in prompts.chunks(ENSEMBLE_BATCH_CHUNK) {
        check_cancelled(cancel)?;
        let refs: Vec<&str> = chunk.iter().map(|s| s.as_str()).collect();
        let rows = engine.embed_text_batch(&refs)?;
        for row in rows {
            vecs.push(fit_embedding(row, target_dim));
        }
        on_step(chunk.len());
    }
    Ok(pooled_vec(&vecs))
}

/// Computes the 15-category anchor bank using ReFra's 6 prompt templates.
pub fn build_category_anchors(
    engine: &dyn EmbeddingEngine,
    target_dim: usize,
) -> std::result::Result<CategoryAnchors, MlError> {
    let mut noop_progress = |_: usize, _: usize, _: &str| {};
    let mut noop_ckpt = |_: &CategoryAnchors| {};
    build_or_resume_category_anchors(
        engine,
        target_dim,
        None,
        None,
        &mut noop_progress,
        &mut noop_ckpt,
    )
}

/// Builds or resumes the 15-category anchor bank with batched text encoding, cancellation,
/// live prompt-level progress reporting, and per-category incremental checkpointing.
pub fn build_or_resume_category_anchors(
    engine: &dyn EmbeddingEngine,
    target_dim: usize,
    existing: Option<CategoryAnchors>,
    cancel: Option<&AtomicBool>,
    on_progress: &mut dyn FnMut(usize, usize, &str),
    on_checkpoint: &mut dyn FnMut(&CategoryAnchors),
) -> std::result::Result<CategoryAnchors, MlError> {
    let desc = engine.descriptor();
    let cal = engine_calibration(desc.engine_kind);
    let mut anchors = match existing {
        Some(a) if a.matches_partial(&desc.id.0, &desc.revision_tag.0, target_dim) => a,
        _ => CategoryAnchors {
            model_id: desc.id.0.clone(),
            revision_tag: desc.revision_tag.0.clone(),
            dim: target_dim,
            bank_fingerprint: category_bank_fingerprint(),
            bank_pooled: HashMap::with_capacity(CATEGORY_BANK_TERMS.len()),
            ensemble_bank: Vec::new(),
            joined_bank: None,
            extra_pooled: HashMap::new(),
            bank_complete: false,
        },
    };

    let mut total_steps = 0usize;
    for &(name, terms) in CATEGORY_BANK_TERMS {
        if !anchors.bank_pooled.contains_key(name) {
            total_steps += ensemble_prompts(terms).len();
        }
    }
    let need_joined = cal.use_joined_for_user && anchors.joined_bank.is_none();
    if need_joined {
        total_steps += CATEGORY_BANK_TERMS.len();
    }

    let mut done_steps = 0usize;
    let total_cats = CATEGORY_BANK_TERMS.len();
    for (ci, &(name, terms)) in CATEGORY_BANK_TERMS.iter().enumerate() {
        if anchors.bank_pooled.contains_key(name) {
            continue;
        }
        check_cancelled(cancel)?;
        let label = format!("Building anchors: {name} ({}/{total_cats})", ci + 1);
        on_progress(done_steps, total_steps, &label);
        let p = embed_ensemble_with_hooks(engine, terms, target_dim, cancel, &mut |n| {
            done_steps += n;
            on_progress(done_steps, total_steps, &label);
        })?;
        anchors.bank_pooled.insert(name.to_string(), p);
        anchors.bank_complete = false;
        on_checkpoint(&anchors);
    }

    let pooled_list: Vec<Vec<f32>> = CATEGORY_BANK_TERMS
        .iter()
        .filter_map(|&(name, _)| anchors.bank_pooled.get(name).cloned())
        .collect();
    anchors.ensemble_bank = mean_vec(&pooled_list);

    if need_joined {
        let mut joined = Vec::with_capacity(CATEGORY_BANK_TERMS.len());
        let label = "Building category baseline...";
        let term_refs: Vec<&str> = CATEGORY_BANK_TERMS.iter().map(|&(_, t)| t).collect();
        for chunk in term_refs.chunks(ENSEMBLE_BATCH_CHUNK) {
            check_cancelled(cancel)?;
            let rows = engine.embed_text_batch(chunk)?;
            for row in rows {
                joined.push(fit_embedding(row, target_dim));
            }
            done_steps += chunk.len();
            on_progress(done_steps, total_steps, label);
        }
        anchors.joined_bank = Some(mean_vec(&joined));
    }

    anchors.bank_complete = true;
    on_checkpoint(&anchors);
    Ok(anchors)
}

pub fn ensure_builtin_categories(store: &LumenStore) -> Result<()> {
    for &(id, name, terms, sens) in BUILTIN_CATEGORIES {
        // Don't overwrite existing user-tuned sensitivity if category already exists.
        if !store.list_categories()?.iter().any(|c| c.name == name) {
            store.upsert_category(Some(id), name, terms, sens, false)?;
        }
    }
    Ok(())
}

/// Evaluates all stored categories using precomputed bank-subtracted `CategoryAnchors`
/// and confuser penalties without re-running vision inference.
/// Mutates `anchors.extra_pooled` to cache non-bank category prompt ensembles (e.g. `cat-screenshots`
/// and user custom categories); returns `(summary, anchors_dirty)`.
pub fn rescore_categories_with_anchors(
    store: &LumenStore,
    engine: &dyn EmbeddingEngine,
    index: &VectorIndex,
    anchors: &mut CategoryAnchors,
) -> std::result::Result<(Vec<(StoredCategory, usize)>, bool), MlError> {
    let mut noop_progress = |_: usize, _: usize, _: &str| {};
    let mut noop_ckpt = |_: &CategoryAnchors| {};
    rescore_categories_with_anchors_ext(
        store,
        engine,
        index,
        anchors,
        None,
        &mut noop_progress,
        &mut noop_ckpt,
    )
}

/// Cancel-aware, progress-reporting, checkpointing category scorer over precomputed `CategoryAnchors`.
pub fn rescore_categories_with_anchors_ext(
    store: &LumenStore,
    engine: &dyn EmbeddingEngine,
    index: &VectorIndex,
    anchors: &mut CategoryAnchors,
    cancel: Option<&AtomicBool>,
    on_progress: &mut dyn FnMut(usize, usize, &str),
    on_checkpoint: &mut dyn FnMut(&CategoryAnchors),
) -> std::result::Result<(Vec<(StoredCategory, usize)>, bool), MlError> {
    let desc = engine.descriptor();
    let cal = engine_calibration(desc.engine_kind);
    let cats = store
        .list_categories()
        .map_err(|e| MlError::Runtime(e.to_string()))?;

    let mut total_steps = cats.len();
    for cat in &cats {
        let trimmed = cat.prompt_terms.trim();
        let needs_extra = if let Some(bc) = builtin_calibration(desc.engine_kind, cat) {
            bc.bank_key
                .and_then(|k| anchors.bank_pooled.get(k))
                .is_none()
                && !anchors.extra_pooled.contains_key(&format!("ens:{trimmed}"))
        } else if cal.use_joined_for_user && anchors.joined_bank.is_some() {
            !anchors.extra_pooled.contains_key(&format!("fit:{trimmed}"))
        } else {
            !anchors.extra_pooled.contains_key(&format!("ens:{trimmed}"))
        };
        if needs_extra {
            if !cal.use_joined_for_user
                || builtin_calibration(desc.engine_kind, cat).is_some()
                || anchors.joined_bank.is_none()
            {
                total_steps += ensemble_prompts(&cat.prompt_terms).len();
            } else {
                total_steps += 1;
            }
        }
    }

    let mut done_steps = 0usize;
    let mut dirty = false;
    let mut summary = Vec::with_capacity(cats.len());
    let total_cats = cats.len();

    for (ci, cat) in cats.into_iter().enumerate() {
        check_cancelled(cancel)?;
        let score_label = format!("Scoring {} ({}/{total_cats})", cat.name, ci + 1);
        let (target_vec, confusers, threshold) =
            if let Some(bc) = builtin_calibration(desc.engine_kind, &cat) {
                let target = if let Some(bank_key) = bc.bank_key {
                    match anchors.bank_direction(bank_key) {
                        Some(v) => v,
                        None => {
                            let cache_key = format!("ens:{}", cat.prompt_terms.trim());
                            let pooled = if let Some(v) = anchors.extra_pooled.get(&cache_key) {
                                v.clone()
                            } else {
                                let label = format!("Embedding {} ({}/{total_cats})", cat.name, ci + 1);
                                on_progress(done_steps, total_steps, &label);
                                let v = embed_ensemble_with_hooks(
                                    engine,
                                    &cat.prompt_terms,
                                    index.dim,
                                    cancel,
                                    &mut |n| {
                                        done_steps += n;
                                        on_progress(done_steps, total_steps, &label);
                                    },
                                )?;
                                anchors.extra_pooled.insert(cache_key, v.clone());
                                dirty = true;
                                on_checkpoint(anchors);
                                v
                            };
                            subtract_vec(&pooled, &anchors.ensemble_bank)
                        }
                    }
                } else {
                    let cache_key = format!("ens:{}", cat.prompt_terms.trim());
                    let pooled = if let Some(v) = anchors.extra_pooled.get(&cache_key) {
                        v.clone()
                    } else {
                        let label = format!("Embedding {} ({}/{total_cats})", cat.name, ci + 1);
                        on_progress(done_steps, total_steps, &label);
                        let v = embed_ensemble_with_hooks(
                            engine,
                            &cat.prompt_terms,
                            index.dim,
                            cancel,
                            &mut |n| {
                                done_steps += n;
                                on_progress(done_steps, total_steps, &label);
                            },
                        )?;
                        anchors.extra_pooled.insert(cache_key, v.clone());
                        dirty = true;
                        on_checkpoint(anchors);
                        v
                    };
                    subtract_vec(&pooled, &anchors.ensemble_bank)
                };
                let conf_vecs: Vec<Vec<f32>> = bc
                    .confusers
                    .iter()
                    .filter_map(|&name| anchors.bank_direction(name))
                    .collect();
                let thresh = calibrated_threshold(bc.base_threshold, cal.default_slope, cat.sensitivity);
                (target, conf_vecs, thresh)
            } else {
                let target = if cal.use_joined_for_user {
                    if let Some(ref jb) = anchors.joined_bank {
                        let cache_key = format!("fit:{}", cat.prompt_terms.trim());
                        let v = if let Some(c) = anchors.extra_pooled.get(&cache_key) {
                            c.clone()
                        } else {
                            check_cancelled(cancel)?;
                            let label = format!("Embedding {} ({}/{total_cats})", cat.name, ci + 1);
                            on_progress(done_steps, total_steps, &label);
                            let c = embed_fitted(engine, &cat.prompt_terms, index.dim)?;
                            done_steps += 1;
                            on_progress(done_steps, total_steps, &label);
                            anchors.extra_pooled.insert(cache_key, c.clone());
                            dirty = true;
                            on_checkpoint(anchors);
                            c
                        };
                        subtract_vec(&v, jb)
                    } else {
                        let cache_key = format!("ens:{}", cat.prompt_terms.trim());
                        let pooled = if let Some(c) = anchors.extra_pooled.get(&cache_key) {
                            c.clone()
                        } else {
                            let label = format!("Embedding {} ({}/{total_cats})", cat.name, ci + 1);
                            on_progress(done_steps, total_steps, &label);
                            let c = embed_ensemble_with_hooks(
                                engine,
                                &cat.prompt_terms,
                                index.dim,
                                cancel,
                                &mut |n| {
                                    done_steps += n;
                                    on_progress(done_steps, total_steps, &label);
                                },
                            )?;
                            anchors.extra_pooled.insert(cache_key, c.clone());
                            dirty = true;
                            on_checkpoint(anchors);
                            c
                        };
                        subtract_vec(&pooled, &anchors.ensemble_bank)
                    }
                } else {
                    let cache_key = format!("ens:{}", cat.prompt_terms.trim());
                    let pooled = if let Some(c) = anchors.extra_pooled.get(&cache_key) {
                        c.clone()
                    } else {
                        let label = format!("Embedding {} ({}/{total_cats})", cat.name, ci + 1);
                        on_progress(done_steps, total_steps, &label);
                        let c = embed_ensemble_with_hooks(
                            engine,
                            &cat.prompt_terms,
                            index.dim,
                            cancel,
                            &mut |n| {
                                done_steps += n;
                                on_progress(done_steps, total_steps, &label);
                            },
                        )?;
                        anchors.extra_pooled.insert(cache_key, c.clone());
                        dirty = true;
                        on_checkpoint(anchors);
                        c
                    };
                    subtract_vec(&pooled, &anchors.ensemble_bank)
                };
                let thresh = calibrated_threshold(cal.user_base_threshold, cal.user_slope, cat.sensitivity);
                (target, Vec::new(), thresh)
            };

        check_cancelled(cancel)?;
        on_progress(done_steps, total_steps, &score_label);
        let hits = index.score_with_confusers(&target_vec, &confusers, CONFUSER_LAMBDA, threshold);

        let pairs: Vec<_> = hits.into_iter().map(|h| (h.asset_id, h.score)).collect();
        let count = store
            .replace_category_scores(&cat.id, &desc.id.0, &pairs)
            .map_err(|e| MlError::Runtime(e.to_string()))?;

        done_steps += 1;
        on_progress(done_steps, total_steps, &score_label);
        summary.push((cat, count));
    }

    Ok((summary, dirty))
}

/// Evaluates all stored categories (built-in + custom) over the in-memory `VectorIndex`,
/// building anchors on demand and respecting persistent user exclusions.
pub fn rescore_categories(
    store: &LumenStore,
    engine: &dyn EmbeddingEngine,
    index: &VectorIndex,
) -> std::result::Result<Vec<(StoredCategory, usize)>, MlError> {
    let mut anchors = build_category_anchors(engine, index.dim)?;
    Ok(rescore_categories_with_anchors(store, engine, index, &mut anchors)?.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lumen_core::{AssetKind, ExecutionPreference, MediaMetadata, ModelId, RevisionTag};
    use lumen_ml_api::{ModelDescriptor, RgbFrame};
    use lumen_store::AssetUpsert;
    use std::path::PathBuf;

    /// Synthetic embedding engine where EVERY prompt and image shares a giant +0.85 bias on axis 0
    /// (mimicking EG2/CLIP's anisotropic image cone), while semantic topics live on orthogonal axes.
    struct MockBiasedEngine {
        desc: ModelDescriptor,
    }

    impl MockBiasedEngine {
        fn new(kind: SearchEngineKind) -> Self {
            Self {
                desc: ModelDescriptor {
                    id: ModelId(match kind {
                        SearchEngineKind::ClipVitB32 => "clip-test".into(),
                        SearchEngineKind::EmbeddingGemma2
                        | SearchEngineKind::EmbeddingGemma2Gguf => "eg2-test".into(),
                        SearchEngineKind::Siglip2NaflexBaseInt8
                        | SearchEngineKind::Siglip2Patch32W8A8 => "siglip2-test".into(),
                        SearchEngineKind::ColQwen35
                        | SearchEngineKind::ColQwen35Gguf
                        | SearchEngineKind::PplxEmbedV2LateGguf => {
                            "colqwen35-test".into()
                        }
                    }),
                    revision_tag: RevisionTag("v1".into()),
                    engine_kind: kind,
                    stored_dim: 8,
                    supports_video: false,
                    supports_mrl: false,
                    default_threshold: 0.0,
                    active_ep: "cpu".into(),
                },
            }
        }
    }

    impl EmbeddingEngine for MockBiasedEngine {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.desc
        }
        fn embed_text(&self, text: &str) -> std::result::Result<Vec<f32>, MlError> {
            let t = text.to_ascii_lowercase();
            let mut v = vec![0.85f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            if t.contains("dog")
                || t.contains("cat")
                || t.contains("animal")
                || t.contains("pet")
                || t.contains("wildlife")
                || t.contains("bird")
                || t.contains("fish")
                || t.contains("zoo")
            {
                v[1] = 0.50;
            } else if t.contains("food")
                || t.contains("meal")
                || t.contains("dish")
                || t.contains("restaurant")
                || t.contains("cooking")
                || t.contains("cuisine")
                || t.contains("eating")
                || t.contains("dinner")
                || t.contains("lunch")
            {
                v[2] = 0.50;
            } else if t.contains("document")
                || t.contains("receipt")
                || t.contains("paper")
                || t.contains("text")
                || t.contains("letter")
                || t.contains("form")
                || t.contains("certificate")
                || t.contains("screenshot")
                || t.contains("interface")
                || t.contains("window")
            {
                v[3] = 0.50;
            } else if t.contains("retro") || t.contains("arcade") {
                v[4] = 0.50;
            } else {
                v[5] = 0.10;
            }
            Ok(l2_normalize(&v))
        }
        fn embed_image(&self, _rgb: &RgbFrame) -> std::result::Result<Vec<f32>, MlError> {
            let _ = ExecutionPreference::Auto;
            unimplemented!()
        }
        fn embed_video(&self, _frames: &[RgbFrame]) -> std::result::Result<Vec<f32>, MlError> {
            unimplemented!()
        }
    }

    #[test]
    fn calibrated_threshold_preserves_lumen_sensitivity_direction() {
        let strict = calibrated_threshold(0.02, 0.04, 0.0);
        let base = calibrated_threshold(0.02, 0.04, 0.5);
        let loose = calibrated_threshold(0.02, 0.04, 1.0);
        assert!((base - 0.02).abs() < 1e-6);
        assert!(strict > base && base > loose);
    }

    #[test]
    fn bank_subtraction_cancels_shared_bias_and_separates_categories() {
        for kind in [
            SearchEngineKind::ClipVitB32,
            SearchEngineKind::EmbeddingGemma2,
            SearchEngineKind::Siglip2NaflexBaseInt8,
            SearchEngineKind::Siglip2Patch32W8A8,
        ] {
            let store = LumenStore::open_in_memory().unwrap();
            ensure_builtin_categories(&store).unwrap();
            store
                .upsert_category(None, "Arcade", "retro, arcade", 0.50, true)
                .unwrap();

            let mk = |p: &str, h: &str| {
                store
                    .upsert_asset(&AssetUpsert {
                        path: PathBuf::from(p),
                        sha256: h.into(),
                        kind: AssetKind::Image,
                        mime_type: "image/jpeg".into(),
                        size_bytes: 100,
                        mtime_ms: 1,
                        metadata: MediaMetadata::default(),
                        is_corrupt: false,
                        last_error: None,
                    })
                    .unwrap()
            };
            let a_animal = mk("/a/rabbit.jpg", "h1");
            let a_food = mk("/a/pizza.jpg", "h2");
            let a_noise = mk("/a/terminal.png", "h3");
            let a_arcade = mk("/a/arcade.png", "h4");

            let eng = MockBiasedEngine::new(kind);
            let desc = eng.descriptor();

            store
                .upsert_embedding(
                    a_animal,
                    &desc.id.0,
                    &desc.revision_tag.0,
                    &l2_normalize(&[0.85, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                )
                .unwrap();
            store
                .upsert_embedding(
                    a_food,
                    &desc.id.0,
                    &desc.revision_tag.0,
                    &l2_normalize(&[0.85, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0]),
                )
                .unwrap();
            store
                .upsert_embedding(
                    a_noise,
                    &desc.id.0,
                    &desc.revision_tag.0,
                    &l2_normalize(&[0.85, 0.0, 0.0, 0.0, 0.0, 0.0, 0.55, 0.0]),
                )
                .unwrap();
            store
                .upsert_embedding(
                    a_arcade,
                    &desc.id.0,
                    &desc.revision_tag.0,
                    &l2_normalize(&[0.85, 0.0, 0.0, 0.0, 0.55, 0.0, 0.0, 0.0]),
                )
                .unwrap();

            let idx = store
                .load_vector_index(&desc.id.0, &desc.revision_tag.0, None)
                .unwrap();
            let mut anchors = build_category_anchors(&eng, idx.dim).unwrap();
            assert!(anchors.matches(&desc.id.0, &desc.revision_tag.0, idx.dim));
            assert_eq!(
                anchors.joined_bank.is_some(),
                kind == SearchEngineKind::EmbeddingGemma2
            );

            let (_, dirty1) =
                rescore_categories_with_anchors(&store, &eng, &idx, &mut anchors).unwrap();
            assert!(dirty1, "expected first rescore to populate extra_pooled cache");
            let cache_path = std::env::temp_dir().join(format!(
                "lumen_anchors_test_{:?}_{}.json",
                kind,
                std::process::id()
            ));
            anchors.save_to_file(&cache_path).unwrap();
            let mut reloaded =
                CategoryAnchors::load_from_file(&cache_path, &desc.id.0, &desc.revision_tag.0, idx.dim)
                    .expect("disk cache should reload cleanly");
            let _ = std::fs::remove_file(&cache_path);
            let (_, dirty2) =
                rescore_categories_with_anchors(&store, &eng, &idx, &mut reloaded).unwrap();
            assert!(!dirty2, "reloaded cache should hit all category prompt terms");

            let animals: Vec<_> = store
                .list_category_assets("cat-animals")
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let food: Vec<_> = store
                .list_category_assets("cat-food")
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();
            let arcade: Vec<_> = store
                .list_category_assets("Arcade")
                .unwrap()
                .into_iter()
                .map(|(id, _)| id)
                .collect();

            assert_eq!(animals, vec![a_animal], "kind={kind:?}");
            assert_eq!(food, vec![a_food], "kind={kind:?}");
            assert_eq!(arcade, vec![a_arcade], "kind={kind:?}");
        }
    }

    #[test]
    fn anchor_build_resumes_from_partial_checkpoint() {
        let eng = MockBiasedEngine::new(SearchEngineKind::Siglip2Patch32W8A8);
        let full = build_category_anchors(&eng, 8).unwrap();
        assert!(full.bank_complete);

        let ckpt_path =
            std::env::temp_dir().join(format!("lumen_anchor_ckpt_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&ckpt_path);
        let cancel = AtomicBool::new(false);
        let mut ckpts = 0usize;
        let res = build_or_resume_category_anchors(
            &eng,
            8,
            None,
            Some(&cancel),
            &mut |_, _, _| {},
            &mut |a| {
                ckpts += 1;
                a.save_to_file(&ckpt_path).unwrap();
                if ckpts >= 3 {
                    cancel.store(true, Ordering::Release);
                }
            },
        );
        assert!(matches!(res, Err(MlError::Cancelled)));
        assert!(
            CategoryAnchors::load_from_file(&ckpt_path, "siglip2-test", "v1", 8).is_none(),
            "partial checkpoint must not be loaded as complete"
        );
        let partial =
            CategoryAnchors::load_partial_from_file(&ckpt_path, "siglip2-test", "v1", 8).unwrap();
        assert!(!partial.bank_complete);
        assert_eq!(partial.bank_pooled.len(), 3);

        let resumed = build_or_resume_category_anchors(
            &eng,
            8,
            Some(partial),
            None,
            &mut |_, _, _| {},
            &mut |_| {},
        )
        .unwrap();
        assert!(resumed.bank_complete);
        assert_eq!(resumed.bank_pooled.len(), CATEGORY_BANK_TERMS.len());
        for (a, b) in full.ensemble_bank.iter().zip(resumed.ensemble_bank.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        let _ = std::fs::remove_file(&ckpt_path);
    }

    #[test]
    fn rescore_cancels_mid_ensemble_and_reports_progress() {
        let store = LumenStore::open_in_memory().unwrap();
        ensure_builtin_categories(&store).unwrap();
        let eng = MockBiasedEngine::new(SearchEngineKind::Siglip2Patch32W8A8);
        let mut anchors = build_category_anchors(&eng, 8).unwrap();
        let idx = store.load_vector_index("siglip2-test", "v1", None).unwrap();

        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let err = rescore_categories_with_anchors_ext(
            &store,
            &eng,
            &idx,
            &mut anchors,
            Some(&cancel),
            &mut |done, total, _| {
                seen.push((done, total));
                if done > 0 {
                    cancel.store(true, Ordering::Release);
                }
            },
            &mut |_| {},
        )
        .unwrap_err();
        assert!(matches!(err, MlError::Cancelled));
        assert!(!seen.is_empty());
        assert!(seen.windows(2).all(|w| w[1].0 >= w[0].0 && w[1].1 == w[0].1));
    }
}
