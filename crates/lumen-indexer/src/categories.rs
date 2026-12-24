use lumen_core::{Result, SearchEngineKind};
use lumen_ml_api::{EmbeddingEngine, MlError};
use lumen_store::{LumenStore, StoredCategory, VectorIndex};

/// Default built-in smart categories seeded into SQLite.
pub const BUILTIN_CATEGORIES: &[(&str, &str, &str, f32)] = &[
    ("cat-screenshots", "Screenshots", "screenshot, app interface, phone screen, desktop window", 0.55),
    ("cat-documents", "Documents", "document, receipt, invoice, printed page, paper text", 0.55),
    ("cat-nature", "Nature", "forest, mountain, landscape, trees, lake, sunset", 0.50),
    ("cat-food", "Food", "food, meal, dish, restaurant plate, dessert, coffee", 0.50),
    ("cat-animals", "Animals", "dog, cat, pet, bird, wildlife animal", 0.50),
    ("cat-vehicles", "Vehicles", "car, truck, motorcycle, bicycle, train, airplane", 0.50),
    ("cat-night", "Night", "night sky, dark street lights, city at night, moonlight", 0.50),
];

/// Maps a normalized user sensitivity slider `[0.0, 1.0]` onto each engine's cosine band.
/// Higher sensitivity => lower cosine threshold (more inclusive).
pub fn calibration_threshold(kind: SearchEngineKind, sensitivity: f32) -> f32 {
    let s = sensitivity.clamp(0.0, 1.0);
    let (strict, loose) = match kind {
        SearchEngineKind::Siglip2NaflexBase
        | SearchEngineKind::Siglip2NaflexBaseInt8
        | SearchEngineKind::Siglip2NaflexSo400m => (0.18, 0.08),
        SearchEngineKind::EmbeddingGemma2 => (0.68, 0.45),
        SearchEngineKind::ClipVitB32 => (0.28, 0.16),
    };
    strict + (loose - strict) * s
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

/// Evaluates all stored categories (built-in + custom) instantly over the in-memory `VectorIndex`
/// without re-running vision inference, respecting persistent user exclusions.
pub fn rescore_categories(
    store: &LumenStore,
    engine: &dyn EmbeddingEngine,
    index: &VectorIndex,
) -> std::result::Result<Vec<(StoredCategory, usize)>, MlError> {
    let desc = engine.descriptor();
    let cats = store
        .list_categories()
        .map_err(|e| MlError::Runtime(e.to_string()))?;

    let mut summary = Vec::with_capacity(cats.len());
    for cat in cats {
        let prompt = format!("a photo of {}", cat.prompt_terms);
        let q_vec = engine.embed_text(&prompt)?;
        let threshold = calibration_threshold(desc.engine_kind, cat.sensitivity);
        let hits = index.search(&q_vec, index.len(), threshold);
        let pairs: Vec<_> = hits.into_iter().map(|h| (h.asset_id, h.score)).collect();
        let count = store
            .replace_category_scores(&cat.id, &desc.id.0, &pairs)
            .map_err(|e| MlError::Runtime(e.to_string()))?;
        summary.push((cat, count));
    }
    Ok(summary)
}
