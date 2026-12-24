use crate::face_clusterer::{
    cluster_faces, FaceAssertionInput, FaceInput, FaceSuppressionInput, PersonSeed,
};
use lumen_core::{Result, ScanPhase};
use lumen_store::LumenStore;
use serde::Serialize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize)]
pub struct DagBranchResult {
    pub phase: ScanPhase,
    pub processed: usize,
    pub failed: usize,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DagReport {
    pub phases: Vec<DagBranchResult>,
    pub face_clusters_resolved: usize,
    pub face_clusters_fresh: usize,
    pub face_unassigned: usize,
}

/// Resumable Smart Scan DAG coordinator with cooperative preemption via `cancel`.
///
/// Order enforced to prevent RAM spikes:
///   1. `SOURCE_SYNC` (handled by caller / media walker before running ML branches)
///   2. Branch A: `METADATA` (thumbnails)
///   3. Branch B (serialized): `SEARCH_INDEX` -> `CATEGORY_CLASSIFICATION` -> `OCR_INDEX`
///      (search ONNX sessions are dropped before OCR sessions load)
///   4. Branch C: `FACE_INDEX` -> `FACE_CLUSTER`
pub struct SmartScanDag {
    cancel: Arc<AtomicBool>,
}

impl SmartScanDag {
    pub fn new(cancel: Arc<AtomicBool>) -> Self {
        Self { cancel }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Runs deterministic batch face clustering over all faces stored in SQLite and persists results.
    pub fn run_face_cluster(&self, store: &LumenStore) -> Result<(usize, usize, usize)> {
        if self.is_cancelled() {
            return Ok((0, 0, 0));
        }
        let faces_db = store.list_all_faces()?;
        let persons_db = store.list_persons()?;
        let assertions_db = store.list_face_assertions()?;
        let suppressions_db = store.list_face_suppressions()?;

        let faces: Vec<FaceInput> = faces_db
            .into_iter()
            .map(|f| FaceInput {
                id: f.id,
                asset_id: f.asset_id.0,
                embedding: f.embedding,
                left: f.left,
                top: f.top,
                right: f.right,
                bottom: f.bottom,
                confidence: f.confidence,
                person_id: f.person_id,
            })
            .collect();

        let persons: Vec<PersonSeed> = persons_db
            .into_iter()
            .map(|p| PersonSeed {
                curated: p.display_name.is_some() || p.is_hidden,
                id: p.id,
                face_count: p.face_count,
            })
            .collect();

        let assertions: Vec<FaceAssertionInput> = assertions_db
            .into_iter()
            .map(|a| FaceAssertionInput {
                asset_id: a.asset_id.0,
                left: a.left,
                top: a.top,
                right: a.right,
                bottom: a.bottom,
                person_id: a.person_id,
                include: a.include,
            })
            .collect();

        let suppressions: Vec<FaceSuppressionInput> = suppressions_db
            .into_iter()
            .map(|s| FaceSuppressionInput {
                asset_id: s.asset_id.0,
                left: s.left,
                top: s.top,
                right: s.right,
                bottom: s.bottom,
            })
            .collect();

        let res = cluster_faces(&faces, &persons, &assertions, &[], &suppressions);
        let resolved_pairs: Vec<(String, Vec<i64>)> = res
            .resolved
            .into_iter()
            .map(|(pid, c)| (pid, c.face_ids))
            .collect();
        let fresh_groups: Vec<Vec<i64>> = res.fresh.into_iter().map(|c| c.face_ids).collect();

        let created = store.apply_face_clusters(&resolved_pairs, &fresh_groups, &res.unassigned_face_ids)?;
        Ok((resolved_pairs.len(), created, res.unassigned_face_ids.len()))
    }
}
