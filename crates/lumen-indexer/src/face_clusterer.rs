use lumen_ml_preprocess::{box_iou, dot_product, l2_normalize};
use std::collections::{HashMap, HashSet};

/// Cosine similarity at/above which two faces are eligible to link.
pub const LINK_THRESHOLD: f32 = 0.50;
/// Above this similarity a pair links unconditionally (confident same-person match).
pub const STRONG_LINK_THRESHOLD: f32 = 0.62;
/// Marginal links `[LINK_THRESHOLD, STRONG_LINK_THRESHOLD)` must be mutual top-K neighbors.
pub const MUTUAL_K: usize = 8;
/// Members below this similarity to their component centroid get ejected.
pub const COHESION_MIN: f32 = 0.40;
/// Minimum normalized-box-area * confidence for a face to enter clustering.
pub const MIN_FACE_QUALITY: f32 = 0.002;
/// IoU at which a stored assertion/suppression box matches a live face box.
pub const LINK_MATCH_IOU: f32 = 0.50;

#[derive(Debug, Clone)]
pub struct FaceInput {
    pub id: i64,
    pub asset_id: i64,
    pub embedding: Vec<f32>,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub confidence: f32,
    pub person_id: Option<String>,
}

impl FaceInput {
    pub fn quality(&self) -> f32 {
        let area = (self.right - self.left).max(0.0) * (self.bottom - self.top).max(0.0);
        area * self.confidence
    }

    pub fn rect(&self) -> (f32, f32, f32, f32) {
        (self.left, self.top, self.right, self.bottom)
    }
}

#[derive(Debug, Clone)]
pub struct PersonSeed {
    pub id: String,
    /// True when the user named or hid this person — wins identity ties.
    pub curated: bool,
    pub face_count: usize,
}

#[derive(Debug, Clone)]
pub struct FaceAssertionInput {
    pub asset_id: i64,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    pub person_id: String,
    pub include: bool,
}

#[derive(Debug, Clone)]
pub struct MediaAssertionInput {
    pub asset_id: i64,
    pub person_id: String,
}

#[derive(Debug, Clone)]
pub struct FaceSuppressionInput {
    pub asset_id: i64,
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

#[derive(Debug, Clone)]
pub struct ClusterComponent {
    pub face_ids: Vec<i64>,
    pub centroid: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ClusterResult {
    pub resolved: Vec<(String, ClusterComponent)>,
    pub fresh: Vec<ClusterComponent>,
    pub unassigned_face_ids: Vec<i64>,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Deterministic batch face clusterer ported from ReFra's `FaceClusterer.kt`.
/// Completely independent of input face ordering.
pub fn cluster_faces(
    faces: &[FaceInput],
    persons: &[PersonSeed],
    face_assertions: &[FaceAssertionInput],
    media_assertions: &[MediaAssertionInput],
    suppressions: &[FaceSuppressionInput],
) -> ClusterResult {
    let is_suppressed = |f: &FaceInput| -> bool {
        suppressions.iter().any(|s| {
            s.asset_id == f.asset_id
                && box_iou(f.rect(), (s.left, s.top, s.right, s.bottom)) >= LINK_MATCH_IOU
        })
    };

    let mut usable: Vec<FaceInput> = Vec::new();
    let mut unusable_ids: Vec<i64> = Vec::new();
    for f in faces {
        if f.quality() >= MIN_FACE_QUALITY && !is_suppressed(f) {
            usable.push(f.clone());
        } else {
            unusable_ids.push(f.id);
        }
    }
    // Canonical sort by face id so ties/loops are strictly order-invariant.
    usable.sort_by_key(|f| f.id);
    unusable_ids.sort_unstable();

    let n = usable.len();
    if n == 0 {
        return ClusterResult {
            resolved: Vec::new(),
            fresh: Vec::new(),
            unassigned_face_ids: unusable_ids,
        };
    }

    let mut dsu = UnionFind::new(n);
    let person_by_id: HashMap<&str, &PersonSeed> =
        persons.iter().map(|p| (p.id.as_str(), p)).collect();

    // ── Resolve assertions onto live faces ──
    let mut pinned_by_face: HashMap<usize, HashSet<String>> = HashMap::new();
    let mut excluded_by_face: Vec<HashSet<String>> = vec![HashSet::new(); n];
    let mut excluded_by_media: HashMap<i64, HashSet<String>> = HashMap::new();

    for ma in media_assertions {
        if person_by_id.contains_key(ma.person_id.as_str()) {
            excluded_by_media
                .entry(ma.asset_id)
                .or_default()
                .insert(ma.person_id.clone());
        }
    }

    let mut faces_by_media: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, f) in usable.iter().enumerate() {
        faces_by_media.entry(f.asset_id).or_default().push(idx);
    }

    for fa in face_assertions {
        if !person_by_id.contains_key(fa.person_id.as_str()) {
            continue;
        }
        let Some(candidates) = faces_by_media.get(&fa.asset_id) else {
            continue;
        };
        let target = (fa.left, fa.top, fa.right, fa.bottom);
        let best = candidates
            .iter()
            .copied()
            .map(|i| (i, box_iou(usable[i].rect(), target)))
            .filter(|&(_, iou)| iou >= LINK_MATCH_IOU)
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((idx, _)) = best {
            if fa.include {
                pinned_by_face
                    .entry(idx)
                    .or_default()
                    .insert(fa.person_id.clone());
            } else {
                excluded_by_face[idx].insert(fa.person_id.clone());
            }
        }
    }

    let is_excluded = |idx: usize, pid: &str| -> bool {
        excluded_by_face[idx].contains(pid)
            || excluded_by_media
                .get(&usable[idx].asset_id)
                .is_some_and(|s| s.contains(pid))
    };

    let claimed_of = |idx: usize| -> HashSet<String> {
        let mut s = HashSet::new();
        if let Some(pins) = pinned_by_face.get(&idx) {
            s.extend(pins.iter().cloned());
        }
        if let Some(cur) = &usable[idx].person_id {
            s.insert(cur.clone());
        }
        s
    };

    let blocked = |i: usize, j: usize| -> bool {
        let ci = claimed_of(i);
        let cj = claimed_of(j);
        ci.iter().any(|p| is_excluded(j, p)) || cj.iter().any(|p| is_excluded(i, p))
    };

    // ── Must-link pinned faces ──
    let mut pinned_groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (&idx, pins) in &pinned_by_face {
        for pid in pins {
            pinned_groups.entry(pid.clone()).or_default().push(idx);
        }
    }
    for indices in pinned_groups.values() {
        for k in 1..indices.len() {
            dsu.union(indices[0], indices[k]);
        }
    }

    // ── Candidate edges & mutual top-K neighbors ──
    let mut edges: Vec<(usize, usize, f32)> = Vec::new();
    let mut top_k: Vec<Vec<(usize, f32)>> = vec![Vec::with_capacity(MUTUAL_K + 1); n];

    let record_neighbor = |list: &mut Vec<(usize, f32)>, j: usize, sim: f32| {
        if list.len() < MUTUAL_K {
            list.push((j, sim));
            return;
        }
        let (min_idx, &(_, min_sim)) = list
            .iter()
            .enumerate()
            .min_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        if sim > min_sim {
            list[min_idx] = (j, sim);
        }
    };

    for i in 0..n {
        for j in (i + 1)..n {
            if blocked(i, j) {
                continue;
            }
            let sim = dot_product(&usable[i].embedding, &usable[j].embedding);
            if sim >= LINK_THRESHOLD {
                edges.push((i, j, sim));
                record_neighbor(&mut top_k[i], j, sim);
                record_neighbor(&mut top_k[j], i, sim);
            }
        }
    }

    edges.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    for (i, j, sim) in edges {
        if dsu.find(i) == dsu.find(j) {
            continue;
        }
        let strong = sim >= STRONG_LINK_THRESHOLD;
        let mutual = top_k[i].iter().any(|&(nb, _)| nb == j)
            && top_k[j].iter().any(|&(nb, _)| nb == i);
        if strong || mutual {
            dsu.union(i, j);
        }
    }

    // ── Components ──
    let mut group_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        group_map.entry(dsu.find(i)).or_default().push(i);
    }
    let mut raw_components: Vec<Vec<usize>> = group_map.into_values().collect();

    let centroid_of = |members: &[usize]| -> Vec<f32> {
        let dim = usable[members[0]].embedding.len();
        let mut sum = vec![0.0f32; dim];
        for &idx in members {
            for (d, &v) in usable[idx].embedding.iter().enumerate() {
                sum[d] += v;
            }
        }
        l2_normalize(&sum)
    };

    // ── Cohesion refinement ──
    let mut outliers: Vec<usize> = Vec::new();
    let mut components: Vec<Vec<usize>> = Vec::with_capacity(raw_components.len());
    for members in raw_components.drain(..) {
        if members.len() < 3 {
            components.push(members);
            continue;
        }
        let centroid = centroid_of(&members);
        let mut keep = Vec::new();
        for idx in members {
            if pinned_by_face.contains_key(&idx)
                || dot_product(&usable[idx].embedding, &centroid) >= COHESION_MIN
            {
                keep.push(idx);
            } else {
                outliers.push(idx);
            }
        }
        if !keep.is_empty() {
            components.push(keep);
        }
    }

    // Regroup coherent outlier subgroups before re-attaching remaining singletons.
    if outliers.len() >= 2 {
        let mut odd = UnionFind::new(outliers.len());
        for i in 0..outliers.len() {
            for j in (i + 1)..outliers.len() {
                if odd.find(i) == odd.find(j) {
                    continue;
                }
                if dot_product(
                    &usable[outliers[i]].embedding,
                    &usable[outliers[j]].embedding,
                ) >= LINK_THRESHOLD
                {
                    odd.union(i, j);
                }
            }
        }
        let mut odd_groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for (oi, &face_idx) in outliers.iter().enumerate() {
            odd_groups.entry(odd.find(oi)).or_default().push(face_idx);
        }
        let mut regrouped_set = HashSet::new();
        for grp in odd_groups.into_values() {
            if grp.len() >= 2 {
                for &idx in &grp {
                    regrouped_set.insert(idx);
                }
                components.push(grp);
            }
        }
        outliers.retain(|idx| !regrouped_set.contains(idx));
    }

    let mut unassigned = unusable_ids;
    if !outliers.is_empty() {
        let centroids: Vec<Vec<f32>> = components.iter().map(|m| centroid_of(m)).collect();
        for idx in outliers {
            let mut best: Option<(usize, f32)> = None;
            for (c, centroid) in centroids.iter().enumerate() {
                if components[c].iter().any(|&m| blocked(idx, m)) {
                    continue;
                }
                let sim = dot_product(&usable[idx].embedding, centroid);
                if sim >= LINK_THRESHOLD && best.is_none_or(|(_, bs)| sim > bs) {
                    best = Some((c, sim));
                }
            }
            if let Some((c, _)) = best {
                components[c].push(idx);
            } else {
                unassigned.push(usable[idx].id);
            }
        }
    }

    // Canonicalize member lists for deterministic output & tie-breaking.
    for comp in &mut components {
        comp.sort_by_key(|&idx| usable[idx].id);
    }

    // ── Greedy identity carryover (pins > overlap > curated > face_count > min_face_id > id) ──
    struct Claim<'a> {
        comp: usize,
        person_id: &'a str,
        pins: usize,
        overlap: usize,
        curated: bool,
        face_count: usize,
        first_face_id: i64,
    }

    let first_face_ids: Vec<i64> = components.iter().map(|m| usable[m[0]].id).collect();
    let mut claims: Vec<Claim<'_>> = Vec::new();

    for (c, members) in components.iter().enumerate() {
        let mut pins: HashMap<&str, usize> = HashMap::new();
        let mut overlap: HashMap<&str, usize> = HashMap::new();
        for &idx in members {
            if let Some(p_set) = pinned_by_face.get(&idx) {
                for pid in p_set {
                    *pins.entry(pid.as_str()).or_insert(0) += 1;
                }
            }
            if let Some(cur) = &usable[idx].person_id {
                *overlap.entry(cur.as_str()).or_insert(0) += 1;
            }
        }
        let mut candidate_pids: HashSet<&str> = HashSet::new();
        candidate_pids.extend(pins.keys().copied());
        candidate_pids.extend(overlap.keys().copied());

        for pid in candidate_pids {
            let Some(seed) = person_by_id.get(pid) else {
                continue;
            };
            if members.iter().any(|&idx| is_excluded(idx, pid)) {
                continue;
            }
            claims.push(Claim {
                comp: c,
                person_id: pid,
                pins: pins.get(pid).copied().unwrap_or(0),
                overlap: overlap.get(pid).copied().unwrap_or(0),
                curated: seed.curated,
                face_count: seed.face_count,
                first_face_id: first_face_ids[c],
            });
        }
    }

    claims.sort_by(|a, b| {
        b.pins
            .cmp(&a.pins)
            .then_with(|| b.overlap.cmp(&a.overlap))
            .then_with(|| b.curated.cmp(&a.curated))
            .then_with(|| b.face_count.cmp(&a.face_count))
            .then_with(|| a.first_face_id.cmp(&b.first_face_id))
            .then_with(|| a.person_id.cmp(b.person_id))
    });

    let mut owner: Vec<Option<String>> = vec![None; components.len()];
    let mut claimed_persons: HashSet<&str> = HashSet::new();
    for claim in claims {
        if owner[claim.comp].is_none() && claimed_persons.insert(claim.person_id) {
            owner[claim.comp] = Some(claim.person_id.to_string());
        }
    }

    let mut resolved = Vec::new();
    let mut fresh = Vec::new();
    for (c, members) in components.into_iter().enumerate() {
        let comp = ClusterComponent {
            face_ids: members.iter().map(|&idx| usable[idx].id).collect(),
            centroid: centroid_of(&members),
        };
        if let Some(pid) = owner[c].take() {
            resolved.push((pid, comp));
        } else {
            fresh.push(comp);
        }
    }

    resolved.sort_by(|a, b| a.0.cmp(&b.0));
    fresh.sort_by_key(|c| c.face_ids.first().copied().unwrap_or(0));
    unassigned.sort_unstable();

    ClusterResult {
        resolved,
        fresh,
        unassigned_face_ids: unassigned,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emb(shared: usize, unique: usize, weight: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; 128];
        v[shared] = weight;
        v[unique] = 1.0 - weight;
        l2_normalize(&v)
    }

    fn mk_face(id: i64, asset_id: i64, e: Vec<f32>, person_id: Option<&str>) -> FaceInput {
        FaceInput {
            id,
            asset_id,
            embedding: e,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
            confidence: 0.9,
            person_id: person_id.map(|s| s.to_string()),
        }
    }

    fn person_of(res: &ClusterResult, fid: i64) -> Option<&str> {
        res.resolved
            .iter()
            .find(|(_, c)| c.face_ids.contains(&fid))
            .map(|(pid, _)| pid.as_str())
    }

    #[test]
    fn face_cluster_determinism_suite() {
        // 1. Merge split old clusters & larger overlap wins.
        let faces = vec![
            mk_face(1, 1, emb(0, 10, 0.8), Some("p1")),
            mk_face(2, 2, emb(0, 11, 0.8), Some("p1")),
            mk_face(3, 3, emb(0, 12, 0.8), Some("p1")),
            mk_face(4, 4, emb(0, 13, 0.8), Some("p2")),
            mk_face(5, 5, emb(0, 14, 0.8), Some("p2")),
        ];
        let persons = vec![
            PersonSeed { id: "p1".into(), curated: false, face_count: 3 },
            PersonSeed { id: "p2".into(), curated: false, face_count: 2 },
        ];
        let res = cluster_faces(&faces, &persons, &[], &[], &[]);
        assert_eq!(res.resolved.len(), 1);
        assert_eq!(res.resolved[0].0, "p1");
        assert_eq!(res.resolved[0].1.face_ids.len(), 5);

        // 2. Order invariance (reversed & rotated inputs yield identical result).
        let mut rev = faces.clone();
        rev.reverse();
        let res_rev = cluster_faces(&rev, &persons, &[], &[], &[]);
        assert_eq!(res_rev.resolved[0].0, res.resolved[0].0);
        assert_eq!(res_rev.resolved[0].1.face_ids, res.resolved[0].1.face_ids);

        // 3. Curated person wins tie on equal overlap.
        let tie_faces = vec![
            mk_face(1, 1, emb(0, 10, 0.8), Some("unnamed")),
            mk_face(2, 2, emb(0, 11, 0.8), Some("named")),
        ];
        let tie_persons = vec![
            PersonSeed { id: "unnamed".into(), curated: false, face_count: 1 },
            PersonSeed { id: "named".into(), curated: true, face_count: 1 },
        ];
        let res_tie = cluster_faces(&tie_faces, &tie_persons, &[], &[], &[]);
        assert_eq!(res_tie.resolved[0].0, "named");

        // 4. EXCLUDE assertion separates similar faces.
        let ex = FaceAssertionInput {
            asset_id: 1,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
            person_id: "p2".into(),
            include: false,
        };
        let res_ex = cluster_faces(
            &[
                mk_face(1, 1, emb(0, 10, 0.8), Some("p1")),
                mk_face(2, 2, emb(0, 11, 0.8), Some("p2")),
            ],
            &persons,
            &[ex],
            &[],
            &[],
        );
        assert_eq!(person_of(&res_ex, 1), Some("p1"));
        assert_eq!(person_of(&res_ex, 2), Some("p2"));

        // 5. INCLUDE pins dissimilar outlier face.
        let odd = mk_face(9, 9, emb(80, 90, 0.9), None);
        let inc = FaceAssertionInput {
            asset_id: 9,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
            person_id: "p1".into(),
            include: true,
        };
        let mut with_odd = faces[..3].to_vec();
        with_odd.push(odd);
        let res_inc = cluster_faces(&with_odd, &persons[..1], &[inc], &[], &[]);
        assert_eq!(person_of(&res_inc, 9), Some("p1"));

        // 6. Low quality + suppressed faces end up unassigned.
        let mut tiny = mk_face(10, 10, emb(0, 10, 0.9), None);
        tiny.right = 0.12;
        tiny.bottom = 0.12;
        let sup = FaceSuppressionInput {
            asset_id: 2,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
        };
        let res_sup = cluster_faces(
            &[faces[0].clone(), faces[1].clone(), tiny],
            &persons[..1],
            &[],
            &[],
            &[sup],
        );
        assert_eq!(res_sup.unassigned_face_ids, vec![2, 10]);
    }
}
