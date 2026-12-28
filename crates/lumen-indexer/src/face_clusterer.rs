use lumen_ml_preprocess::{box_iou, dot_product, l2_normalize};
use std::collections::{HashMap, HashSet};

/// Cosine similarity at/above which two faces are eligible to link.
pub const LINK_THRESHOLD: f32 = 0.56;
/// Above this similarity a pair links unconditionally (confident same-person match).
pub const STRONG_LINK_THRESHOLD: f32 = 0.68;
/// Marginal links `[LINK_THRESHOLD, STRONG_LINK_THRESHOLD)` must be mutual top-K neighbors.
pub const MUTUAL_K: usize = 5;
/// Members below this similarity to their component centroid get ejected.
pub const COHESION_MIN: f32 = 0.50;
/// Minimum normalized-box-area * confidence for a face to enter clustering.
/// Tuned so ~60x60 faces in 1080p group shots are retained instead of dropped.
pub const MIN_FACE_QUALITY: f32 = 0.0015;
/// IoU at which a stored assertion/suppression box matches a live face box.
pub const LINK_MATCH_IOU: f32 = 0.50;

/// Tunable clustering thresholds (defaults match module-level constants).
#[derive(Debug, Clone, Copy)]
pub struct FaceClusterConfig {
    pub link_threshold: f32,
    pub strong_link_threshold: f32,
    pub mutual_k: usize,
    pub cohesion_min: f32,
    pub min_face_quality: f32,
    pub link_match_iou: f32,
}

impl Default for FaceClusterConfig {
    fn default() -> Self {
        Self {
            link_threshold: LINK_THRESHOLD,
            strong_link_threshold: STRONG_LINK_THRESHOLD,
            mutual_k: MUTUAL_K,
            cohesion_min: COHESION_MIN,
            min_face_quality: MIN_FACE_QUALITY,
            link_match_iou: LINK_MATCH_IOU,
        }
    }
}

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

    let has_any_exclude = excluded_by_face.iter().any(|s| !s.is_empty())
        || !excluded_by_media.is_empty();
    let mut comp_claimed: Vec<HashSet<String>> = if has_any_exclude {
        (0..n).map(claimed_of).collect()
    } else {
        Vec::new()
    };
    let mut comp_excluded: Vec<HashSet<String>> = if has_any_exclude {
        (0..n)
            .map(|idx| {
                let mut s = excluded_by_face[idx].clone();
                if let Some(m) = excluded_by_media.get(&usable[idx].asset_id) {
                    s.extend(m.iter().cloned());
                }
                s
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut comp_sizes: Vec<usize> = vec![1; n];
    let mut comp_sums: Vec<Vec<f32>> = usable.iter().map(|f| f.embedding.clone()).collect();
    let merge_comp_sets = |dsu: &mut UnionFind,
                           claimed: &mut [HashSet<String>],
                           excluded: &mut [HashSet<String>],
                           sizes: &mut [usize],
                           sums: &mut [Vec<f32>],
                           a: usize,
                           b: usize| {
        let ra = dsu.find(a);
        let rb = dsu.find(b);
        if ra == rb {
            return;
        }
        dsu.union(ra, rb);
        let new_root = dsu.find(ra);
        let old_root = if new_root == ra { rb } else { ra };
        if !claimed.is_empty() {
            let moved_c = std::mem::take(&mut claimed[old_root]);
            claimed[new_root].extend(moved_c);
            let moved_e = std::mem::take(&mut excluded[old_root]);
            excluded[new_root].extend(moved_e);
        }
        if !sizes.is_empty() {
            sizes[new_root] += sizes[old_root];
            sizes[old_root] = 0;
        }
        if !sums.is_empty() {
            let moved_sum = std::mem::take(&mut sums[old_root]);
            if sums[new_root].len() == moved_sum.len() {
                for (acc, v) in sums[new_root].iter_mut().zip(moved_sum) {
                    *acc += v;
                }
            }
        }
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
            merge_comp_sets(
                &mut dsu,
                &mut comp_claimed,
                &mut comp_excluded,
                &mut comp_sizes,
                &mut comp_sums,
                indices[0],
                indices[k],
            );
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
            if blocked(i, j)
                || usable[i].embedding.len() != usable[j].embedding.len()
            {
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
        let ri = dsu.find(i);
        let rj = dsu.find(j);
        if ri == rj {
            continue;
        }
        let strong = sim >= STRONG_LINK_THRESHOLD;
        let mutual = top_k[i].iter().any(|&(nb, _)| nb == j)
            && top_k[j].iter().any(|&(nb, _)| nb == i);
        if strong || mutual {
            if has_any_exclude {
                let conflict = comp_claimed[ri].iter().any(|p| comp_excluded[rj].contains(p))
                    || comp_claimed[rj].iter().any(|p| comp_excluded[ri].contains(p));
                if conflict {
                    continue;
                }
            }
            // Prevent transitive single-linkage chaining into giant heterogeneous blobs
            // by checking centroid cosine similarity when merging multi-face components.
            if comp_sizes[ri] + comp_sizes[rj] >= 3 {
                if comp_sums[ri].len() != comp_sums[rj].len() {
                    continue;
                }
                let ca = l2_normalize(&comp_sums[ri]);
                let cb = l2_normalize(&comp_sums[rj]);
                if dot_product(&ca, &cb) < LINK_THRESHOLD {
                    continue;
                }
            }
            merge_comp_sets(
                &mut dsu,
                &mut comp_claimed,
                &mut comp_excluded,
                &mut comp_sizes,
                &mut comp_sums,
                ri,
                rj,
            );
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
        let mut odd_claimed: Vec<HashSet<String>> = if has_any_exclude {
            outliers.iter().map(|&idx| claimed_of(idx)).collect()
        } else {
            Vec::new()
        };
        let mut odd_excluded: Vec<HashSet<String>> = if has_any_exclude {
            outliers
                .iter()
                .map(|&idx| {
                    let mut s = excluded_by_face[idx].clone();
                    if let Some(m) = excluded_by_media.get(&usable[idx].asset_id) {
                        s.extend(m.iter().cloned());
                    }
                    s
                })
                .collect()
        } else {
            Vec::new()
        };
        for i in 0..outliers.len() {
            for j in (i + 1)..outliers.len() {
                let ri = odd.find(i);
                let rj = odd.find(j);
                if ri == rj
                    || blocked(outliers[i], outliers[j])
                    || usable[outliers[i]].embedding.len()
                        != usable[outliers[j]].embedding.len()
                {
                    continue;
                }
                if dot_product(
                    &usable[outliers[i]].embedding,
                    &usable[outliers[j]].embedding,
                ) >= LINK_THRESHOLD
                {
                    if has_any_exclude {
                        let conflict = odd_claimed[ri]
                            .iter()
                            .any(|p| odd_excluded[rj].contains(p))
                            || odd_claimed[rj]
                                .iter()
                                .any(|p| odd_excluded[ri].contains(p));
                        if conflict {
                            continue;
                        }
                    }
                    let mut empty_sizes: [usize; 0] = [];
                    let mut empty_sums: [Vec<f32>; 0] = [];
                    merge_comp_sets(
                        &mut odd,
                        &mut odd_claimed,
                        &mut odd_excluded,
                        &mut empty_sizes,
                        &mut empty_sums,
                        ri,
                        rj,
                    );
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

    #[test]
    fn outlier_regrouping_respects_blocked_excludes() {
        // Build a 3-face main cluster around dim 0, plus 2 similar outlier faces around dim 20
        // that belong to different persons and have an EXCLUDE assertion blocking them together.
        // We force the two outliers via an EXCLUDE against the main cluster person? Better:
        // create 3 faces at dim 0 (p_main) and 2 identical faces at dim 20 (p_x, p_y) where
        // face 4 is excluded from p_y and face 5 is assigned to p_y -> must not merge!
        let mut main_faces = vec![
            mk_face(1, 1, emb(0, 10, 0.9), Some("p_main")),
            mk_face(2, 2, emb(0, 11, 0.9), Some("p_main")),
            mk_face(3, 3, emb(0, 12, 0.9), Some("p_main")),
            mk_face(4, 4, emb(20, 30, 0.95), Some("p_x")),
            mk_face(5, 5, emb(20, 31, 0.95), Some("p_y")),
        ];
        // Also ensure a 6th bridge face causes 4 & 5 to split off if not blocked.
        main_faces.push(mk_face(6, 6, emb(0, 20, 0.52), Some("p_main")));
        let persons = vec![
            PersonSeed { id: "p_main".into(), curated: false, face_count: 4 },
            PersonSeed { id: "p_x".into(), curated: false, face_count: 1 },
            PersonSeed { id: "p_y".into(), curated: false, face_count: 1 },
        ];
        let ex = FaceAssertionInput {
            asset_id: 4,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
            person_id: "p_y".into(),
            include: false,
        };
        let res = cluster_faces(&main_faces, &persons, &[ex], &[], &[]);
        // Faces 4 and 5 must NEVER end up in the same cluster or person.
        let p4 = person_of(&res, 4);
        let p5 = person_of(&res, 5);
        if p4.is_some() || p5.is_some() {
            assert_ne!(p4, p5);
        }
        for comp in &res.fresh {
            assert!(!(comp.face_ids.contains(&4) && comp.face_ids.contains(&5)));
        }
    }

    #[test]
    fn main_graph_transitive_exclude_and_dim_mismatch() {
        // A (p1) -- B (neutral bridge) -- C (EXCLUDE p1): A and C must never share a cluster.
        let base_a = emb(0, 10, 0.92);
        let mut bridge = vec![0.0f32; 128];
        bridge[0] = 0.72;
        bridge[20] = 0.72;
        let bridge = l2_normalize(&bridge);
        let c = emb(20, 30, 0.92);

        let faces = vec![
            mk_face(1, 1, base_a, Some("p1")),
            mk_face(2, 2, bridge, None),
            mk_face(3, 3, c, None),
            // Mismatched 512-d embedding must be skipped safely without panicking.
            mk_face(4, 4, l2_normalize(&vec![0.5f32; 512]), None),
        ];
        let persons = vec![PersonSeed {
            id: "p1".into(),
            curated: false,
            face_count: 1,
        }];
        let ex = FaceAssertionInput {
            asset_id: 3,
            left: 0.1,
            top: 0.1,
            right: 0.25,
            bottom: 0.25,
            person_id: "p1".into(),
            include: false,
        };
        let res = cluster_faces(&faces, &persons, &[ex], &[], &[]);
        for (_, comp) in &res.resolved {
            assert!(!(comp.face_ids.contains(&1) && comp.face_ids.contains(&3)));
            assert!(!(comp.face_ids.contains(&4) && comp.face_ids.len() > 1));
        }
        for comp in &res.fresh {
            assert!(!(comp.face_ids.contains(&1) && comp.face_ids.contains(&3)));
            assert!(!(comp.face_ids.contains(&4) && comp.face_ids.len() > 1));
        }
    }

    #[test]
    fn component_centroid_guard_blocks_transitive_chaining() {
        // Construct a chain A-B-C-D where adjacent pairs are ~0.68..0.72 similar,
        // but endpoints A and D are nearly orthogonal. Centroid-checked unioning must
        // refuse to collapse the whole chain into a single mega-cluster.
        let mk_dir = |angle_deg: f32| -> Vec<f32> {
            let rad = angle_deg.to_radians();
            let mut v = vec![0.0f32; 128];
            v[0] = rad.cos();
            v[1] = rad.sin();
            l2_normalize(&v)
        };
        let faces = vec![
            mk_face(1, 1, mk_dir(0.0), None),
            mk_face(2, 2, mk_dir(45.0), None),
            mk_face(3, 3, mk_dir(90.0), None),
            mk_face(4, 4, mk_dir(135.0), None),
        ];
        let res = cluster_faces(&faces, &[], &[], &[], &[]);
        for comp in &res.fresh {
            assert!(!(comp.face_ids.contains(&1) && comp.face_ids.contains(&4)));
        }
    }
}
