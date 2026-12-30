//! Hybrid Arena-Allocated Native Rust Batched PUCT MCTS v2 Engine (Arl-2).
//!
//! Features:
//! - Flat Arena Allocator (`Vec<Node>` with `u32` indices)
//! - Persistent Tree Reuse across moves (1-ply & 2-ply matching + compaction)
//! - Zobrist Transposition Evaluation Cache
//! - Hybrid CPU Mini Alpha-Beta Exact Mate-Solver (Mate-in-1 & Mate-in-2)
//! - Score-Bounded Proven Win/Loss/Draw Propagation (`mate_ply` shortest-mate tracking)
//! - Lc0 Policy Softmax Temperature (`~1.35`)
//! - Lc0 Dynamic FPU Reduction (`sqrt(visited_policy_mass)`)
//! - Dynamic `c_puct`: Lc0 log scaling + Princhess/Monty Gini Impurity + KataGo variance
//! - KataGo Uncertainty-Weighted Value Backup (`uncertainty_pred` from Arl-2)
//! - Dual-Speed Looped Inference (`eval_root_fn` deep K=4..6, `eval_leaf_fn` fast K=2)
//! - MLH Endgame Conversion Bonus & Dynamic Contempt
//! - Collision-Free Batch Gathering (adaptive virtual loss)
//! - Joint `(N, Q)` Top-Two Root Selection
//! - Smart Pruning & Panic Time Extension

use std::time::Instant;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rustc_hash::{FxHashMap, FxHashSet};
use shakmaty::fen::Fen;
use shakmaty::zobrist::{Zobrist64, ZobristHash};
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position};

use crate::encoding::{pack_position_raw60, RAW60_BYTES};
use crate::mate_solver::{find_forced_mate, find_mate_in_1};
use crate::moves::{encode_move_canonical, NUM_MOVES};

/// Exact game-theoretic bound from the node's own side-to-move perspective.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bound {
    None,
    ProvenWin,
    ProvenLoss,
    ProvenDraw,
}

#[derive(Clone)]
struct CachedEval {
    /// Legal moves with policy-temp softened priors (normalized sum=1)
    priors: Vec<(Move, u16, f32)>,
    value_stm: f32,
    wdl_stm: [f32; 3],
    uncertainty: f32,
    mlh: f32,
    gini: f32,
}

#[derive(Clone)]
struct Node {
    mv: Option<Move>,
    prior: f32,
    visits: u32,
    weight_sum: f64,
    value_sum: f64,
    value_sq_sum: f64,
    mlh_sum: f64,
    virtual_loss: f32,
    children_start: u32,
    children_len: u16,
    expanded: bool,
    bound: Bound,
    mate_ply: u16, // plies from this node to proven mate (0 if immediate mate)
    gini: f32,
    wdl_stm: [f32; 3],
    uncertainty: f32,
}

impl Node {
    #[inline]
    fn new(mv: Option<Move>, prior: f32) -> Self {
        Self {
            mv,
            prior,
            visits: 0,
            weight_sum: 0.0,
            value_sum: 0.0,
            value_sq_sum: 0.0,
            mlh_sum: 0.0,
            virtual_loss: 0.0,
            children_start: 0,
            children_len: 0,
            expanded: false,
            bound: Bound::None,
            mate_ply: 0,
            gini: 0.5,
            wdl_stm: [0.0, 1.0, 0.0],
            uncertainty: 0.0,
        }
    }

    /// Weighted average Q from the PARENT's perspective (mover who entered this node).
    #[inline]
    fn q(&self) -> f64 {
        let denom = self.weight_sum + self.virtual_loss as f64;
        if denom <= 0.0 {
            0.0
        } else {
            (self.value_sum - self.virtual_loss as f64) / denom
        }
    }

    /// Raw unbiased Q without virtual loss.
    #[inline]
    fn q_raw(&self) -> f64 {
        if self.weight_sum <= 0.0 {
            0.0
        } else {
            self.value_sum / self.weight_sum
        }
    }

    #[inline]
    fn q_var(&self) -> f64 {
        if self.weight_sum <= 1e-6 {
            return 0.0;
        }
        let mean = self.value_sum / self.weight_sum;
        let mean_sq = self.value_sq_sum / self.weight_sum;
        (mean_sq - mean * mean).max(0.0)
    }

    #[inline]
    fn mean_mlh(&self) -> f64 {
        if self.weight_sum <= 0.0 {
            0.0
        } else {
            self.mlh_sum / self.weight_sum
        }
    }

    #[inline]
    fn is_proven(&self) -> bool {
        self.bound != Bound::None
    }
}

#[inline]
fn zobrist_key(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

fn parse_fen(fen: &str) -> PyResult<Chess> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| PyValueError::new_err(format!("Invalid FEN '{fen}': {e}")))?;
    parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("Illegal position '{fen}': {e}")))
}

struct XorShift64(u64);
impl XorShift64 {
    #[inline]
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn build_eval_from_outputs(
    pos: &Chess,
    logits: &[f32],
    wdl: &[f32],
    uncertainty: f32,
    mlh: f32,
    policy_temp: f64,
) -> CachedEval {
    let turn = pos.turn();
    let legals = pos.legal_moves();
    let inv_t = (1.0 / policy_temp.max(0.25)) as f32;
    let mut max_logit = f32::NEG_INFINITY;
    let mut entries: Vec<(Move, u16, f32)> = Vec::with_capacity(legals.len());

    for mv in legals {
        let idx = encode_move_canonical(&mv, turn);
        let l = logits[idx] * inv_t;
        if l > max_logit {
            max_logit = l;
        }
        entries.push((mv, idx as u16, l));
    }

    let mut gini = 0.0f32;
    if !entries.is_empty() {
        let mut sum = 0.0f32;
        for item in &mut entries {
            let e = (item.2 - max_logit).exp();
            item.2 = e;
            sum += e;
        }
        let inv = if sum > 1e-12 {
            1.0 / sum
        } else {
            1.0 / entries.len() as f32
        };
        let mut sum_sq = 0.0f32;
        for item in &mut entries {
            let p = if sum > 1e-12 { item.2 * inv } else { inv };
            item.2 = p;
            sum_sq += p * p;
        }
        gini = (1.0 - sum_sq).clamp(0.0, 1.0);
    }

    let w = wdl[0];
    let d = wdl[1];
    let l = wdl[2];
    CachedEval {
        priors: entries,
        value_stm: (w - l).clamp(-1.0, 1.0),
        wdl_stm: [w, d, l],
        uncertainty: uncertainty.clamp(0.0, 1.0),
        mlh: mlh.max(0.0),
        gini,
    }
}

/// Compact reachable subtree starting at ``root_idx`` into a fresh flat arena.
fn compact_subtree(old_nodes: &[Node], root_idx: usize) -> Vec<Node> {
    let mut new_nodes: Vec<Node> = Vec::with_capacity(old_nodes.len().min(65_536));
    let mut root = old_nodes[root_idx].clone();
    root.mv = None;
    root.prior = 1.0;
    root.virtual_loss = 0.0;
    new_nodes.push(root);

    let mut queue: Vec<(usize, usize)> = vec![(root_idx, 0)];
    let mut qi = 0usize;
    while qi < queue.len() {
        let (old_i, new_i) = queue[qi];
        qi += 1;
        let old_n = &old_nodes[old_i];
        if !old_n.expanded || old_n.children_len == 0 {
            new_nodes[new_i].children_start = 0;
            new_nodes[new_i].children_len = 0;
            continue;
        }
        let os = old_n.children_start as usize;
        let len = old_n.children_len as usize;
        let ns = new_nodes.len() as u32;
        new_nodes.reserve(len);
        for offset in 0..len {
            let mut ch = old_nodes[os + offset].clone();
            ch.virtual_loss = 0.0;
            let new_ci = new_nodes.len();
            new_nodes.push(ch);
            queue.push((os + offset, new_ci));
        }
        new_nodes[new_i].children_start = ns;
        new_nodes[new_i].children_len = len as u16;
    }
    new_nodes
}

/// Try matching ``target_key`` at depth 0, 1, or 2 inside the previous search arena.
fn try_reuse_tree(
    prev_pos: &Chess,
    prev_nodes: &[Node],
    target_key: u64,
) -> Option<(Vec<Node>, usize)> {
    if prev_nodes.is_empty() {
        return None;
    }
    if zobrist_key(prev_pos) == target_key {
        return Some((compact_subtree(prev_nodes, 0), 0));
    }
    let r = &prev_nodes[0];
    if !r.expanded || r.children_len == 0 {
        return None;
    }
    let rs = r.children_start as usize;
    let re = rs + r.children_len as usize;
    for ci in rs..re {
        let Some(mv1) = prev_nodes[ci].mv.as_ref() else { continue; };
        let mut p1 = prev_pos.clone();
        p1.play_unchecked(mv1);
        if zobrist_key(&p1) == target_key {
            return Some((compact_subtree(prev_nodes, ci), 1));
        }
        let c = &prev_nodes[ci];
        if c.expanded && c.children_len > 0 {
            let gs = c.children_start as usize;
            let ge = gs + c.children_len as usize;
            for gi in gs..ge {
                let Some(mv2) = prev_nodes[gi].mv.as_ref() else { continue; };
                let mut p2 = p1.clone();
                p2.play_unchecked(mv2);
                if zobrist_key(&p2) == target_key {
                    return Some((compact_subtree(prev_nodes, gi), 2));
                }
            }
        }
    }
    None
}

#[pyclass]
pub struct Arl2MCTSEngine {
    cache: FxHashMap<(u64, u8), CachedEval>,
    cache_capacity: usize,
    total_hits: u64,
    total_gpu_batches: u64,
    prev_root_pos: Option<Chess>,
    prev_nodes: Vec<Node>,
    prev_policy_temp: f64,
}

impl Arl2MCTSEngine {
    #[inline]
    fn cache_put(&mut self, key: (u64, u8), val: CachedEval) {
        if self.cache_capacity == 0 {
            return;
        }
        if self.cache.len() >= self.cache_capacity {
            let to_remove = self.cache.len() / 2;
            let keys: Vec<(u64, u8)> = self.cache.keys().take(to_remove).copied().collect();
            for k in keys {
                self.cache.remove(&k);
            }
        }
        self.cache.insert(key, val);
    }

    fn eval_positions_batched(
        &mut self,
        py: Python<'_>,
        eval_fn: &PyObject,
        items: &[(Chess, u8)],
        policy_temp: f64,
        bypass_cache: bool,
    ) -> PyResult<Vec<CachedEval>> {
        let mut out: Vec<Option<CachedEval>> = vec![None; items.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        let mut miss_keys: Vec<(u64, u8)> = Vec::new();
        let mut unique_map: FxHashMap<(u64, u8), usize> = FxHashMap::default();
        let mut dup_links: Vec<(usize, usize)> = Vec::new();
        let mut raw_buf: Vec<u8> = Vec::new();

        for (i, (pos, rep)) in items.iter().enumerate() {
            let r = (*rep).min(2);
            let key = (zobrist_key(pos), r);
            if !bypass_cache {
                if let Some(hit) = self.cache.get(&key) {
                    out[i] = Some(hit.clone());
                    self.total_hits += 1;
                    continue;
                }
            }
            if let Some(&first_i) = unique_map.get(&key) {
                dup_links.push((i, first_i));
                continue;
            }
            unique_map.insert(key, i);
            let start = raw_buf.len();
            raw_buf.resize(start + RAW60_BYTES, 0);
            pack_position_raw60(pos, r, &mut raw_buf[start..start + RAW60_BYTES]);
            miss_indices.push(i);
            miss_keys.push(key);
        }

        if !miss_indices.is_empty() {
            let bsz = miss_indices.len();
            let arr = PyArray1::from_vec(py, raw_buf)
                .reshape((bsz, RAW60_BYTES))
                .map_err(|e| PyValueError::new_err(format!("reshape failed: {e}")))?;

            let res = eval_fn.call1(py, (arr,))?;
            let (logits_arr, wdl_arr, unc_arr, mlh_arr): (
                PyReadonlyArray2<f32>,
                PyReadonlyArray2<f32>,
                PyReadonlyArray1<f32>,
                PyReadonlyArray1<f32>,
            ) = res.extract(py)?;

            if logits_arr.shape() != [bsz, NUM_MOVES] {
                return Err(PyValueError::new_err(format!(
                    "Expected logits shape [{bsz}, {NUM_MOVES}], got {:?}",
                    logits_arr.shape()
                )));
            }
            if wdl_arr.shape() != [bsz, 3] {
                return Err(PyValueError::new_err(format!(
                    "Expected wdl shape [{bsz}, 3], got {:?}",
                    wdl_arr.shape()
                )));
            }
            if unc_arr.shape() != [bsz] || mlh_arr.shape() != [bsz] {
                return Err(PyValueError::new_err(format!(
                    "Expected unc/mlh shape [{bsz}], got {:?} / {:?}",
                    unc_arr.shape(),
                    mlh_arr.shape()
                )));
            }

            let logits_slice = logits_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("logits array must be contiguous float32"))?;
            let wdl_slice = wdl_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("wdl array must be contiguous float32"))?;
            let unc_slice = unc_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("unc array must be contiguous float32"))?;
            let mlh_slice = mlh_arr
                .as_slice()
                .map_err(|_| PyValueError::new_err("mlh array must be contiguous float32"))?;

            self.total_gpu_batches += 1;

            for (j, &orig_i) in miss_indices.iter().enumerate() {
                let l_row = &logits_slice[j * NUM_MOVES..(j + 1) * NUM_MOVES];
                let w_row = &wdl_slice[j * 3..(j + 1) * 3];
                let ev = build_eval_from_outputs(
                    &items[orig_i].0,
                    l_row,
                    w_row,
                    unc_slice[j],
                    mlh_slice[j],
                    policy_temp,
                );
                self.cache_put(miss_keys[j], ev.clone());
                out[orig_i] = Some(ev);
            }
        }

        for (dup_i, first_i) in dup_links {
            out[dup_i] = out[first_i].clone();
        }

        Ok(out.into_iter().map(|x| x.unwrap()).collect())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn select_child(
        nodes: &[Node],
        parent_idx: usize,
        is_root: bool,
        cpuct: f64,
        cpuct_base: f64,
        cpuct_factor: f64,
        fpu_reduction: f64,
        root_fpu_reduction: f64,
        mlh_weight: f64,
    ) -> usize {
        let parent = &nodes[parent_idx];
        let parent_q_mover = if parent.weight_sum > 0.0 {
            -parent.q_raw()
        } else {
            0.0
        };
        let parent_mlh = parent.mean_mlh();

        let start = parent.children_start as usize;
        let end = start + parent.children_len as usize;

        let mut total_n = 0.0f64;
        let mut visited_policy_mass = 0.0f64;
        for c in &nodes[start..end] {
            let n_eff = c.visits as f64 + c.virtual_loss as f64;
            total_n += n_eff;
            if c.visits > 0 {
                visited_policy_mass += c.prior as f64;
            }
        }

        // Lc0 dynamic log c_puct + Princhess/Monty Gini impurity + KataGo variance scaling
        let base_c = cpuct * (1.0 + cpuct_factor * ((total_n + cpuct_base) / cpuct_base).ln());
        let gini_mult = 0.85 + 0.30 * (parent.gini as f64).clamp(0.0, 1.0);
        let var_mult = 0.85 + 0.30 * (parent.q_var().sqrt() / 0.35).clamp(0.0, 1.5);
        let dyn_cpuct = base_c * gini_mult * var_mult;

        // Lc0 dynamic FPU reduction proportional to sqrt(visited_policy_mass)
        let fpu_red = if is_root {
            root_fpu_reduction
        } else {
            fpu_reduction
        };
        let fpu_value = parent_q_mover - fpu_red * visited_policy_mass.clamp(0.0, 1.0).sqrt();
        let sqrt_total = total_n.max(1.0).sqrt();

        let mut best_score = f64::NEG_INFINITY;
        let mut best_idx = start;

        for ci in start..end {
            let c = &nodes[ci];
            // Proven child bounds override neural heuristics immediately
            if c.bound == Bound::ProvenLoss {
                // Moving into a proven-loss node for opponent = forced win for parent!
                let win_score = 100.0 - (c.mate_ply as f64) * 0.1;
                if win_score > best_score {
                    best_score = win_score;
                    best_idx = ci;
                }
                continue;
            }
            if c.bound == Bound::ProvenWin {
                // Avoid moving into a proven win for opponent unless forced
                let lose_score = -100.0 + (c.mate_ply as f64) * 0.1;
                if lose_score > best_score {
                    best_score = lose_score;
                    best_idx = ci;
                }
                continue;
            }

            let n_eff = c.visits as f64 + c.virtual_loss as f64;
            let mut q_val = if c.bound == Bound::ProvenDraw {
                c.q_raw()
            } else if n_eff > 0.0 {
                c.q()
            } else {
                fpu_value
            };

            // Lc0 MLH conversion bonus when winning/losing decisively
            if mlh_weight > 0.0 && c.visits > 0 && parent_mlh > 0.0 && parent_q_mover.abs() > 0.35 {
                let c_mlh = c.mean_mlh();
                if c_mlh > 0.0 {
                    let sign = if parent_q_mover > 0.0 { 1.0 } else { -1.0 };
                    let delta = (parent_mlh - c_mlh) / 50.0;
                    q_val += (sign * mlh_weight * delta).clamp(-0.03, 0.03);
                }
            }

            let u_val = dyn_cpuct * (c.prior as f64) * sqrt_total / (1.0 + n_eff);
            let score = q_val + u_val;
            if score > best_score {
                best_score = score;
                best_idx = ci;
            }
        }
        best_idx
    }

    #[inline]
    fn expand_node(nodes: &mut Vec<Node>, node_idx: usize, ev: &CachedEval) {
        if nodes[node_idx].expanded {
            return;
        }
        let start = nodes.len() as u32;
        let len = ev.priors.len() as u16;
        nodes.reserve(ev.priors.len());
        for (mv, _m_idx, p) in &ev.priors {
            nodes.push(Node::new(Some(mv.clone()), *p));
        }
        let n = &mut nodes[node_idx];
        n.children_start = start;
        n.children_len = len;
        n.wdl_stm = ev.wdl_stm;
        n.gini = ev.gini;
        n.uncertainty = ev.uncertainty;
        n.expanded = true;
    }

    #[inline]
    fn apply_vl(nodes: &mut [Node], path: &[usize], vl: f32) {
        for &ni in &path[1..] {
            nodes[ni].virtual_loss += vl;
        }
    }

    #[inline]
    fn revert_vl(nodes: &mut [Node], path: &[usize], vl: f32) {
        for &ni in &path[1..] {
            nodes[ni].virtual_loss -= vl;
        }
    }

    /// Score-bounded propagation + KataGo uncertainty-weighted backup.
    #[inline]
    fn backup(
        nodes: &mut [Node],
        path: &[usize],
        leaf_value_stm: f64,
        leaf_weight: f64,
        leaf_mlh: f64,
    ) {
        let mut val = -leaf_value_stm;
        let mut cur_mlh = leaf_mlh;
        for &ni in path.iter().rev() {
            let n = &mut nodes[ni];
            n.visits += 1;
            n.weight_sum += leaf_weight;
            n.value_sum += val * leaf_weight;
            n.value_sq_sum += val * val * leaf_weight;
            if cur_mlh > 0.0 {
                n.mlh_sum += cur_mlh * leaf_weight;
            }
            val = -val;
            if cur_mlh > 0.0 {
                cur_mlh += 1.0;
            }
        }

        // Propagate proven terminal bounds upward from parent of leaf
        if path.len() >= 2 {
            for &ni in path[..path.len() - 1].iter().rev() {
                let cs = nodes[ni].children_start as usize;
                let ce = cs + nodes[ni].children_len as usize;
                if cs == ce {
                    continue;
                }
                let mut best_win_ply = u16::MAX;
                let mut worst_loss_ply = 0u16;
                let mut all_win_for_opp = true;
                let mut all_proven = true;
                let mut has_draw = false;

                for ci in cs..ce {
                    match nodes[ci].bound {
                        Bound::ProvenLoss => {
                            // Opponent is mated -> current node (ni) has a ProvenWin!
                            best_win_ply = best_win_ply.min(nodes[ci].mate_ply.saturating_add(1));
                            all_win_for_opp = false;
                        }
                        Bound::ProvenWin => {
                            worst_loss_ply = worst_loss_ply.max(nodes[ci].mate_ply.saturating_add(1));
                        }
                        Bound::ProvenDraw => {
                            all_win_for_opp = false;
                            has_draw = true;
                        }
                        Bound::None => {
                            all_win_for_opp = false;
                            all_proven = false;
                        }
                    }
                }

                if best_win_ply < u16::MAX {
                    nodes[ni].bound = Bound::ProvenWin;
                    nodes[ni].mate_ply = best_win_ply;
                } else if all_win_for_opp {
                    nodes[ni].bound = Bound::ProvenLoss;
                    nodes[ni].mate_ply = worst_loss_ply;
                } else if all_proven && has_draw {
                    nodes[ni].bound = Bound::ProvenDraw;
                    nodes[ni].mate_ply = 0;
                }
            }
        }
    }

    #[inline]
    fn check_terminal(
        pos: &Chess,
        counts: &FxHashMap<u64, u8>,
        depth: usize,
        contempt: f64,
    ) -> Option<(f64, Bound)> {
        if pos.is_checkmate() {
            return Some((-1.0, Bound::ProvenLoss));
        }
        let draw_val = if depth % 2 == 0 { -contempt } else { contempt };
        if pos.is_stalemate() || pos.is_insufficient_material() || pos.halfmoves() >= 100 {
            return Some((draw_val, Bound::ProvenDraw));
        }
        if depth > 0 {
            let k = zobrist_key(pos);
            if counts.get(&k).copied().unwrap_or(0) >= 2 {
                return Some((draw_val, Bound::ProvenDraw));
            }
        }
        None
    }

    /// Select leader move using Joint (N, Q) LCB top-two selection + Proven Mate override.
    fn pick_best_child_joint(nodes: &[Node], r_start: usize, r_end: usize) -> Option<(usize, bool)> {
        if r_start == r_end {
            return None;
        }
        // 1) Shortest proven mate wins immediately!
        let mut best_win: Option<(usize, u16)> = None;
        for ci in r_start..r_end {
            if nodes[ci].bound == Bound::ProvenLoss {
                let ply = nodes[ci].mate_ply;
                if best_win.map(|(_, bp)| ply < bp).unwrap_or(true) {
                    best_win = Some((ci, ply));
                }
            }
        }
        if let Some((wi, _)) = best_win {
            return Some((wi, true));
        }

        // 2) Filter out proven losses if any non-losing move exists
        let has_non_loss = (r_start..r_end).any(|ci| nodes[ci].bound != Bound::ProvenWin);

        // 3) Find visit leader
        let mut leader = r_start;
        let mut max_visits = 0u32;
        for ci in r_start..r_end {
            let c = &nodes[ci];
            if has_non_loss && c.bound == Bound::ProvenWin {
                continue;
            }
            if c.visits > max_visits
                || (c.visits == max_visits && c.q_raw() > nodes[leader].q_raw())
            {
                max_visits = c.visits;
                leader = ci;
            }
        }

        if max_visits < 12 {
            return Some((leader, false));
        }

        // 4) Joint (N, Q) Top-Two LCB check: allow high-Q close challenger to beat visit leader
        let mut best_idx = leader;
        let mut best_lcb = nodes[leader].q_raw() - 0.12 / (nodes[leader].visits.max(1) as f64).sqrt();
        let min_challenger = (max_visits as f64 * 0.40) as u32;
        for ci in r_start..r_end {
            if ci == leader {
                continue;
            }
            let c = &nodes[ci];
            if has_non_loss && c.bound == Bound::ProvenWin {
                continue;
            }
            if c.visits >= min_challenger {
                let lcb = c.q_raw() - 0.12 / (c.visits.max(1) as f64).sqrt();
                if lcb > best_lcb + 0.015 {
                    best_lcb = lcb;
                    best_idx = ci;
                }
            }
        }
        Some((best_idx, false))
    }
}

#[pymethods]
impl Arl2MCTSEngine {
    #[new]
    #[pyo3(signature = (cache_capacity=200_000))]
    pub fn new(cache_capacity: usize) -> Self {
        Self {
            cache: FxHashMap::default(),
            cache_capacity,
            total_hits: 0,
            total_gpu_batches: 0,
            prev_root_pos: None,
            prev_nodes: Vec::new(),
            prev_policy_temp: 1.35,
        }
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.prev_root_pos = None;
        self.prev_nodes.clear();
    }

    pub fn clear_tree(&mut self) {
        self.prev_root_pos = None;
        self.prev_nodes.clear();
    }

    #[pyo3(signature = (
        fen,
        history_fens,
        eval_root_fn,
        eval_leaf_fn,
        simulations=800,
        batch_size=32,
        cpuct=1.75,
        cpuct_base=19652.0,
        cpuct_factor=2.0,
        fpu_reduction=0.33,
        root_fpu_reduction=0.20,
        policy_temp=1.35,
        uncertainty_beta=2.0,
        mlh_weight=0.015,
        contempt=0.0,
        virtual_loss=1.0,
        temperature=0.0,
        top_k=5,
        reuse_tree=true,
        smart_pruning=true,
        time_budget_ms=0.0,
        max_time_ms=0.0,
        mate_solver_nodes=4000
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &mut self,
        py: Python<'_>,
        fen: &str,
        history_fens: Vec<String>,
        eval_root_fn: PyObject,
        eval_leaf_fn: PyObject,
        simulations: usize,
        batch_size: usize,
        cpuct: f64,
        cpuct_base: f64,
        cpuct_factor: f64,
        fpu_reduction: f64,
        root_fpu_reduction: f64,
        policy_temp: f64,
        uncertainty_beta: f64,
        mlh_weight: f64,
        contempt: f64,
        virtual_loss: f32,
        temperature: f64,
        top_k: usize,
        reuse_tree: bool,
        smart_pruning: bool,
        time_budget_ms: f64,
        max_time_ms: f64,
        mate_solver_nodes: usize,
    ) -> PyResult<Py<PyDict>> {
        let t0 = Instant::now();
        let hits_before = self.total_hits;
        let batches_before = self.total_gpu_batches;

        let root_pos = parse_fen(fen)?;
        let mut base_history: FxHashMap<u64, u8> = FxHashMap::default();
        for hf in &history_fens {
            if let Ok(p) = parse_fen(hf) {
                let k = zobrist_key(&p);
                let c = base_history.entry(k).or_insert(0);
                *c = c.saturating_add(1);
            }
        }
        let root_key = zobrist_key(&root_pos);
        base_history.entry(root_key).or_insert(1);

        // Terminal root guard
        if root_pos.is_game_over() {
            let (q_stm, wdl_stm) = if root_pos.is_checkmate() {
                (-1.0f64, [0.0f32, 0.0f32, 1.0f32])
            } else {
                (0.0f64, [0.0f32, 1.0f32, 0.0f32])
            };
            let out = PyDict::new(py);
            out.set_item("best_move_uci", py.None())?;
            out.set_item("root_q_stm", q_stm)?;
            out.set_item("root_wdl_stm", (wdl_stm[0], wdl_stm[1], wdl_stm[2]))?;
            out.set_item("root_uncertainty", 0.0f32)?;
            out.set_item("pv_uci", PyList::empty(py))?;
            out.set_item("top_moves", PyList::empty(py))?;
            out.set_item("simulations", 0usize)?;
            out.set_item("new_simulations", 0usize)?;
            out.set_item("reused_visits", 0u32)?;
            out.set_item("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0)?;
            out.set_item("nps", 0.0f64)?;
            out.set_item("cache_hits", 0u64)?;
            out.set_item("gpu_batches", 0u64)?;
            out.set_item("mate_found", py.None())?;
            out.set_item("smart_pruned", false)?;
            out.set_item("panic_extended", false)?;
            return Ok(out.into());
        }

        // Clear cache if policy temperature changed noticeably
        if (policy_temp - self.prev_policy_temp).abs() > 0.05 {
            self.cache.clear();
            self.prev_policy_temp = policy_temp;
        }

        // 1) Hybrid CPU Mini Alpha-Beta Exact Mate-Solver (0 GPU calls!)
        if mate_solver_nodes > 0 {
            if let Some((mate_mv, mate_plies)) = find_forced_mate(&root_pos, mate_solver_nodes) {
                let uci = mate_mv.to_uci(CastlingMode::Standard).to_string();
                let wdl_stm = [1.0f32, 0.0f32, 0.0f32];
                let d = PyDict::new(py);
                d.set_item("uci", &uci)?;
                d.set_item("visits", 1u32)?;
                d.set_item("visit_share", 1.0f64)?;
                d.set_item("prior", 1.0f32)?;
                d.set_item("q_stm", 1.0f64)?;
                d.set_item("wdl_stm", (1.0f32, 0.0f32, 0.0f32))?;
                d.set_item("terminal_win", true)?;
                d.set_item("mate_ply", mate_plies)?;
                let top_list = PyList::empty(py);
                top_list.append(d)?;
                let pv_list = PyList::empty(py);
                pv_list.append(&uci)?;

                let out = PyDict::new(py);
                out.set_item("best_move_uci", Some(uci))?;
                out.set_item("root_q_stm", 1.0f64)?;
                out.set_item("root_wdl_stm", (wdl_stm[0], wdl_stm[1], wdl_stm[2]))?;
                out.set_item("root_uncertainty", 0.0f32)?;
                out.set_item("pv_uci", pv_list)?;
                out.set_item("top_moves", top_list)?;
                out.set_item("simulations", 1usize)?;
                out.set_item("new_simulations", 0usize)?;
                out.set_item("reused_visits", 0u32)?;
                out.set_item("elapsed_ms", t0.elapsed().as_secs_f64() * 1000.0)?;
                out.set_item("nps", 0.0f64)?;
                out.set_item("cache_hits", 0u64)?;
                out.set_item("gpu_batches", 0u64)?;
                out.set_item("mate_found", Some(mate_plies))?;
                out.set_item("smart_pruned", true)?;
                out.set_item("panic_extended", false)?;
                self.prev_root_pos = None;
                self.prev_nodes.clear();
                return Ok(out.into());
            }
        }

        // 2) Try Persistent Tree Reuse (0/1/2-ply match)
        let mut reused_visits = 0u32;
        let mut nodes: Vec<Node>;
        let root_eval_unc: f32;
        let root_wdl_stm: [f32; 3];
        let root_initial_q: f64;

        let reused = if reuse_tree {
            self.prev_root_pos
                .as_ref()
                .and_then(|pp| try_reuse_tree(pp, &self.prev_nodes, root_key))
        } else {
            None
        };

        let mut new_sims = 0usize;
        if let Some((rn, _depth_matched)) = reused.filter(|(rn, _)| {
            !rn.is_empty() && rn[0].expanded && rn[0].children_len > 0 && !rn[0].is_proven()
        }) {
            nodes = rn;
            reused_visits = nodes[0].visits;
            root_eval_unc = nodes[0].uncertainty;
            root_wdl_stm = nodes[0].wdl_stm;
            root_initial_q = -nodes[0].q_raw();
        } else {
            // Fresh root evaluated with DEEP K=4..6 callback!
            let root_rep = base_history.get(&root_key).copied().unwrap_or(1).saturating_sub(1);
            let root_eval = self
                .eval_positions_batched(py, &eval_root_fn, &[(root_pos.clone(), root_rep)], policy_temp, true)?
                .pop()
                .unwrap();
            nodes = Vec::with_capacity((simulations * 24).min(1_000_000));
            nodes.push(Node::new(None, 1.0));
            Self::expand_node(&mut nodes, 0, &root_eval);
            let w = 1.0 / (1.0 + uncertainty_beta * (root_eval.uncertainty as f64).clamp(0.0, 0.5));
            Self::backup(&mut nodes, &[0], root_eval.value_stm as f64, w, root_eval.mlh as f64);
            new_sims = 1;
            root_eval_unc = root_eval.uncertainty;
            root_wdl_stm = root_eval.wdl_stm;
            root_initial_q = root_eval.value_stm as f64;
        }

        // 1-Ply Mate-Blunder Shield at root (microseconds, 0 GPU calls):
        // Mark any root child allowing immediate Mate-in-1 as ProvenWin for opponent.
        {
            let rs = nodes[0].children_start as usize;
            let re = rs + nodes[0].children_len as usize;
            for ci in rs..re {
                if nodes[ci].is_proven() {
                    continue;
                }
                if let Some(mv) = nodes[ci].mv.clone() {
                    let mut after = root_pos.clone();
                    after.play_unchecked(&mv);
                    if find_mate_in_1(&after).is_some() {
                        nodes[ci].bound = Bound::ProvenWin;
                        nodes[ci].mate_ply = 1;
                        nodes[ci].expanded = true;
                    }
                }
            }
        }

        // 3) Main Batched PUCT Search Loop
        let bsz_cfg = batch_size.max(1);
        let time_mode = time_budget_ms > 0.0;
        let mut cur_budget_ms = time_budget_ms;
        let cap_time_ms = if max_time_ms > time_budget_ms {
            max_time_ms
        } else {
            time_budget_ms * 2.0
        };
        let sim_target = if time_mode && simulations == 0 {
            1_000_000
        } else {
            simulations.max(1)
        };

        let mut smart_pruned = false;
        let mut panic_extended = false;
        let mut prev_leader: Option<usize> = None;

        while (nodes[0].visits as usize) < sim_target {
            if time_mode {
                let el = t0.elapsed().as_secs_f64() * 1000.0;
                if el >= cur_budget_ms {
                    break;
                }
            }
            if nodes[0].is_proven() && nodes[0].bound == Bound::ProvenWin {
                smart_pruned = true;
                break;
            }

            let cur_batch = (sim_target - (nodes[0].visits as usize)).min(bsz_cfg).max(1);
            let mut pending_paths: Vec<Vec<usize>> = Vec::with_capacity(cur_batch);
            let mut pending_items: Vec<(Chess, u8)> = Vec::with_capacity(cur_batch);
            let mut terminal_items: Vec<(Vec<usize>, f64)> = Vec::new();
            let mut collision_paths: Vec<(Vec<usize>, f32)> = Vec::new();
            let mut in_flight_leaves: FxHashSet<usize> = FxHashSet::default();

            let max_tries = cur_batch * 2;
            let mut tries = 0usize;
            while (pending_paths.len() + terminal_items.len()) < cur_batch && tries < max_tries {
                tries += 1;
                let mut pos = root_pos.clone();
                let mut node_idx = 0usize;
                let mut path: Vec<usize> = Vec::with_capacity(28);
                path.push(0);
                let mut depth = 0usize;
                let mut local_counts = base_history.clone();
                let mut term_val_stm: Option<f64> = None;

                while nodes[node_idx].expanded && nodes[node_idx].children_len > 0 {
                    let child_idx = Self::select_child(
                        &nodes,
                        node_idx,
                        depth == 0,
                        cpuct,
                        cpuct_base,
                        cpuct_factor,
                        fpu_reduction,
                        root_fpu_reduction,
                        mlh_weight,
                    );
                    let mv = nodes[child_idx].mv.clone().unwrap();
                    pos.play_unchecked(&mv);
                    depth += 1;
                    path.push(child_idx);
                    let k = zobrist_key(&pos);
                    let cnt = local_counts.entry(k).or_insert(0);
                    *cnt = cnt.saturating_add(1);
                    node_idx = child_idx;

                    if nodes[node_idx].is_proven() {
                        term_val_stm = Some(match nodes[node_idx].bound {
                            Bound::ProvenLoss => -1.0,
                            Bound::ProvenWin => 1.0,
                            Bound::ProvenDraw => {
                                if depth % 2 == 0 { -contempt } else { contempt }
                            }
                            Bound::None => 0.0,
                        });
                        break;
                    }

                    if !nodes[node_idx].expanded {
                        if let Some((tv, bnd)) = Self::check_terminal(&pos, &local_counts, depth, contempt) {
                            nodes[node_idx].bound = bnd;
                            nodes[node_idx].mate_ply = 0;
                            nodes[node_idx].expanded = true;
                            term_val_stm = Some(tv);
                        } else if find_mate_in_1(&pos).is_some() {
                            // Hybrid fast CPU mate-in-1 inside the tree!
                            nodes[node_idx].bound = Bound::ProvenWin;
                            nodes[node_idx].mate_ply = 1;
                            nodes[node_idx].expanded = true;
                            term_val_stm = Some(1.0);
                        }
                        break;
                    }
                }

                if let Some(tv) = term_val_stm {
                    Self::apply_vl(&mut nodes, &path, virtual_loss);
                    terminal_items.push((path, tv));
                } else {
                    // Collision-free batching: avoid dispatching duplicate unexpanded leaves
                    if !in_flight_leaves.insert(node_idx) {
                        let extra_vl = virtual_loss * 1.5;
                        Self::apply_vl(&mut nodes, &path, extra_vl);
                        collision_paths.push((path, extra_vl));
                        continue;
                    }
                    Self::apply_vl(&mut nodes, &path, virtual_loss);
                    let k = zobrist_key(&pos);
                    let leaf_rep = local_counts.get(&k).copied().unwrap_or(1).saturating_sub(1);
                    pending_paths.push(path);
                    pending_items.push((pos, leaf_rep));
                }
            }

            // Revert extra collision virtual losses before backing up real evals
            for (cpath, evl) in collision_paths {
                Self::revert_vl(&mut nodes, &cpath, evl);
            }

            if !pending_items.is_empty() {
                // Fast K=2 leaf batch evaluation!
                let evals = self.eval_positions_batched(py, &eval_leaf_fn, &pending_items, policy_temp, false)?;
                for (path, ev) in pending_paths.into_iter().zip(evals.into_iter()) {
                    Self::revert_vl(&mut nodes, &path, virtual_loss);
                    let leaf_idx = *path.last().unwrap();
                    if !nodes[leaf_idx].expanded {
                        Self::expand_node(&mut nodes, leaf_idx, &ev);
                    }
                    // KataGo uncertainty-weighted backup
                    let w = 1.0 / (1.0 + uncertainty_beta * (ev.uncertainty as f64).clamp(0.0, 0.5));
                    Self::backup(&mut nodes, &path, ev.value_stm as f64, w, ev.mlh as f64);
                    new_sims += 1;
                }
            }

            for (path, tv) in terminal_items {
                Self::revert_vl(&mut nodes, &path, virtual_loss);
                Self::backup(&mut nodes, &path, tv, 1.0, 0.0);
                new_sims += 1;
            }

            // Panic Time Extension & Smart Pruning check
            let r_start = nodes[0].children_start as usize;
            let r_end = r_start + nodes[0].children_len as usize;
            if r_end > r_start + 1 {
                let mut v1 = 0u32;
                let mut q1 = -1.0f64;
                let mut i1 = r_start;
                let mut v2 = 0u32;
                let mut q2 = -1.0f64;
                for ci in r_start..r_end {
                    let cv = nodes[ci].visits;
                    let cq = nodes[ci].q_raw();
                    if cv > v1 {
                        v2 = v1;
                        q2 = q1;
                        v1 = cv;
                        q1 = cq;
                        i1 = ci;
                    } else if cv > v2 {
                        v2 = cv;
                        q2 = cq;
                    }
                }

                if time_mode {
                    let el = t0.elapsed().as_secs_f64() * 1000.0;
                    if !panic_extended && el >= cur_budget_ms * 0.65 {
                        let switched = prev_leader.map(|pl| pl != i1).unwrap_or(false);
                        let q_dropped = (-nodes[0].q_raw()) < (root_initial_q - 0.15);
                        if switched || q_dropped || root_eval_unc > 0.10 {
                            cur_budget_ms = cap_time_ms;
                            panic_extended = true;
                        }
                    }
                    prev_leader = Some(i1);

                    if smart_pruning && el >= cur_budget_ms * 0.25 && new_sims >= 16 {
                        let rem_ms = (cur_budget_ms - el).max(0.0);
                        let nps_est = (new_sims as f64) / el.max(1.0);
                        let est_rem = (rem_ms * nps_est) as u32;
                        if v2.saturating_add(est_rem) < v1 && q1 >= q2 - 0.01 {
                            smart_pruned = true;
                            break;
                        }
                    }
                } else if smart_pruning && (nodes[0].visits as usize) >= sim_target / 2 && nodes[0].visits >= 64 {
                    let rem_sims = (sim_target.saturating_sub(nodes[0].visits as usize)) as u32;
                    if v2.saturating_add(rem_sims) < v1 && q1 >= q2 - 0.01 {
                        smart_pruned = true;
                        break;
                    }
                }
            }
        }

        // 4) Select final move (Joint (N, Q) Top-Two or temperature sampling)
        let r_start = nodes[0].children_start as usize;
        let r_end = r_start + nodes[0].children_len as usize;
        let mut has_forced_mate = false;

        let chosen_idx = if r_start == r_end {
            None
        } else if temperature <= 1e-6 {
            Self::pick_best_child_joint(&nodes, r_start, r_end).map(|(ci, fm)| {
                has_forced_mate = fm;
                ci
            })
        } else {
            let mut sum_v = 0.0f64;
            let mut weights: Vec<f64> = Vec::with_capacity(r_end - r_start);
            for ci in r_start..r_end {
                let w = (nodes[ci].visits as f64).max(1e-12).powf(1.0 / temperature);
                weights.push(w);
                sum_v += w;
            }
            let seed = t0.elapsed().as_nanos() as u64 ^ root_key ^ (nodes[0].visits as u64);
            let mut rng = XorShift64(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed });
            let r = rng.next_f64() * sum_v;
            let mut acc = 0.0;
            let mut pick = r_start;
            for (offset, w) in weights.iter().enumerate() {
                acc += *w;
                if acc >= r {
                    pick = r_start + offset;
                    break;
                }
            }
            Some(pick)
        };

        let best_move_uci = chosen_idx
            .and_then(|ci| nodes[ci].mv.as_ref())
            .map(|m| m.to_uci(CastlingMode::Standard).to_string());

        let mut child_indices: Vec<usize> = (r_start..r_end).collect();
        child_indices.sort_by(|&i, &j| {
            let a = &nodes[i];
            let b = &nodes[j];
            let aw = a.bound == Bound::ProvenLoss;
            let bw = b.bound == Bound::ProvenLoss;
            bw.cmp(&aw)
                .then_with(|| b.visits.cmp(&a.visits))
                .then_with(|| b.q_raw().partial_cmp(&a.q_raw()).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.prior.partial_cmp(&a.prior).unwrap_or(std::cmp::Ordering::Equal))
        });

        let top_list = PyList::empty(py);
        let total_cv: u32 = child_indices.iter().map(|&ci| nodes[ci].visits).sum::<u32>().max(1);
        for &ci in child_indices.iter().take(top_k) {
            let ch = &nodes[ci];
            let d = PyDict::new(py);
            let uci = ch.mv.as_ref().unwrap().to_uci(CastlingMode::Standard).to_string();
            let q_stm = if ch.visits > 0 { ch.q_raw() } else { -nodes[0].q_raw() };
            let wdl_stm = if ch.visits > 0 && ch.expanded && !ch.is_proven() {
                [ch.wdl_stm[2], ch.wdl_stm[1], ch.wdl_stm[0]]
            } else {
                let win_p = (0.5 * (q_stm + 1.0)).clamp(0.0, 1.0);
                let draw_p = (0.45 * (1.0 - q_stm.abs())).max(0.0);
                let w = (win_p - 0.5 * draw_p).max(0.0);
                let l = ((1.0 - win_p) - 0.5 * draw_p).max(0.0);
                let s = (w + draw_p + l).max(1e-6);
                [(w / s) as f32, (draw_p / s) as f32, (l / s) as f32]
            };
            d.set_item("uci", uci)?;
            d.set_item("visits", ch.visits)?;
            d.set_item("visit_share", (ch.visits as f64) / (total_cv as f64))?;
            d.set_item("prior", ch.prior)?;
            d.set_item("q_stm", q_stm)?;
            d.set_item("wdl_stm", (wdl_stm[0], wdl_stm[1], wdl_stm[2]))?;
            d.set_item("terminal_win", ch.bound == Bound::ProvenLoss)?;
            d.set_item("mate_ply", if ch.bound == Bound::ProvenLoss { Some(ch.mate_ply) } else { None })?;
            top_list.append(d)?;
        }

        // Extract PV up to 10 plies
        let pv_list = PyList::empty(py);
        let mut cur = 0usize;
        for _ in 0..10 {
            let cs = nodes[cur].children_start as usize;
            let ce = cs + nodes[cur].children_len as usize;
            if cs == ce {
                break;
            }
            let Some((next_idx, _)) = Self::pick_best_child_joint(&nodes, cs, ce) else { break; };
            if nodes[next_idx].visits == 0 && nodes[next_idx].bound != Bound::ProvenLoss {
                break;
            }
            let uci = nodes[next_idx]
                .mv
                .as_ref()
                .unwrap()
                .to_uci(CastlingMode::Standard)
                .to_string();
            pv_list.append(uci)?;
            cur = next_idx;
        }

        let root_q_stm = if has_forced_mate {
            1.0
        } else {
            -nodes[0].q_raw()
        };
        let total_visits = nodes[0].visits as usize;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let nps = (new_sims as f64) * 1000.0 / elapsed_ms.max(0.1);

        // Save tree for next move's reuse!
        if reuse_tree {
            self.prev_root_pos = Some(root_pos);
            self.prev_nodes = nodes;
        } else {
            self.prev_root_pos = None;
            self.prev_nodes.clear();
        }

        let out = PyDict::new(py);
        out.set_item("best_move_uci", best_move_uci)?;
        out.set_item("root_q_stm", root_q_stm)?;
        out.set_item("root_wdl_stm", (root_wdl_stm[0], root_wdl_stm[1], root_wdl_stm[2]))?;
        out.set_item("root_uncertainty", root_eval_unc)?;
        out.set_item("pv_uci", pv_list)?;
        out.set_item("top_moves", top_list)?;
        out.set_item("simulations", total_visits)?;
        out.set_item("new_simulations", new_sims)?;
        out.set_item("reused_visits", reused_visits)?;
        out.set_item("elapsed_ms", elapsed_ms)?;
        out.set_item("nps", nps)?;
        out.set_item("cache_hits", self.total_hits - hits_before)?;
        out.set_item("gpu_batches", self.total_gpu_batches - batches_before)?;
        out.set_item("mate_found", if has_forced_mate { Some(1u16) } else { None })?;
        out.set_item("smart_pruned", smart_pruned)?;
        out.set_item("panic_extended", panic_extended)?;
        Ok(out.into())
    }
}
