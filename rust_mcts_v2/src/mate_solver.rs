//! Hybrid CPU Mini Alpha-Beta Exact Mate-Solver (Mate-in-1 & Mate-in-2, 0 GPU calls).

use shakmaty::{Chess, Move, Position};

/// Return an immediate mate-in-1 move if one exists.
#[inline]
pub fn find_mate_in_1(pos: &Chess) -> Option<Move> {
    let legals = pos.legal_moves();
    for mv in legals {
        let mut next = pos.clone();
        next.play_unchecked(&mv);
        if next.is_checkmate() {
            return Some(mv);
        }
    }
    None
}

/// Exact forced mate-in-2 (depth 3 ply) alpha-beta solver with node cap.
/// Returns ``(move, mate_in_plies)`` where ``1`` = mate-in-1, ``3`` = mate-in-2.
pub fn find_forced_mate(pos: &Chess, max_nodes: usize) -> Option<(Move, u16)> {
    let mut legals = pos.legal_moves();
    if legals.is_empty() {
        return None;
    }

    // 1) Fast exact Mate-in-1 scan first, while collecting checking moves for ordering
    let mut checks: Vec<Move> = Vec::new();
    let mut others: Vec<Move> = Vec::new();
    for mv in legals.drain(..) {
        let mut p1 = pos.clone();
        p1.play_unchecked(&mv);
        if p1.is_checkmate() {
            return Some((mv, 1));
        }
        if p1.is_check() {
            checks.push(mv);
        } else {
            others.push(mv);
        }
    }

    if max_nodes == 0 {
        return None;
    }

    // 2) Exact Mate-in-2: try checking moves first (almost all M2s start with check)
    let mut nodes_visited = 0usize;
    for mv in checks.into_iter().chain(others.into_iter()) {
        if nodes_visited >= max_nodes {
            break;
        }
        let mut p1 = pos.clone();
        p1.play_unchecked(&mv);
        nodes_visited += 1;

        let opp_legals = p1.legal_moves();
        if opp_legals.is_empty() {
            // Stalemate (checkmate already returned above)
            continue;
        }

        let mut all_replies_mated = true;
        for reply in opp_legals {
            if nodes_visited >= max_nodes {
                all_replies_mated = false;
                break;
            }
            let mut p2 = p1.clone();
            p2.play_unchecked(&reply);
            nodes_visited += 1;
            if find_mate_in_1(&p2).is_none() {
                all_replies_mated = false;
                break;
            }
        }
        if all_replies_mated {
            return Some((mv, 3));
        }
    }
    None
}
