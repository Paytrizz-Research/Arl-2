//! Bit-exact 60-byte 24-channel canonical encoder matching ``src/arl_chess2/encoding/board.py``.
//!
//! Layout (60 bytes exact):
//!   0..32   packed square nibbles (0=empty, 1..6=own P..K, 7..12=opp p..k, canonical)
//!   32..40  own_atk  (u64 LE, canonical)
//!   40..48  opp_atk  (u64 LE, canonical)
//!   48..56  pinned   (u64 LE, canonical)
//!   56      castling (bit 0=own K, 1=own Q, 2=opp K, 3=opp Q)
//!   57      ep_sq    (canonical square 0..63 or 255)
//!   58      rule50   (clamped 0..255)
//!   59      flags    (bits 0..1=rep(0..2), bit 2=in_check)

use shakmaty::{Board, Chess, Color, EnPassantMode, Position, Role, Square};

use crate::moves::mirror_square;

pub const RAW60_BYTES: usize = 60;

const DIRS: [(i32, i32, bool); 8] = [
    (0, 1, true),   // N (ortho)
    (0, -1, true),  // S
    (1, 0, true),   // E
    (-1, 0, true),  // W
    (1, 1, false),  // NE (diag)
    (-1, 1, false), // NW
    (1, -1, false), // SE
    (-1, -1, false),// SW
];

/// Compute bitboard of own pieces pinned to own king (exact ray walk matching python-chess).
#[inline]
fn compute_pinned_bb(board: &Board, stm: Color) -> u64 {
    let Some(king_sq) = board.king_of(stm) else {
        return 0;
    };
    let opp = stm.other();
    let kf = (king_sq as usize & 7) as i32;
    let kr = (king_sq as usize >> 3) as i32;
    let mut pinned = 0u64;

    for (df, dr, is_ortho) in DIRS {
        let mut f = kf + df;
        let mut r = kr + dr;
        let mut candidate_sq: Option<usize> = None;

        while (0..8).contains(&f) && (0..8).contains(&r) {
            let sq_idx = ((r << 3) | f) as usize;
            let sq = Square::new(sq_idx as u32);
            if let Some(piece) = board.piece_at(sq) {
                if piece.color == stm {
                    if candidate_sq.is_none() {
                        candidate_sq = Some(sq_idx);
                    } else {
                        // Two own pieces on same ray -> no pin
                        break;
                    }
                } else {
                    // Opponent piece found
                    if let Some(cand) = candidate_sq {
                        let is_pinner = if is_ortho {
                            piece.role == Role::Rook || piece.role == Role::Queen
                        } else {
                            piece.role == Role::Bishop || piece.role == Role::Queen
                        };
                        if is_pinner {
                            pinned |= 1u64 << cand;
                        }
                    }
                    let _ = opp;
                    break;
                }
            }
            f += df;
            r += dr;
        }
    }
    pinned
}

/// Pack ``pos`` into 60 canonical bytes matching ``board_to_tensor_24ch`` bit-for-bit.
#[inline]
pub fn pack_position_raw60(pos: &Chess, repetition: u8, out: &mut [u8]) {
    debug_assert!(out.len() >= RAW60_BYTES);
    let turn = pos.turn();
    let opp = turn.other();
    let flip = turn == Color::Black;
    let board = pos.board();

    let mut nibbles = [0u8; 64];
    let mut own_atk = 0u64;
    let mut opp_atk = 0u64;

    for (sq, piece) in board.iter() {
        let mut csq = sq as usize;
        if flip {
            csq = mirror_square(csq);
        }
        let mut code = match piece.role {
            Role::Pawn => 1u8,
            Role::Knight => 2u8,
            Role::Bishop => 3u8,
            Role::Rook => 4u8,
            Role::Queen => 5u8,
            Role::King => 6u8,
        };
        let atk = board.attacks_from(sq).0;
        if piece.color == turn {
            own_atk |= atk;
        } else {
            code += 6;
            opp_atk |= atk;
        }
        nibbles[csq] = code;
    }

    for i in 0..32 {
        out[i] = nibbles[i * 2] | (nibbles[i * 2 + 1] << 4);
    }

    let mut pinned = compute_pinned_bb(board, turn);
    if flip {
        // Vertical flip of a 64-bit little-endian chess bitboard is exactly byte reversal
        own_atk = own_atk.swap_bytes();
        opp_atk = opp_atk.swap_bytes();
        pinned = pinned.swap_bytes();
    }

    out[32..40].copy_from_slice(&own_atk.to_le_bytes());
    out[40..48].copy_from_slice(&opp_atk.to_le_bytes());
    out[48..56].copy_from_slice(&pinned.to_le_bytes());

    let rights = pos.castles().castling_rights();
    let (own_k, own_q, opp_k, opp_q) = if turn == Color::White {
        (Square::H1, Square::A1, Square::H8, Square::A8)
    } else {
        (Square::H8, Square::A8, Square::H1, Square::A1)
    };
    let mut castling = 0u8;
    if rights.contains(own_k) {
        castling |= 1;
    }
    if rights.contains(own_q) {
        castling |= 2;
    }
    if rights.contains(opp_k) {
        castling |= 4;
    }
    if rights.contains(opp_q) {
        castling |= 8;
    }
    let _ = opp;
    out[56] = castling;

    out[57] = match pos.ep_square(EnPassantMode::Always) {
        Some(ep_sq) => {
            let mut idx = ep_sq as usize;
            if flip {
                idx = mirror_square(idx);
            }
            idx as u8
        }
        None => 255,
    };

    out[58] = pos.halfmoves().min(255) as u8;
    let rep_clamped = repetition.min(2);
    let in_check_bit = if pos.is_check() { 4u8 } else { 0u8 };
    out[59] = rep_clamped | in_check_bit;
}
