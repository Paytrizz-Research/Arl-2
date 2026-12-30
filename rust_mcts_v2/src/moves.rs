//! Exact 1,858 canonical move vocabulary matching ``src/arl_chess2/encoding/moves.py``.

use std::sync::OnceLock;

use shakmaty::{Color, File, Move, Role, Square};

pub const NUM_MOVES: usize = 1858;

const QUEEN_DIRS: [(i32, i32); 8] = [
    (0, 1),   // N
    (0, -1),  // S
    (1, 0),   // E
    (-1, 0),  // W
    (1, 1),   // NE
    (-1, 1),  // NW
    (1, -1),  // SE
    (-1, -1), // SW
];

const KNIGHT_JUMPS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

/// Fast O(1) lookup table indexed by ``from_sq * 256 + to_sq * 4 + promo_code``
/// where ``promo_code`` is ``0 = none/queen, 1 = knight, 2 = bishop, 3 = rook``.
struct MoveLookup {
    table: Box<[i16; 64 * 64 * 4]>,
}

static MOVE_LOOKUP: OnceLock<MoveLookup> = OnceLock::new();

fn build_lookup() -> MoveLookup {
    let mut table = Box::new([-1i16; 64 * 64 * 4]);
    let mut idx: i16 = 0;

    // 1) 1,456 queen-like sliding moves (includes queen promotions as promo_code = 0)
    for from_sq in 0..64i32 {
        let f0 = from_sq & 7;
        let r0 = from_sq >> 3;
        for (df, dr) in QUEEN_DIRS {
            for dist in 1..8i32 {
                let f1 = f0 + df * dist;
                let r1 = r0 + dr * dist;
                if (0..8).contains(&f1) && (0..8).contains(&r1) {
                    let to_sq = (r1 << 3) | f1;
                    table[(from_sq as usize) * 256 + (to_sq as usize) * 4] = idx;
                    idx += 1;
                }
            }
        }
    }

    // 2) 336 knight moves
    for from_sq in 0..64i32 {
        let f0 = from_sq & 7;
        let r0 = from_sq >> 3;
        for (df, dr) in KNIGHT_JUMPS {
            let f1 = f0 + df;
            let r1 = r0 + dr;
            if (0..8).contains(&f1) && (0..8).contains(&r1) {
                let to_sq = (r1 << 3) | f1;
                table[(from_sq as usize) * 256 + (to_sq as usize) * 4] = idx;
                idx += 1;
            }
        }
    }

    // 3) 66 underpromotions (canonical rank 6 -> rank 7, promo codes N=1, B=2, R=3)
    for f0 in 0..8i32 {
        let from_sq = (6 << 3) | f0;
        for df in -1..=1i32 {
            let f1 = f0 + df;
            if (0..8).contains(&f1) {
                let to_sq = (7 << 3) | f1;
                for pcode in 1..=3usize {
                    table[(from_sq as usize) * 256 + (to_sq as usize) * 4 + pcode] = idx;
                    idx += 1;
                }
            }
        }
    }

    debug_assert_eq!(idx as usize, NUM_MOVES);
    MoveLookup { table }
}

#[inline]
pub fn mirror_square(sq: usize) -> usize {
    sq ^ 56
}

/// Convert a ``shakmaty::Move`` into canonical ``(from_sq, to_sq, promo_code)`` indices
/// in standard chess coordinates (handling castling king destination carefully).
#[inline]
pub fn move_to_standard_squares(mv: &Move) -> (usize, usize, usize) {
    match *mv {
        Move::Normal {
            from,
            to,
            promotion,
            ..
        } => {
            let pcode = match promotion {
                Some(Role::Knight) => 1,
                Some(Role::Bishop) => 2,
                Some(Role::Rook) => 3,
                _ => 0,
            };
            (from as usize, to as usize, pcode)
        }
        Move::EnPassant { from, to } => (from as usize, to as usize, 0),
        Move::Castle { king, rook } => {
            let to_file = if rook.file() > king.file() {
                File::G
            } else {
                File::C
            };
            let to = Square::from_coords(to_file, king.rank());
            (king as usize, to as usize, 0)
        }
        Move::Put { .. } => (0, 0, 0),
    }
}

/// Encode a legal ``shakmaty::Move`` into canonical index ``0..1857``.
#[inline]
pub fn encode_move_canonical(mv: &Move, turn: Color) -> usize {
    let lookup = MOVE_LOOKUP.get_or_init(build_lookup);
    let (mut from_sq, mut to_sq, pcode) = move_to_standard_squares(mv);
    if turn == Color::Black {
        from_sq = mirror_square(from_sq);
        to_sq = mirror_square(to_sq);
    }
    let idx = lookup.table[from_sq * 256 + to_sq * 4 + pcode];
    debug_assert!(idx >= 0 && (idx as usize) < NUM_MOVES);
    idx as usize
}
