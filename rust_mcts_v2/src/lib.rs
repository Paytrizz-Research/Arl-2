mod encoding;
mod mate_solver;
mod mcts;
mod moves;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::{CastlingMode, Chess, Position};

use encoding::{pack_position_raw60, RAW60_BYTES};
use mate_solver::find_forced_mate;
use mcts::Arl2MCTSEngine;
use moves::encode_move_canonical;

/// Debug helper to verify bit-exact 60-byte (24-ch) encoding and move-index parity vs Python.
#[pyfunction]
#[pyo3(signature = (fen, repetition=0))]
fn pack_fen_raw60_debug(fen: &str, repetition: u8) -> PyResult<(Vec<u8>, Vec<(String, u16)>)> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| PyValueError::new_err(format!("Invalid FEN: {e}")))?;
    let pos: Chess = parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("Illegal FEN: {e}")))?;
    let mut raw = vec![0u8; RAW60_BYTES];
    pack_position_raw60(&pos, repetition, &mut raw);

    let turn = pos.turn();
    let mut legal_encoded: Vec<(String, u16)> = Vec::new();
    for mv in pos.legal_moves() {
        let uci = mv.to_uci(CastlingMode::Standard).to_string();
        let idx = encode_move_canonical(&mv, turn) as u16;
        legal_encoded.push((uci, idx));
    }
    Ok((raw, legal_encoded))
}

/// Debug helper for the Hybrid CPU Mate-in-1/2 Alpha-Beta Solver.
#[pyfunction]
#[pyo3(signature = (fen, max_nodes=4000))]
fn solve_mate_debug(fen: &str, max_nodes: usize) -> PyResult<Option<(String, u16)>> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| PyValueError::new_err(format!("Invalid FEN: {e}")))?;
    let pos: Chess = parsed
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("Illegal FEN: {e}")))?;
    Ok(find_forced_mate(&pos, max_nodes)
        .map(|(mv, ply)| (mv.to_uci(CastlingMode::Standard).to_string(), ply)))
}

#[pymodule]
fn arl2_mcts_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Arl2MCTSEngine>()?;
    m.add_function(wrap_pyfunction!(pack_fen_raw60_debug, m)?)?;
    m.add_function(wrap_pyfunction!(solve_mate_debug, m)?)?;
    Ok(())
}
