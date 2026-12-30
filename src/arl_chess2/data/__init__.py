"""Data loading and high-purity streaming modules for Arl-2 (80-byte shards)."""

from .dataset import Arl2ShardDataset, filter_records_for_stage
from .shard import ShardWriterV2, load_shard_v2, write_manifest_atomic
from .stream_eval_parquet import (
    group_parquet_table_rows,
    iter_parquet_row_groups,
    parse_grouped_parquet_fens,
)
from .stream_eval_v2 import iter_eval_db_v2_zst, parse_eval_db_record_v2
from .stream_fishtest import (
    iter_fishtest_game_chunks,
    list_fishtest_pgn_files,
    parse_fishtest_comment,
    parse_fishtest_game_chunk,
    parse_fishtest_game_v2,
    parse_fishtest_pgn_gz_bytes,
)
from .stream_games_v2 import iter_games_v2_zst, parse_pgn_game_v2
from .stream_puzzles import SHARP_THEMES, iter_puzzles_v2_zst, parse_puzzle_row_v2

__all__ = [
    "SHARP_THEMES",
    "Arl2ShardDataset",
    "ShardWriterV2",
    "filter_records_for_stage",
    "load_shard_v2",
    "write_manifest_atomic",
    "group_parquet_table_rows",
    "iter_parquet_row_groups",
    "parse_grouped_parquet_fens",
    "iter_eval_db_v2_zst",
    "parse_eval_db_record_v2",
    "iter_fishtest_game_chunks",
    "list_fishtest_pgn_files",
    "parse_fishtest_comment",
    "parse_fishtest_game_chunk",
    "parse_fishtest_game_v2",
    "parse_fishtest_pgn_gz_bytes",
    "iter_games_v2_zst",
    "parse_pgn_game_v2",
    "iter_puzzles_v2_zst",
    "parse_puzzle_row_v2",
]
