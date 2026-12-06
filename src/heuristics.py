"""Board heuristic feature extractors for evaluating Tetris game states."""

from __future__ import annotations

from typing import List, Sequence, Tuple

from src.engine import GRID_COLS, GRID_ROWS, TetrisEngine


def column_heights(grid: Sequence[Sequence[int]]) -> List[int]:
    """Return the occupied height (from the bottom) for each column."""
    heights = [0] * GRID_COLS
    for col in range(GRID_COLS):
        for row in range(GRID_ROWS):
            if grid[row][col] != 0:
                heights[col] = GRID_ROWS - row
                break
    return heights


def max_height(grid: Sequence[Sequence[int]]) -> int:
    """Return the maximum column height across the playfield."""
    heights = column_heights(grid)
    return max(heights) if heights else 0


def bumpiness(grid: Sequence[Sequence[int]]) -> int:
    """Return total surface irregularity: sum of |h[i] - h[i+1]| across columns."""
    heights = column_heights(grid)
    return sum(abs(heights[i] - heights[i + 1]) for i in range(GRID_COLS - 1))


def count_holes(grid: Sequence[Sequence[int]]) -> Tuple[int, int]:
    """Count enclosed and partially enclosed empty cells below locked blocks.

    Returns:
        (true_holes, partial_holes):
            - true_holes: Empty cells with a block above, a floor/block below,
              and solid walls or blocks on both left and right sides.
            - partial_holes: Covered empty cells with a floor/block below that
              still have at least one open horizontal neighbor.
    """
    true_holes = 0
    partial_holes = 0

    for col in range(GRID_COLS):
        seen_block = False
        for row in range(GRID_ROWS):
            if grid[row][col] != 0:
                seen_block = True
                continue

            above_blocked = row == 0 or grid[row - 1][col] != 0
            below_blocked = row == GRID_ROWS - 1 or grid[row + 1][col] != 0

            if (above_blocked or seen_block) and below_blocked:
                left_blocked = col == 0 or grid[row][col - 1] != 0
                right_blocked = col == GRID_COLS - 1 or grid[row][col + 1] != 0
                side_walls = int(left_blocked) + int(right_blocked)

                if side_walls == 2:
                    true_holes += 1
                else:
                    partial_holes += 1

    return true_holes, partial_holes


def cleared_lines(engine: TetrisEngine, include_lookahead: bool = False) -> int:
    """Return lines cleared on the latest step (optionally including lookahead)."""
    if not engine.recent_clears:
        return 0
    if include_lookahead:
        return sum(engine.recent_clears[-2:])
    return engine.recent_clears[-1]


def extract_features(
    engine: TetrisEngine, include_lookahead: bool = False
) -> List[int]:
    """Extract the 6-element heuristic vector fed into the NEAT network.

    Feature order:
        [score, true_holes, partial_holes, max_height, bumpiness, cleared_lines]
    """
    true_holes, partial_holes = count_holes(engine.grid)
    heights = column_heights(engine.grid)
    peak_height = max(heights) if heights else 0
    surface_bumpiness = sum(
        abs(heights[i] - heights[i + 1]) for i in range(GRID_COLS - 1)
    )
    lines = cleared_lines(engine, include_lookahead=include_lookahead)

    return [
        engine.score,
        true_holes,
        partial_holes,
        peak_height,
        surface_bumpiness,
        lines,
    ]


def score_linear(
    engine: TetrisEngine,
    weights: Sequence[float],
    include_lookahead: bool = False,
) -> float:
    """Compute a manual weighted sum of the 6 board heuristics."""
    features = extract_features(engine, include_lookahead=include_lookahead)
    return sum(w * f for w, f in zip(weights, features))
