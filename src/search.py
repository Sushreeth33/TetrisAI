"""BFS move generator for discovering all legally reachable piece placements."""

from __future__ import annotations

from collections import deque
from typing import Callable, Deque, Dict, List, Set, Tuple

from src.engine import TetrisEngine

PlacementState = Tuple[int, int, int]  # (x, y, rotation)

# Action identifiers used in move sequences
MOVE_LEFT = "left"
MOVE_RIGHT = "right"
MOVE_DOWN = "down"
ROTATE_CW = "rotate_cw"
ROTATE_CCW = "rotate_ccw"


def apply_action(engine: TetrisEngine, action: str) -> None:
    """Execute a single movement or rotation command on the engine."""
    action_map: Dict[str, Callable[[], object]] = {
        MOVE_LEFT: lambda: engine.move_horizontal(-1),
        MOVE_RIGHT: lambda: engine.move_horizontal(1),
        MOVE_DOWN: engine.move_down,
        ROTATE_CW: engine.rotate_cw,
        ROTATE_CCW: engine.rotate_ccw,
    }
    handler = action_map.get(action)
    if handler is not None:
        handler()


def find_reachable_placements(engine: TetrisEngine) -> Dict[PlacementState, List[str]]:
    """Explore all legally reachable resting states for the active piece via BFS.

    Returns a mapping from (x, y, rotation) to the shortest sequence of
    actions required to navigate the piece there and lock it.
    """
    piece = engine.current_piece
    if piece is None:
        return {}

    origin_x, origin_y, origin_rot = piece.x, piece.y, piece.rotation
    placements: Dict[PlacementState, List[str]] = {}
    visited: Set[PlacementState] = {(origin_x, origin_y, origin_rot)}
    queue: Deque[Tuple[int, int, int, List[str]]] = deque(
        [(origin_x, origin_y, origin_rot, [])]
    )

    num_rotations = piece.num_rotations

    try:
        while queue:
            x, y, rot, path = queue.popleft()

            # Horizontal translations
            for dx, action in ((-1, MOVE_LEFT), (1, MOVE_RIGHT)):
                candidate = (x + dx, y, rot)
                if candidate not in visited:
                    piece.x, piece.y, piece.rotation = candidate
                    if not engine.has_collision():
                        visited.add(candidate)
                        queue.append((*candidate, path + [action]))

            # In-place rotations
            for d_rot, action in ((1, ROTATE_CCW), (-1, ROTATE_CW)):
                next_rot = (rot + d_rot) % num_rotations
                candidate = (x, y, next_rot)
                if candidate not in visited:
                    piece.x, piece.y, piece.rotation = candidate
                    if not engine.has_collision():
                        visited.add(candidate)
                        queue.append((*candidate, path + [action]))

            # Downward step (if blocked, current state is a valid resting placement)
            below = (x, y + 1, rot)
            if below not in visited:
                piece.x, piece.y, piece.rotation = below
                if not engine.has_collision():
                    visited.add(below)
                    queue.append((*below, path + [MOVE_DOWN]))
                elif (x, y, rot) not in placements:
                    placements[(x, y, rot)] = path + [MOVE_DOWN]
    finally:
        piece.x, piece.y, piece.rotation = origin_x, origin_y, origin_rot

    return placements
