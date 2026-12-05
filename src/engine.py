"""Core Tetris game engine: grid state, tetrominoes, bag randomizer, and physics."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pygame

# Board dimensions (21 rows x 10 columns matches standard visible playfield + spawn buffer)
GRID_ROWS = 21
GRID_COLS = 10
SPAWN_X = 3
SPAWN_Y = 0

# Rendering geometry (pixels)
CELL_SIZE = 30
PADDING = CELL_SIZE
GRID_GAP = 1
SIDEBAR_WIDTH = PADDING + 4 * CELL_SIZE
BOARD_PIXEL_HEIGHT = CELL_SIZE * GRID_ROWS + 2 * PADDING
BOARD_PIXEL_WIDTH = CELL_SIZE * GRID_COLS + SIDEBAR_WIDTH + 2 * PADDING

# Classic Tetris line-clear scoring
LINE_CLEAR_SCORES: Dict[int, int] = {
    1: 40,
    2: 100,
    3: 300,
    4: 1200,
}

# Modern dark-mode color palette (RGB)
EMPTY_CELL_COLOR = (18, 22, 30)
FRAME_BG_COLOR = (30, 36, 48)
TEXT_COLOR = (232, 236, 244)
MUTED_TEXT_COLOR = (148, 163, 184)

# Tetromino definitions on a 4x4 local grid (indices 0..15)
TETROMINO_SHAPES: Dict[int, List[List[int]]] = {
    1: [[2, 6, 10, 14], [4, 5, 6, 7]],                                 # I
    2: [[5, 6, 9, 10]],                                               # O
    3: [[6, 7, 9, 10], [2, 6, 7, 11]],                                # S
    4: [[5, 6, 10, 11], [2, 5, 6, 9]],                                # Z
    5: [[2, 6, 9, 10], [5, 6, 7, 11], [2, 3, 6, 10], [1, 5, 6, 7]],   # J
    6: [[2, 6, 10, 11], [3, 5, 6, 7], [1, 2, 6, 10], [5, 6, 7, 9]],   # L
    7: [[2, 5, 6, 7], [2, 5, 6, 10], [5, 6, 7, 10], [2, 6, 7, 10]],   # T
}

TETROMINO_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: EMPTY_CELL_COLOR,
    1: (0, 210, 255),     # I - Cyan
    2: (250, 204, 21),    # O - Amber
    3: (34, 197, 94),     # S - Emerald
    4: (239, 68, 68),     # Z - Coral Red
    5: (59, 130, 246),    # J - Cobalt Blue
    6: (249, 115, 22),    # L - Orange
    7: (168, 85, 247),    # T - Violet
}


@dataclass
class Tetromino:
    """Represents an active or queued tetromino with position and rotation state."""

    x: int
    y: int
    kind: int
    rotation: int = 0

    @property
    def color(self) -> Tuple[int, int, int]:
        return TETROMINO_COLORS[self.kind]

    @property
    def num_rotations(self) -> int:
        return len(TETROMINO_SHAPES[self.kind])

    def rotate(self, step: int) -> None:
        """Advance rotation index modulo the number of orientations for this piece."""
        self.rotation = (self.rotation + step) % self.num_rotations

    def local_cells(self) -> List[int]:
        """Return the 4x4 cell indices for the current orientation."""
        return TETROMINO_SHAPES[self.kind][self.rotation]

    def occupied_coords(self) -> List[Tuple[int, int]]:
        """Return absolute (col, row) board coordinates occupied by this piece."""
        return [
            (cell % 4 + self.x, cell // 4 + self.y)
            for cell in self.local_cells()
        ]


class TetrisEngine:
    """Manages the Tetris playfield, 7-bag piece queue, movement, and collision rules."""

    def __init__(self, board_x: int = 0, board_y: int = 0, render: bool = True) -> None:
        self.board_x = board_x
        self.board_y = board_y
        self.render = render

        self.score: int = 0
        self.game_over: bool = False
        self.grid: List[List[int]] = [[0] * GRID_COLS for _ in range(GRID_ROWS)]

        self._bag: List[int] = []
        self._refill_bag()

        self.current_piece: Optional[Tetromino] = Tetromino(
            SPAWN_X, SPAWN_Y, self._pop_from_bag()
        )
        self.next_piece: Tetromino = Tetromino(
            SPAWN_X, SPAWN_Y, self._pop_from_bag()
        )
        self.held_piece: Optional[Tetromino] = None
        self.can_hold: bool = True
        self.recent_clears: List[int] = [0]

    # ------------------------------------------------------------------
    # 7-Bag Randomizer & Spawning
    # ------------------------------------------------------------------

    def _refill_bag(self) -> None:
        self._bag = list(range(1, 8))
        random.shuffle(self._bag)

    def _pop_from_bag(self) -> int:
        if not self._bag:
            self._refill_bag()
        return self._bag.pop(0)

    def spawn_piece(self) -> bool:
        """Promote next_piece to current_piece and queue a new piece.

        Returns False if the newly spawned piece immediately collides (game over).
        """
        self.current_piece = self.next_piece
        self.next_piece = Tetromino(SPAWN_X, SPAWN_Y, self._pop_from_bag())
        if self.has_collision():
            self.game_over = True
            return False
        return True

    # ------------------------------------------------------------------
    # Bounds & Collision Detection
    # ------------------------------------------------------------------

    @staticmethod
    def is_out_of_bounds(col: int, row: int) -> bool:
        return col < 0 or row < 0 or col >= GRID_COLS or row >= GRID_ROWS

    def has_collision(self) -> bool:
        """Return True if current_piece overlaps walls, floor, or locked blocks."""
        if self.current_piece is None:
            return False

        for col, row in self.current_piece.occupied_coords():
            if self.is_out_of_bounds(col, row) or self.grid[row][col] != 0:
                return True
        return False

    # ------------------------------------------------------------------
    # Piece Movement & Locking
    # ------------------------------------------------------------------

    def move_horizontal(self, dx: int) -> bool:
        """Attempt to shift the active piece left (-1) or right (+1)."""
        if self.current_piece is None:
            return False

        self.current_piece.x += dx
        if self.has_collision():
            self.current_piece.x -= dx
            return False
        return True

    def rotate_cw(self) -> bool:
        """Rotate the active piece clockwise if the resulting state is valid."""
        if self.current_piece is None:
            return False

        self.current_piece.rotate(-1)
        if self.has_collision():
            self.current_piece.rotate(1)
            return False
        return True

    def rotate_ccw(self) -> bool:
        """Rotate the active piece counter-clockwise if the resulting state is valid."""
        if self.current_piece is None:
            return False

        self.current_piece.rotate(1)
        if self.has_collision():
            self.current_piece.rotate(-1)
            return False
        return True

    def move_down(self) -> bool:
        """Move the active piece down one row, locking it if it lands."""
        if self.current_piece is None:
            return False

        self.current_piece.y += 1
        if self.has_collision():
            self.current_piece.y -= 1
            self.lock_piece()
            return False
        return True

    def lock_piece(self) -> None:
        """Write the active piece into the grid and award a drop-depth bonus."""
        if self.current_piece is None:
            return

        highest_row = GRID_ROWS - 1
        for col, row in self.current_piece.occupied_coords():
            if not self.is_out_of_bounds(col, row):
                self.grid[row][col] = self.current_piece.kind
                highest_row = min(highest_row, row)

        self.current_piece = None
        self.can_hold = True
        self.score += highest_row

    def hard_drop(self) -> None:
        """Drop the active piece straight down until it locks."""
        while self.move_down():
            pass

    def hold_piece(self) -> bool:
        """Swap the active piece with the held slot once per drop."""
        if not self.can_hold or self.current_piece is None:
            return False

        if self.held_piece is None:
            self.held_piece = self.current_piece
            self.current_piece = None
        else:
            self.current_piece, self.held_piece = self.held_piece, self.current_piece

        self.held_piece.x = SPAWN_X
        self.held_piece.y = SPAWN_Y
        self.held_piece.rotation = 0
        self.can_hold = False
        return True

    def clear_lines(self) -> int:
        """Remove completed rows, shift upper rows down, and update score."""
        remaining_rows = [row for row in self.grid if 0 in row]
        lines_cleared = GRID_ROWS - len(remaining_rows)

        if lines_cleared > 0:
            empty_rows = [[0] * GRID_COLS for _ in range(lines_cleared)]
            self.grid = empty_rows + remaining_rows
            self.score += LINE_CLEAR_SCORES.get(lines_cleared, 0)

        return lines_cleared

    def step(self, surface: Optional[pygame.Surface] = None) -> bool:
        """Advance one simulation tick: spawn if needed, clear lines, and render.

        Returns False once game over is reached.
        """
        if self.current_piece is None:
            if not self.spawn_piece():
                return False

        cleared = self.clear_lines()
        self.recent_clears.append(cleared)
        if len(self.recent_clears) > 2:
            self.recent_clears.pop(0)

        if self.render and surface is not None:
            self.draw(surface)

        return True

    # ------------------------------------------------------------------
    # Pygame Rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _get_font(size: int) -> pygame.font.Font:
        if not pygame.font.get_init():
            pygame.font.init()
        return pygame.font.Font(None, size)

    def _draw_cell(
        self,
        surface: pygame.Surface,
        col: int,
        row: int,
        color: Tuple[int, int, int],
        offset_x: int = 0,
        offset_y: int = 0,
    ) -> None:
        rect = pygame.Rect(
            self.board_x + offset_x + col * CELL_SIZE + PADDING,
            self.board_y + offset_y + row * CELL_SIZE + PADDING,
            CELL_SIZE - GRID_GAP,
            CELL_SIZE - GRID_GAP,
        )
        pygame.draw.rect(surface, color, rect)

    def _draw_preview_box(
        self,
        surface: pygame.Surface,
        label: str,
        piece: Optional[Tetromino],
        top_row_offset: int,
        label_font: pygame.font.Font,
    ) -> None:
        sidebar_x = (GRID_COLS * CELL_SIZE) + PADDING
        label_surf = label_font.render(label, True, MUTED_TEXT_COLOR)
        surface.blit(
            label_surf,
            (
                self.board_x + sidebar_x + PADDING,
                self.board_y + top_row_offset * CELL_SIZE + PADDING - 22,
            ),
        )

        active_cells = (
            set(TETROMINO_SHAPES[piece.kind][0]) if piece is not None else set()
        )
        for row in range(4):
            for col in range(4):
                cell_idx = row * 4 + col
                color = (
                    TETROMINO_COLORS[piece.kind]
                    if piece is not None and cell_idx in active_cells
                    else EMPTY_CELL_COLOR
                )
                self._draw_cell(
                    surface,
                    col,
                    row,
                    color,
                    offset_x=sidebar_x,
                    offset_y=top_row_offset * CELL_SIZE,
                )

    def draw(self, surface: pygame.Surface) -> None:
        """Render the board background, locked blocks, active piece, and HUD."""
        board_rect = pygame.Rect(
            self.board_x, self.board_y, BOARD_PIXEL_WIDTH, BOARD_PIXEL_HEIGHT
        )
        pygame.draw.rect(surface, FRAME_BG_COLOR, board_rect)

        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                color = TETROMINO_COLORS[self.grid[row][col]]
                self._draw_cell(surface, col, row, color)

        if self.current_piece is not None:
            for col, row in self.current_piece.occupied_coords():
                if not self.is_out_of_bounds(col, row):
                    self._draw_cell(surface, col, row, self.current_piece.color)

        label_font = self._get_font(int(CELL_SIZE * 0.8))
        score_font = self._get_font(int(CELL_SIZE * 1.4))

        self._draw_preview_box(surface, "NEXT", self.next_piece, 1, label_font)
        self._draw_preview_box(surface, "HOLD", self.held_piece, 7, label_font)

        sidebar_x = self.board_x + (GRID_COLS * CELL_SIZE) + 2 * PADDING
        score_y = self.board_y + 13 * CELL_SIZE + PADDING
        surface.blit(label_font.render("SCORE", True, MUTED_TEXT_COLOR), (sidebar_x, score_y))
        surface.blit(score_font.render(str(self.score), True, TEXT_COLOR), (sidebar_x, score_y + 24))

