"""NEAT-powered Tetris agent with 2-step lookahead and model playback."""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import neat
import pygame

from src.engine import (
    BOARD_PIXEL_HEIGHT,
    BOARD_PIXEL_WIDTH,
    EMPTY_CELL_COLOR,
    TetrisEngine,
)
from src.heuristics import extract_features
from src.search import PlacementState, apply_action, find_reachable_placements


def _simulate_placement(
    engine: TetrisEngine, placement: PlacementState
) -> TetrisEngine:
    """Return a cloned engine after placing the active piece at `placement`."""
    sim = copy.deepcopy(engine)
    sim.render = False
    if sim.current_piece is not None:
        sim.current_piece.x, sim.current_piece.y, sim.current_piece.rotation = placement
        sim.lock_piece()
        sim.step(None)
    return sim


class TetrisAgent:
    """Evaluates candidate board states using a NEAT feed-forward neural network."""

    def __init__(self, network: neat.nn.FeedForwardNetwork) -> None:
        self.network = network

    @classmethod
    def from_genome_file(
        cls,
        genome_path: Union[str, Path],
        config_path: Union[str, Path],
    ) -> TetrisAgent:
        """Load a pickled NEAT genome and build an agent from `config_path`."""
        config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(config_path),
        )
        with open(genome_path, "rb") as handle:
            genome = pickle.load(handle)

        network = neat.nn.FeedForwardNetwork.create(genome, config)
        return cls(network)

    def _score_state(self, engine: TetrisEngine, include_lookahead: bool) -> float:
        features = extract_features(engine, include_lookahead=include_lookahead)
        return float(self.network.activate(features)[0])

    def choose_best_move(
        self, engine: TetrisEngine, lookahead: bool = True
    ) -> Tuple[List[str], Optional[PlacementState]]:
        """Select the optimal placement and action sequence via 2-step lookahead."""
        candidates = find_reachable_placements(engine)
        if not candidates:
            return [], None

        best_score = float("-inf")
        best_pos: Optional[PlacementState] = None

        for pos in candidates:
            after_current = _simulate_placement(engine, pos)

            if not lookahead or after_current.game_over:
                score = self._score_state(after_current, include_lookahead=False)
                if score > best_score:
                    best_score = score
                    best_pos = pos
                continue

            next_candidates = find_reachable_placements(after_current)
            if not next_candidates:
                score = self._score_state(after_current, include_lookahead=False)
                if score > best_score:
                    best_score = score
                    best_pos = pos
                continue

            for next_pos in next_candidates:
                after_next = _simulate_placement(after_current, next_pos)
                score = self._score_state(after_next, include_lookahead=True)
                if score > best_score:
                    best_score = score
                    best_pos = pos

        if best_pos is None:
            best_pos = next(iter(candidates))

        return candidates[best_pos], best_pos

    def watch(self, fast_mode: bool = False, fps: int = 60) -> int:
        """Launch a Pygame window and watch the agent play until game over."""
        pygame.init()
        pygame.display.set_caption("Tetris AI - NEAT Agent")
        surface = pygame.display.set_mode((BOARD_PIXEL_WIDTH, BOARD_PIXEL_HEIGHT))
        surface.fill(EMPTY_CELL_COLOR)
        clock = pygame.time.Clock()

        engine = TetrisEngine(0, 0, render=True)
        move_queue: List[str] = []
        move_idx = 0
        running = True

        while running and not engine.game_over:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            if not running:
                break

            if fast_mode:
                _, best_pos = self.choose_best_move(engine)
                if best_pos is not None and engine.current_piece is not None:
                    (
                        engine.current_piece.x,
                        engine.current_piece.y,
                        engine.current_piece.rotation,
                    ) = best_pos
                    engine.lock_piece()
            else:
                if move_idx >= len(move_queue):
                    move_idx = 0
                    move_queue, _ = self.choose_best_move(engine)

                if move_queue:
                    apply_action(engine, move_queue[move_idx])
                    move_idx += 1

            engine.step(surface)
            pygame.display.update()
            clock.tick(fps)

        pygame.quit()
        return engine.score


class NEATTrainer:
    """Evolves a population of TetrisAgents across parallel simulated boards."""

    def __init__(
        self,
        config_path: Union[str, Path],
        output_path: Union[str, Path] = Path("models/best_genome.pkl"),
        grid_rows: int = 3,
        grid_cols: int = 8,
        fps: int = 240,
        headless: bool = False,
    ) -> None:
        self.config_path = Path(config_path)
        self.output_path = Path(output_path)
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.fps = fps
        self.headless = headless
        self.max_visible = grid_rows * grid_cols

        self._surface: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None

    def _init_display(self) -> None:
        if self.headless:
            return
        pygame.init()
        pygame.display.set_caption("Tetris AI - NEAT Evolution")
        width = BOARD_PIXEL_WIDTH * self.grid_cols
        height = BOARD_PIXEL_HEIGHT * self.grid_rows
        self._surface = pygame.display.set_mode((width, height))
        self._surface.fill(EMPTY_CELL_COLOR)
        self._clock = pygame.time.Clock()

    def _evaluate_genomes(
        self,
        genomes: List[Tuple[int, Any]],
        config: neat.Config,
    ) -> None:
        active: List[Tuple[TetrisEngine, TetrisAgent, Any]] = []

        for idx, (_, genome) in enumerate(genomes):
            genome.fitness = 0.0
            net = neat.nn.FeedForwardNetwork.create(genome, config)
            agent = TetrisAgent(net)
            col = idx % self.grid_cols
            row = idx // self.grid_cols
            visible = (not self.headless) and (idx < self.max_visible)
            engine = TetrisEngine(
                col * BOARD_PIXEL_WIDTH,
                row * BOARD_PIXEL_HEIGHT,
                render=visible,
            )
            active.append((engine, agent, genome))

        running = True
        while active and running:
            if not self.headless:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False

            if not running:
                break

            active = [item for item in active if not item[0].game_over]
            if not active:
                break

            for idx, (engine, agent, genome) in enumerate(active):
                if not self.headless and idx < self.max_visible:
                    engine.render = True
                    engine.board_x = (idx % self.grid_cols) * BOARD_PIXEL_WIDTH
                    engine.board_y = (idx // self.grid_cols) * BOARD_PIXEL_HEIGHT
                else:
                    engine.render = False

                _, best_pos = agent.choose_best_move(engine)
                if best_pos is not None and engine.current_piece is not None:
                    (
                        engine.current_piece.x,
                        engine.current_piece.y,
                        engine.current_piece.rotation,
                    ) = best_pos
                    engine.lock_piece()

                genome.fitness = float(engine.score)
                engine.step(self._surface)

            if not self.headless and self._clock is not None:
                pygame.display.update()
                self._clock.tick(self.fps)

        if not running:
            raise KeyboardInterrupt("Training window closed by user.")

    def train(self, generations: Optional[int] = None) -> Any:
        """Run NEAT evolution and persist the winning genome to `output_path`."""
        config = neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(self.config_path),
        )

        population = neat.Population(config)
        population.add_reporter(neat.StdOutReporter(True))
        population.add_reporter(neat.StatisticsReporter())

        self._init_display()
        winner = None
        try:
            winner = population.run(self._evaluate_genomes, n=generations)
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.output_path, "wb") as handle:
                pickle.dump(winner, handle)
        except KeyboardInterrupt:
            pass
        finally:
            if not self.headless:
                pygame.quit()

        return winner
