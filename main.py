"""Unified CLI entrypoint for playing, training, and watching the Tetris AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import pygame

from src.agent import NEATTrainer, TetrisAgent
from src.engine import (
    BOARD_PIXEL_HEIGHT,
    BOARD_PIXEL_WIDTH,
    EMPTY_CELL_COLOR,
    TetrisEngine,
)

DEFAULT_CONFIG = Path("config/neat_config.txt")
DEFAULT_MODEL = Path("models/best_genome.pkl")


def run_manual_game(fps: int = 60, drop_interval_ms: int = 500) -> int:
    """Launch an interactive manual Tetris session with keyboard controls."""
    pygame.init()
    pygame.display.set_caption("Tetris - Manual Mode")
    surface = pygame.display.set_mode((BOARD_PIXEL_WIDTH, BOARD_PIXEL_HEIGHT))
    surface.fill(EMPTY_CELL_COLOR)
    clock = pygame.time.Clock()

    engine = TetrisEngine(0, 0, render=True)
    last_drop = pygame.time.get_ticks()
    running = True

    while running and not engine.game_over:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    engine.move_horizontal(-1)
                elif event.key == pygame.K_RIGHT:
                    engine.move_horizontal(1)
                elif event.key == pygame.K_DOWN:
                    engine.move_down()
                elif event.key == pygame.K_UP:
                    engine.rotate_cw()
                elif event.key == pygame.K_z:
                    engine.rotate_ccw()
                elif event.key == pygame.K_SPACE:
                    engine.hard_drop()
                elif event.key in (pygame.K_c, pygame.K_LSHIFT, pygame.K_RSHIFT):
                    engine.hold_piece()

        if not running:
            break

        now = pygame.time.get_ticks()
        if now - last_drop >= drop_interval_ms:
            engine.move_down()
            last_drop = now

        engine.step(surface)
        pygame.display.update()
        clock.tick(fps)

    pygame.quit()
    print(f"Final score: {engine.score}")
    return engine.score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Tetris AI powered by NEAT and BFS move search."
    )
    parser.add_argument(
        "--mode",
        choices=("watch", "train", "play"),
        default="watch",
        help="Execution mode: watch trained AI, train new model, or play manually.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the NEAT configuration file.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to the pickled NEAT genome file.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Place pieces directly without step-by-step animation (watch mode).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable Pygame rendering during training for faster evolution.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Maximum number of NEAT generations to run (train mode).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target frame rate for watch/play modes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "play":
        run_manual_game(fps=args.fps)
    elif args.mode == "train":
        trainer = NEATTrainer(
            config_path=args.config,
            output_path=args.model,
            headless=args.headless,
        )
        winner = trainer.train(generations=args.generations)
        if winner is not None:
            print(f"Training complete. Best genome saved to {args.model}")
    else:
        if not args.model.exists():
            raise FileNotFoundError(
                f"Model file not found at '{args.model}'. Run '--mode train' first."
            )
        agent = TetrisAgent.from_genome_file(args.model, args.config)
        final_score = agent.watch(fast_mode=args.fast, fps=args.fps)
        print(f"Final score reached: {final_score}")


if __name__ == "__main__":
    main()
