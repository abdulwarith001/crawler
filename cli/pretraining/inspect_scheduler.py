#!/usr/bin/env python3
"""
CLI GPT Learning Rate Scheduler Inspector & Visualizer tool.

Usage example:
    python inspect_scheduler.py --scheduler warmup_cosine --max-lr 3e-4 --min-lr 3e-5 --warmup-steps 2000 --total-steps 100000 --plot --benchmark
"""

import argparse
import os
import sys
from typing import List

import torch
from torch.optim import SGD

from llm.scheduler.benchmark import SchedulerBenchmark
from llm.scheduler.scheduler_factory import SchedulerFactory
from llm.scheduler.statistics import SchedulerStatistics


def plot_schedule_graph(
    step_history: List[int],
    lr_history: List[float],
    strategy: str,
    output_path: str = "learning_rate_schedule.png",
) -> None:
    """Generate matplotlib line plot of learning rate curve vs training steps."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 5))
        plt.plot(step_history, lr_history, color="#1f77b4", linewidth=2.5, label=f"Strategy: {strategy}")
        plt.title(f"GPT Learning Rate Schedule ({strategy})", fontsize=14, fontweight="bold")
        plt.xlabel("Training Steps", fontsize=12)
        plt.ylabel("Learning Rate (η)", fontsize=12)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"\n[Visualizer] Successfully saved matplotlib graph to '{output_path}'")
    except ImportError:
        print("\n[Visualizer] Note: matplotlib is not installed. Skipping PNG graph generation.")


def print_scheduler_report(
    strategy: str = "warmup_cosine",
    max_lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 2000,
    total_steps: int = 100000,
    power: float = 1.0,
    preview_count: int = 15,
    plot: bool = False,
    benchmark: bool = False,
) -> None:
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    optimizer = SGD([dummy_param], lr=max_lr)

    scheduler = SchedulerFactory.create(
        optimizer=optimizer,
        strategy=strategy,
        max_learning_rate=max_lr,
        min_learning_rate=min_lr,
        warmup_steps=warmup_steps,
        total_training_steps=total_steps,
        power=power,
    )

    stats = SchedulerStatistics.compute(scheduler)

    print("\n==================================================")
    print("        LEARNING RATE SCHEDULER REPORT            ")
    print("==================================================")
    print(f"Scheduler Strategy    : {strategy}")
    print(f"Maximum LR (η_max)    : {max_lr}")
    print(f"Minimum LR (η_min)    : {min_lr}")
    print(f"Warmup Steps          : {warmup_steps:,}")
    print(f"Total Steps           : {total_steps:,}")
    if strategy == "polynomial":
        print(f"Polynomial Power (p)  : {power}")
    print("--------------------------------------------------")
    print("              PROGRESS & METRICS                  ")
    print("--------------------------------------------------")
    print(f"Current Step          : {stats['current_step']}")
    print(f"Current Learning Rate : {stats['current_lr']}")
    print(f"Warmup Progress       : {stats['warmup_progress_pct']}%")
    print(f"Training Progress     : {stats['training_progress_pct']}%")
    print(f"Remaining Steps       : {stats['remaining_steps']:,}")
    print("==================================================")

    # Sample step simulation
    sample_steps = sorted(list(set([
        0,
        int(warmup_steps * 0.25),
        int(warmup_steps * 0.5),
        int(warmup_steps * 0.75),
        warmup_steps,
        int(warmup_steps + (total_steps - warmup_steps) * 0.25),
        int(warmup_steps + (total_steps - warmup_steps) * 0.5),
        int(warmup_steps + (total_steps - warmup_steps) * 0.75),
        total_steps,
        int(total_steps * 1.1),
    ])))

    print("\n--------------------------------------------------")
    print("           LEARNING RATE PREVIEW TABLE            ")
    print("--------------------------------------------------")
    print(f"{'Step':<12} | {'Learning Rate (η)':<20} | {'Phase / Note':<20}")
    print("--------------------------------------------------")

    for s in sample_steps:
        scheduler.step(step=s)
        lr = scheduler.get_last_lr()[0]
        if s == 0:
            note = "Warmup Start"
        elif s < warmup_steps:
            note = "Warmup Phase"
        elif s == warmup_steps:
            note = "Peak η_max Reached"
        elif s < total_steps:
            note = "Cosine Decay"
        elif s == total_steps:
            note = "Floor η_min Reached"
        else:
            note = "Post-Total Floor"

        print(f"{s:<12,} | {lr:<20.8f} | {note:<20}")
    print("--------------------------------------------------")

    if plot:
        step_history = []
        lr_history = []
        num_points = 500
        step_interval = max(1, int(total_steps / num_points))

        for s in range(0, total_steps + 1, step_interval):
            scheduler.step(step=s)
            step_history.append(s)
            lr_history.append(scheduler.get_last_lr()[0])

        plot_schedule_graph(step_history, lr_history, strategy)

    if benchmark:
        print("\nRunning 1,000,000 Step Scheduler Throughput Benchmark...")
        bm = SchedulerBenchmark.run(
            strategy=strategy,
            num_steps=1000000,
            max_lr=max_lr,
            min_lr=min_lr,
            warmup_steps=warmup_steps,
        )
        print("\n==================================================")
        print("          SCHEDULER BENCHMARK REPORT              ")
        print("==================================================")
        print(f"Strategy            : {bm['strategy']}")
        print(f"Total Steps         : {bm['total_steps']:,}")
        print(f"Elapsed Time        : {bm['elapsed_seconds']} sec")
        print(f"Steps / Second      : {bm['steps_per_second']:,}")
        print(f"Avg Step Latency    : {bm['avg_step_latency_ns']} ns ({bm['avg_step_latency_us']} µs)")
        print("==================================================\n")


def main(args_list: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description="CLI GPT Learning Rate Scheduler Inspector & Visualizer")
    parser.add_argument(
        "--scheduler", "-s", type=str, default="warmup_cosine",
        help="Scheduler strategy ('warmup_cosine', 'warmup', 'constant', 'polynomial')"
    )
    parser.add_argument("--max-lr", type=float, default=3e-4, help="Maximum peak learning rate (default: 3e-4)")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Minimum floor learning rate (default: 3e-5)")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Linear warmup steps (default: 2000)")
    parser.add_argument("--total-steps", type=int, default=100000, help="Total training steps (default: 100000)")
    parser.add_argument("--power", type=float, default=1.0, help="Polynomial decay power (default: 1.0)")
    parser.add_argument("--preview", type=int, default=15, help="Number of preview steps (default: 15)")
    parser.add_argument("--plot", action="store_true", help="Generate matplotlib graph plot")
    parser.add_argument("--benchmark", action="store_true", help="Run 1,000,000 step benchmark")

    args = parser.parse_args(args_list)

    print_scheduler_report(
        strategy=args.scheduler,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        total_steps=args.total_steps,
        power=args.power,
        preview_count=args.preview,
        plot=args.plot,
        benchmark=args.benchmark,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
