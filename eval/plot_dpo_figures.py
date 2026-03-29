#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _temps_and_rates(sweep: Dict[str, Any]) -> Tuple[List[float], List[float], List[float]]:
    items: List[Tuple[float, Dict[str, Any]]] = []
    for k, v in sweep.items():
        try:
            t = float(k)
        except ValueError:
            continue
        items.append((t, v))
    items.sort(key=lambda x: x[0])
    temps = [x[0] for x in items]
    rates = [x[1].get("win_rate", float("nan")) for x in items]
    errs = [x[1].get("stderr", 0.0) for x in items]
    return temps, rates, errs


def plot_winrate_vs_temp(
    sweep: Dict[str, Any],
    title: str,
    out_path: Path,
    label: str = "model",
) -> None:
    import matplotlib.pyplot as plt

    temps, rates, errs = _temps_and_rates(sweep)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(temps, rates, yerr=errs, fmt="-o", capsize=3, label=label, color="#c9a227")
    ax.axhline(0.5, color="k", linestyle="--", linewidth=1, label="tie vs chosen")
    ax.set_xlabel("Sampling temperature")
    ax.set_ylabel("Win rate vs dataset chosen (GPT judge)")
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_evolution(
    evolution: List[Dict[str, Any]],
    temperature: float,
    out_path: Path,
    label: str = "DPO",
) -> None:
    import matplotlib.pyplot as plt

    steps: List[int] = []
    rates: List[float] = []
    errs: List[float] = []
    tkey = str(temperature)
    for row in evolution:
        sweep = row.get("temperature_sweep") or {}
        if tkey not in sweep:
            continue
        steps.append(int(row.get("step", -1)))
        rates.append(sweep[tkey].get("win_rate", float("nan")))
        errs.append(sweep[tkey].get("stderr", 0.0))
    pairs = sorted(zip(steps, rates, errs), key=lambda x: x[0])
    if not pairs:
        print("No evolution points; check --temperature matches JSON keys.", file=sys.stderr)
        return
    steps, rates, errs = zip(*pairs)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(steps, rates, yerr=errs, fmt="-o", capsize=3, label=f"{label} (T={temperature})", color="#c9a227")
    ax.axhline(0.5, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("Training step (examples, from checkpoint)")
    ax.set_ylabel("Win rate vs chosen")
    ax.set_title("Dialogue win rate evolution (paper Fig. 3 right — style)")
    ax.set_ylim(0.2, 0.85)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path", type=str)
    ap.add_argument("--out", type=str, default=None, help="Output PNG for temperature sweep")
    ap.add_argument(
        "--out-prefix",
        type=str,
        default=None,
        help="Write figs as PREFIX_winrate_vs_temp.png and PREFIX_evolution.png",
    )
    ap.add_argument("--label", type=str, default="DPO")
    ap.add_argument(
        "--evolution_temp",
        type=float,
        default=1.0,
        help="Temperature key to use for evolution plot",
    )
    args = ap.parse_args()

    with open(args.json_path) as f:
        data = json.load(f)

    base = Path(args.json_path).with_suffix("")

    if args.out_prefix:
        pre = Path(args.out_prefix)
        pre.parent.mkdir(parents=True, exist_ok=True)
        if "temperature_sweep" in data:
            plot_winrate_vs_temp(
                data["temperature_sweep"],
                "Anthropic-HH win rate vs chosen (paper-style)",
                pre.parent / f"{pre.name}_winrate_vs_temp.png",
                label=args.label,
            )
        if "evolution" in data:
            plot_evolution(
                data["evolution"],
                args.evolution_temp,
                pre.parent / f"{pre.name}_evolution.png",
                label=args.label,
            )
        return

    out = args.out or str(base) + "_fig3.png"
    if "temperature_sweep" not in data:
        print("JSON missing temperature_sweep", file=sys.stderr)
        sys.exit(1)
    plot_winrate_vs_temp(
        data["temperature_sweep"],
        "Anthropic-HH win rate vs chosen",
        Path(out),
        label=args.label,
    )


if __name__ == "__main__":
    main()
