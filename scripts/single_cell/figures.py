"""Rebuild the two 15-PC manuscript UMAPs from the matched seed-42 forecast."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .study import GROUPS, HERE


def embed(source):
    from umap import UMAP

    with np.load(source) as data:
        np.testing.assert_array_equal(data["target_0"], data["forecast_0"])
        keys = [f"{role}_{t}" for t in range(3) for role in ("control", "target", "forecast")
                if t or role != "forecast"]
        clouds = [data[k] for k in keys]
    x = np.vstack(clouds)
    if x.shape[1] != 15 or not np.isfinite(x).all():
        raise ValueError("The figure requires 15 finite principal components")
    print(f"Embedding {source.stem} ({len(x)} cells)", flush=True)
    # Fit one joint embedding per condition. Include the common baseline only once.
    y = UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.3,
             n_jobs=1).fit_transform(x)
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite UMAP coordinates")
    parts = dict(zip(keys, np.split(y, np.cumsum(list(map(len, clouds)))[:-1])))
    parts["forecast_0"] = parts["target_0"]
    return parts


def plot(embeddings, output):
    microglia = len(embeddings) == 2
    labels = ("Female", "WPT forecast", "Male") if microglia else ("Chimpanzee", "WPT forecast", "Human")
    times = ("Day 3", "Day 14", "Month 5") if microglia else ("Early", "Middle", "Late")
    colors = ("#286197", "#b74412", "#00765b")
    fig = plt.figure(figsize=(12.0, 5.45) if microglia else (7.5, 5.9))
    for j, (name, parts) in enumerate(embeddings.items()):
        left = 0.101 + j * 0.474 if microglia else 0.171
        width = 0.413 if microglia else 0.822
        grid = fig.add_gridspec(3, 3, left=left, right=left+width, bottom=0.01,
                               top=0.844 if microglia else 0.924, wspace=0.032, hspace=0.045)
        if microglia:
            fig.text(left+width/2, 0.956, name, ha="center", va="center",
                     fontsize=16, weight="bold", color="#172833")
        all_xy = np.vstack([v for k, v in parts.items() if k != "forecast_0"])
        center = (all_xy.max(0) + all_xy.min(0)) / 2
        # Expand the limits to the printed panel ratio without cropping any point.
        extent = np.ptp(all_xy, axis=0)
        panel = grid[0, 0].get_position(fig)
        ratio = panel.width * fig.get_figwidth() / (panel.height * fig.get_figheight())
        radius = max(extent[1], extent[0] / ratio) * 0.54
        for i, (role, label, color) in enumerate(zip(("control", "forecast", "target"), labels, colors)):
            for t in range(3):
                ax = fig.add_subplot(grid[i, t])
                ax.set_facecolor("#f8f9fa")
                ax.scatter(*all_xy.T, s=0.56, c="#c2ccd3", alpha=0.29, linewidths=0)
                points = parts[f"{role}_{t}"]
                ax.scatter(*points.T, s=1.4 if microglia else 1.85, c=color, alpha=0.67, linewidths=0)
                ax.set(xlim=center[0]+ratio*np.array([-radius, radius]),
                       ylim=center[1]+np.array([-radius, radius]), xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if not i:
                    ax.set_title(times[t], fontsize=13.5, pad=7, color="#192b36")
                if not t and not j:
                    ax.text(-0.05, 0.5, label.replace(" ", "\n"), transform=ax.transAxes, ha="right",
                            va="center", color=color, fontsize=13.5 if microglia else 12.5, weight="semibold")
    fig.savefig(output, dpi=400, bbox_inches="tight", pad_inches=0.035, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--redraw", action="store_true", help="Reuse saved UMAP coordinates")
    args = parser.parse_args()
    coords = {}
    for name in GROUPS:
        file = args.out / f"{name}_umap.npz"
        if args.redraw:
            with np.load(file) as archive:
                coords[name] = dict(archive)
        else:
            coords[name] = embed(args.out / f"{name}.npz")
            np.savez_compressed(file, **coords[name])
    plot({"organoid": coords["organoid"]}, args.out / "kanton_imputed.png")
    plot({name: coords[name] for name in ("Sham", "SNI")}, args.out / "tansley_imputed.png")


if __name__ == "__main__":
    main()
