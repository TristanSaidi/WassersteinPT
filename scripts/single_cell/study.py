"""Matched Kanton and Tansley forecasts on standardized PC clouds."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from src.cf_recon import reconstruct_cf
from src.pt import W2EuclideanTangent
from src.wpt.matern import project

HERE = Path(__file__).resolve().parent
GROUPS = {
    "organoid": ("kanton/clouds.npz", ("early", "mid", "late"),
                 "74de7d08e0813a8a2c5cdd30f873100d00e0c71d121dc067f929925a6b977b78"),
    "Sham": ("tansley/Sham.npz", ("day3", "day14", "5months"),
             "2770593d4479e468bcaf569b860f4191ae43cf36382c9e17b9ffced61d40d500"),
    "SNI": ("tansley/SNI.npz", ("day3", "day14", "5months"),
            "8354b4da70e06ab3ac50871b1f0a2ea9eb90c6775424283bccd47d86a2b22096"),
}
DIMS = (2, 3, 5, 7, 10, 15, 20)
PRIMARY_CAP = 5120
CHECK_CAP = 2048
DRAWS = ((PRIMARY_CAP, 42), (PRIMARY_CAP, 43), (PRIMARY_CAP, 44), (CHECK_CAP, 42))


def read_clouds(source, condition):
    path, times, expected = GROUPS[condition]
    if source.is_dir():
        data = (source / path).read_bytes()
    else:
        with ZipFile(source) as z:
            data = z.read("WPT/scRNA-seq/" + path)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected input file for {condition}: {path}")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return {f"{key}_{t}": archive[f"{key}_{t}"] for key in ("control", "target") for t in times}


def draw(clouds, condition, cap, seed):
    """Same row order across PC counts, same permutation across caps."""
    factor = min(1, cap / max(map(len, clouds.values())))
    samples, manifest = [], []
    for i, (name, data) in enumerate(clouds.items()):
        rng = np.random.default_rng([seed, list(GROUPS).index(condition), i])
        count = round(len(data) * factor)
        idx = np.sort(rng.permutation(len(data))[:count])
        samples.append(np.asarray(data[idx], dtype=float))
        manifest.append(dict(condition=condition, cap=cap, seed=seed, group=name,
                             raw=len(data), kept=count, index_sha256=sha256(idx.astype("<i8").tobytes()).hexdigest()))
    return samples, manifest


def w2(x, weights, observed):
    """Euclidean W2 with the forecast masses and uniform observed masses."""
    import ot

    a = np.asarray(weights, dtype=float)
    b = np.full(len(observed), 1.0 / len(observed))
    cost = cdist(x, observed, metric="sqeuclidean")
    value, log = ot.emd2(a / a.sum(), b, cost, numItermax=10_000_000, log=True)
    if log.get("warning") or not np.isfinite(value) or value < 0:
        raise ArithmeticError(f"Invalid OT score {value}, {log.get('warning')}")
    return float(np.sqrt(value))


def forecast(control, baseline):
    """Two weighted gradient projections per interval, without follow-up targets."""
    diagnostics = []

    def matern(tangent):
        mu = tangent.src_measure
        v, info = project(mu.locs, tangent.vels, mu.weights, return_info=True)
        diagnostics.append({key: info[key] for key in
                            ("n", "n_eff", "ridge", "length_in_pc_units", "iterations", "relative_residual")})
        return W2EuclideanTangent(mu, vels=v)

    curve = reconstruct_cf(control, baseline, n=2, project=matern, tol=1e-6)
    return curve, diagnostics


def run_case(job):
    condition, cap, seed, pcs, samples, out = job
    with threadpool_limits(limits=1):
        arrays = [np.ascontiguousarray(x[:, :pcs]) for x in samples]
        control, target = arrays[:3], arrays[3:]
        curve, fits = forecast(control, target[0])
        key = dict(condition=condition, cap=cap, seed=seed, pcs=pcs)
        scores = []
        for i, time in enumerate(GROUPS[condition][1][1:], start=1):
            pred = curve[i]
            if len(pred.locs) != len(target[0]) or not np.allclose(
                    pred.weights, 1 / len(target[0]), rtol=0, atol=1e-9):
                raise ArithmeticError("Forecast endpoint masses changed")
            if condition == "organoid":
                shifted = target[0] + control[i].mean(0) - control[0].mean(0)
            else:
                shifted = control[i] + (target[0].mean(0) - control[0].mean(0))
            methods = {"matern": (pred.locs, pred.weights), "mean_shift": (shifted, np.ones(len(shifted)))}
            if condition != "organoid":
                methods["day3_carry_forward"] = target[0], np.ones(len(target[0]))
            for method, (x, weights) in methods.items():
                scores.append(dict(**key, time=time, method=method, w2=w2(x, weights, target[i])))
        if pcs == 15 and seed == 42 and cap == PRIMARY_CAP:
            clouds = out / f"{condition}.npz"
            tmp = clouds.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{
                f"{role}_{i}": a for role, group in (("control", control), ("target", target),
                                                      ("forecast", [m.locs for m in curve]))
                for i, a in enumerate(group)})
            tmp.replace(clouds)
    return scores, [dict(**key, step=i, **row) for i, row in enumerate(fits, 1)]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def checkpointed_case(job, resume):
    """Reuse only completed cases from this sample design and implementation."""
    condition, cap, seed, pcs, samples, out = job
    checkpoint = out / "cases" / f"{condition}-{cap}-{seed}-{pcs}.json"
    checkpoint.parent.mkdir(exist_ok=True)
    digest = sha256()
    for path in (Path(__file__), Path(__file__).parents[2] / "src" / "pt.py",
                 Path(__file__).parents[2] / "src" / "cf_recon.py",
                 Path(__file__).parents[2] / "src" / "wpt" / "matern.py"):
        digest.update(path.read_bytes())
    for cloud in samples:
        digest.update(str(cloud.shape).encode())
        digest.update(cloud.tobytes())
    save_clouds = pcs == 15 and seed == 42 and cap == PRIMARY_CAP
    if resume and checkpoint.exists() and (not save_clouds or (out / f"{condition}.npz").exists()):
        data = json.loads(checkpoint.read_text())
        if data["digest"] == digest.hexdigest():
            return data["scores"], data["fits"]

    scores, fits = run_case(job)
    tmp = checkpoint.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(scores=scores, fits=fits, digest=digest.hexdigest()), allow_nan=False))
    tmp.replace(checkpoint)
    return scores, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="WPT_bundle.zip or its extracted WPT/scRNA-seq directory")
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse completed forecasts in the output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, manifest = [], []
    for condition in GROUPS:
        clouds = read_clouds(args.source, condition)
        for cap, seed in DRAWS:
            samples, indices = draw(clouds, condition, cap, seed)
            manifest.extend(indices)
            jobs.extend((condition, cap, seed, pcs, samples, args.out) for pcs in DIMS)
    write_csv(args.out / "draws.csv", manifest)
    # Interleave conditions and run the figure panels early.
    jobs.sort(key=lambda j: (j[1] != PRIMARY_CAP, j[2], j[3] != 15, j[3]))
    # Release dense transport workspaces between cases on memory-limited machines.
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(checkpointed_case, job, args.resume): job[:4] for job in jobs}
        done = {}
        for future in as_completed(futures):
            case = futures[future]
            done[case] = future.result()
            print(f"{len(done)}/{len(jobs)}", *case, flush=True)
    for i, name in enumerate(("scores", "fits")):
        write_csv(args.out / f"{name}.csv", [row for k in sorted(done) for row in done[k][i]])


if __name__ == "__main__":
    main()
