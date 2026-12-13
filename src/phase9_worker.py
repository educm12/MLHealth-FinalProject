"""Run Phase 9 training and predictive checks outside the Jupyter kernel."""
import gc
import hashlib
import json
import os
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from time import perf_counter

# Set the thread limits before NumPy and its dependencies load.
if __name__ == "__main__":
    thread_count = int(os.environ.get("PHASE9_THREADS", "1"))
    if thread_count < 1:
        raise ValueError("PHASE9_THREADS must be a positive integer.")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[variable] = str(thread_count)

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(os.environ.get("PHASE9_ROOT", Path(__file__).resolve().parents[1]))
PROCESSED = ROOT / "data" / "processed"
COUNTS_PATH = PROCESSED / "breast_cancer_filtered_counts.h5ad"
HVG_PATH = PROCESSED / "breast_cancer_hvg.h5ad"
PCA_PATH = PROCESSED / "breast_cancer_pca.h5ad"
REPORT = ROOT / "reports" / "phase9"
METRICS = REPORT / "metrics"
FIGURES = REPORT / "figures"
LATENT_DIR = ROOT / "results" / "models" / "phase9_latents"
PPC_MODELS = ROOT / "results" / "models" / "phase9_ppc"
PARTS = METRICS / "ppc_parts"

SEED = 42
CONFIG = {
    "seed": SEED,
    "layer": "counts",
    "n_latent": 10,
    "gene_likelihood": "nb",
    "max_epochs": 50,
    "train_size": 0.9,
    "batch_size": 256,
    "early_stopping_patience": 15,
    "n_neighbors": 15,
    "metric": "euclidean",
    "neighbor_search": "pynndescent",
    "leiden_resolution": 1.0,
    "leiden_iterations": 2,
    "grid_seeds": [42, 43, 44, 45, 46],
    "grid_latent": [5, 20],
    "grid_hvg": [1000, 3000],
    "grid_resolutions": [0.5, 1.0, 2.0],
    "leiden_seeds": [42, 43, 44],
    "ppc_folds": 3,
    "ppc_replicates": 20,
    "ppc_min_cells_type": 200,
    "ppc_min_gene_mean": 0.01,
    "ppc_chunk": 4096,
    "ppc_batch_size": 1024,
}
EXPECTED_SHAPE = (98_382, 2_000)
TARGET_SUM = 10_000
N_HVG = EXPECTED_SHAPE[1]
LIKELIHOODS = ("nb", "zinb")
LABELS = {"celltype_major": "major"}
RUNS_CSV = METRICS / "phase9_robustness_runs.csv"
BASELINE_ID = f"seed_{SEED}"
HVG_SIGNATURE_PATH = METRICS / "phase9_hvg_signature.json"
base = {"n_latent": CONFIG["n_latent"], "n_hvg": N_HVG, "batch_key": None}
runs = [dict(run_id=f"seed_{seed}", factor="seed", level=str(seed), seed=seed, **base)
        for seed in CONFIG["grid_seeds"]]
runs += [dict(run_id=f"latent_{size}", factor="latent dimensions", level=str(size), seed=SEED,
              **{**base, "n_latent": size}) for size in CONFIG["grid_latent"]]
runs += [dict(run_id=f"hvg_{size}", factor="HVG count", level=str(size), seed=SEED,
              **{**base, "n_hvg": size}) for size in CONFIG["grid_hvg"]]
runs.append(dict(run_id="donor_batch", factor="patient integration", level="donor_id as batch",
                 seed=SEED, **{**base, "batch_key": "donor_id"}))
assert BASELINE_ID in {run["run_id"] for run in runs}

RUNS = runs


def load_input():
    adata = ad.read_h5ad(HVG_PATH)
    adata.obs["donor_id"] = adata.obs["donor_id"].astype(str)
    for column, short in (("celltype_minor", "minor"), ("celltype_subset", "subset")):
        if column in adata.obs and not adata.obs[column].isna().any():
            LABELS[column] = short
    return adata


@lru_cache(maxsize=32)
def _file_sha256(path, size, modified_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_sha256(path):
    stat = path.stat()
    return _file_sha256(path, stat.st_size, stat.st_mtime_ns)


def hvg_signature():
    return json.dumps({
        "hvg_input_sha256": input_sha256(HVG_PATH),
        "counts_input_sha256": input_sha256(COUNTS_PATH),
        "sizes": sorted(set(CONFIG["grid_hvg"]) | {N_HVG}),
        "selection": {"target_sum": TARGET_SUM, "flavor": "seurat", "batch_key": "donor_id"},
    }, sort_keys=True)


def hvg_ready():
    return (
        HVG_SIGNATURE_PATH.is_file()
        and HVG_SIGNATURE_PATH.read_text(encoding="utf-8") == hvg_signature()
        and all((METRICS / f"phase9_hvg_{size}_genes.csv").is_file()
                for size in {*CONFIG["grid_hvg"], N_HVG})
    )


def part_signature():
    keys = ("seed", "layer", "n_latent", "max_epochs", "train_size", "batch_size",
            "early_stopping_patience", "ppc_folds", "ppc_replicates", "ppc_min_cells_type",
            "ppc_min_gene_mean", "ppc_chunk", "ppc_batch_size")
    return json.dumps({
        **{key: CONFIG[key] for key in keys},
        "hvg_input_sha256": input_sha256(HVG_PATH),
    }, sort_keys=True)


def assign_donor_folds(donor_sizes, n_folds, seed):
    """Keep donors intact and balance the total number of cells per fold."""
    rng = np.random.default_rng(seed)
    donors = np.array(donor_sizes.index)
    order = rng.permutation(len(donors))
    donors, sizes = donors[order], donor_sizes.to_numpy()[order]
    fold_sizes = np.zeros(n_folds)
    assignment = {}
    largest_first = np.argsort(-sizes, kind="stable")
    for donor, cell_count in zip(donors[largest_first], sizes[largest_first]):
        fold = int(np.argmin(fold_sizes))
        assignment[donor] = fold
        fold_sizes[fold] += cell_count
    return assignment

def as_cells_by_genes(values, n_cells, n_genes):
    values = np.asarray(values)
    if values.ndim == 3:
        singleton = [axis for axis, size in enumerate(values.shape) if size == 1]
        if len(singleton) != 1:
            raise ValueError(f"Cannot interpret a parameter array of shape {values.shape}.")
        values = values.squeeze(axis=singleton[0])
    if values.ndim == 1:
        values = values[None, :]
    if values.shape not in ((n_cells, n_genes), (1, n_genes)):
        raise ValueError(f"Unexpected parameter shape {values.shape} for {n_cells} cells and {n_genes} genes.")
    return values


def as_probabilities(values):
    values = np.asarray(values, dtype=np.float64)
    if values.min() < 0 or values.max() > 1:
        print("The dropout parameter is outside [0, 1], so we treat it as logits.")
        values = 1.0 / (1.0 + np.exp(-values))
    return values


def draw_counts(mu, theta, dropout, rng):
    rate = rng.gamma(shape=theta, scale=mu / theta)
    counts = rng.poisson(rate)
    if dropout is not None:
        counts = np.where(rng.random(counts.shape) < dropout, 0, counts)
    return counts


def build_groups(labels):
    labels = np.asarray(labels).astype(str)
    names, rows = ["All cells"], [np.ones(len(labels), dtype=np.float32)]
    for name in sorted(set(labels)):
        in_group = labels == name
        if int(in_group.sum()) >= CONFIG["ppc_min_cells_type"]:
            names.append(str(name))
            rows.append(in_group.astype(np.float32))
    return names, np.vstack(rows)


def observed_sums(counts, indicator):
    group = sparse.csr_matrix(indicator.astype(np.float64))
    sizes = indicator.sum(axis=1).astype(np.float64)
    total = (group @ counts).toarray()
    squares = (group @ counts.multiply(counts).tocsr()).toarray()
    nonzero = (group @ (counts > 0).astype(np.float64)).toarray()
    return total, squares, sizes[:, None] - nonzero


def moments(total, squares, zeros, sizes):
    n = sizes[:, None]
    mean = total / n
    return mean, squares / n - mean ** 2, zeros / n


def gene_frame(group, observed, replicated, gene_names):
    obs_mean, obs_var, obs_zero = (values[group] for values in observed)
    rep_mean, rep_var, rep_zero = (values[:, group, :] for values in replicated)
    frame = pd.DataFrame({
        "gene": gene_names, "obs_mean": obs_mean, "obs_var": obs_var, "obs_zero": obs_zero,
        "pred_mean": rep_mean.mean(axis=0), "pred_var": rep_var.mean(axis=0), "pred_zero": rep_zero.mean(axis=0),
    })
    for name, obs_values, rep_values in (("mean", obs_mean, rep_mean), ("var", obs_var, rep_var),
                                         ("zero", obs_zero, rep_zero)):
        low, high = np.percentile(rep_values, [2.5, 97.5], axis=0)
        frame[f"cover_{name}"] = (obs_values >= low) & (obs_values <= high)
    return frame[frame["obs_mean"] >= CONFIG["ppc_min_gene_mean"]].reset_index(drop=True)


def error_metrics(frame, eps=1e-3):
    log_mean = np.log2((frame["pred_mean"] + eps) / (frame["obs_mean"] + eps))
    log_var = np.log2((frame["pred_var"] + eps) / (frame["obs_var"] + eps))
    zero_error = frame["pred_zero"] - frame["obs_zero"]
    return {
        "genes": len(frame),
        "median_abs_log2_mean": float(np.median(np.abs(log_mean))),
        "median_abs_log2_var": float(np.median(np.abs(log_var))),
        "median_log2_var_bias": float(np.median(log_var)),
        "mae_zero": float(np.abs(zero_error).mean()),
        "bias_zero": float(zero_error.mean()),
        "coverage_mean": float(frame["cover_mean"].mean()),
        "coverage_var": float(frame["cover_var"].mean()),
        "coverage_zero": float(frame["cover_zero"].mean()),
    }
def posterior_predictive_sums(fitted, held, indicator, likelihood, replicates, seed):
    n_cells, n_genes = held.shape
    n_groups = indicator.shape[0]
    shape = (replicates, n_groups, n_genes)
    total, squares, zeros = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    expected_mean, expected_zero = np.zeros(shape), np.zeros(shape)
    for replicate in range(replicates):
        torch.manual_seed(seed + replicate)
        rng = np.random.default_rng(seed + replicate)
        for start in range(0, n_cells, CONFIG["ppc_chunk"]):
            stop = min(start + CONFIG["ppc_chunk"], n_cells)
            # Decoder parameters for one block of cells at a time, so memory stays flat.
            parameters = fitted.get_likelihood_parameters(
                adata=held, indices=np.arange(start, stop), n_samples=1, give_mean=False,
                batch_size=CONFIG["ppc_batch_size"])
            size = stop - start
            mu_chunk = as_cells_by_genes(parameters["mean"], size, n_genes).astype(np.float64)
            theta_chunk = as_cells_by_genes(parameters["dispersions"], size, n_genes).astype(np.float64)
            dropout_chunk = None
            if likelihood == "zinb":
                dropout_chunk = as_cells_by_genes(
                    as_probabilities(parameters["dropout"]), size, n_genes).astype(np.float64)
            if not (np.isfinite(mu_chunk).all() and (theta_chunk > 0).all()):
                raise RuntimeError("The decoder returned invalid likelihood parameters.")
            counts = draw_counts(mu_chunk, theta_chunk, dropout_chunk, rng)
            block = indicator[:, start:stop]
            total[replicate] += block @ counts
            squares[replicate] += block @ (counts.astype(np.float64) ** 2)
            zeros[replicate] += block @ (counts == 0)
            zero_nb = (theta_chunk / (theta_chunk + mu_chunk)) ** theta_chunk
            if dropout_chunk is None:
                expected_mean[replicate] += block @ mu_chunk
                expected_zero[replicate] += block @ zero_nb
            else:
                expected_mean[replicate] += block @ ((1 - dropout_chunk) * mu_chunk)
                expected_zero[replicate] += block @ (dropout_chunk + (1 - dropout_chunk) * zero_nb)
    return total, squares, zeros, expected_mean, expected_zero



# ---------------------------------------------------------------- model libraries, loaded per job
def import_models():
    global sc, scvi, torch, accelerator, device_name, adjusted_rand_score, normalized_mutual_info_score
    import scanpy as sc
    import scvi
    import torch
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if accelerator == "gpu" else "CPU"
    scvi.settings.seed = SEED
    threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    torch.set_num_threads(threads)
    from .neighbors import ensure_contiguous_umap_neighbors

    ensure_contiguous_umap_neighbors()

    # Older scanpy calls d.getnnz(), which the csr_array of newer scipy does not have.
    try:
        from scanpy.neighbors import _common

        original_shortcut = _common._ind_dist_shortcut

        def shortcut_on_matrix(distances, *args, **kwargs):
            return original_shortcut(sparse.csr_matrix(distances), *args, **kwargs)

        _common._ind_dist_shortcut = shortcut_on_matrix
    except (ImportError, AttributeError):
        pass


def build_graph(latent, index):
    graph = ad.AnnData(X=np.asarray(latent, dtype=np.float32), obs=pd.DataFrame(index=index))
    sc.pp.neighbors(
        graph, use_rep="X", n_neighbors=CONFIG["n_neighbors"], metric=CONFIG["metric"],
        transformer=CONFIG["neighbor_search"], method="umap", random_state=SEED,
    )
    return graph


def leiden_labels(graph, resolution, seed):
    sc.tl.leiden(
        graph, key_added="cluster", resolution=resolution, flavor="igraph",
        n_iterations=CONFIG["leiden_iterations"], directed=False, use_weights=True, random_state=seed,
    )
    return graph.obs["cluster"].copy()


def score_clusters(clusters, obs):
    scores = {"clusters": int(clusters.nunique())}
    for column, short in LABELS.items():
        scores[f"ari_{short}"] = float(adjusted_rand_score(obs[column], clusters))
        scores[f"nmi_{short}"] = float(normalized_mutual_info_score(obs[column], clusters))
    scores["donor_nmi"] = float(normalized_mutual_info_score(obs["donor_id"], clusters))
    return scores


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fit_and_embed(data, run):
    scvi.settings.seed = run["seed"]
    scvi.model.SCVI.setup_anndata(data, layer=CONFIG["layer"], batch_key=run["batch_key"])
    fitted = scvi.model.SCVI(data, n_latent=run["n_latent"], gene_likelihood=CONFIG["gene_likelihood"])
    started = perf_counter()
    fitted.train(
        accelerator=accelerator, devices=1, enable_progress_bar=False, max_epochs=CONFIG["max_epochs"], train_size=CONFIG["train_size"],
        batch_size=CONFIG["batch_size"], early_stopping=True, early_stopping_monitor="elbo_validation",
        early_stopping_patience=CONFIG["early_stopping_patience"], check_val_every_n_epoch=1,
    )
    minutes = (perf_counter() - started) / 60
    validation = pd.to_numeric(fitted.history["elbo_validation"].iloc[:, 0])
    latent = fitted.get_latent_representation(batch_size=CONFIG["batch_size"])
    if latent.shape != (data.n_obs, run["n_latent"]) or not np.isfinite(latent).all():
        raise RuntimeError(f"Invalid latent representation for {run['run_id']}.")
    del fitted
    free_memory()
    return latent, validation, minutes


def late_gain(validation, window=10):
    values = pd.to_numeric(pd.Series(validation)).to_numpy()
    start = values[max(len(values) - 1 - window, 0)]
    return float(100 * (start - values[-1]) / abs(values[-1]))


def run_signature(run):
    settings = {key: run[key] for key in ("seed", "n_latent", "n_hvg", "batch_key")}
    settings.update({key: CONFIG[key] for key in (
        "max_epochs", "train_size", "batch_size", "early_stopping_patience", "gene_likelihood",
        "layer", "n_neighbors", "metric", "neighbor_search", "leiden_resolution",
        "leiden_iterations")})
    settings["hvg_input_sha256"] = input_sha256(HVG_PATH)
    if run["n_hvg"] != N_HVG:
        settings["counts_input_sha256"] = input_sha256(COUNTS_PATH)
        settings["selected_genes_sha256"] = input_sha256(
            METRICS / f"phase9_hvg_{run['n_hvg']}_genes.csv"
        )
    return json.dumps(settings, sort_keys=True)
def train_or_load(name, train_data, likelihood, seed):
    directory = PPC_MODELS / name
    settings = json.dumps({
        "likelihood": likelihood, "seed": seed, "cells": int(train_data.n_obs),
        "hvg_input_sha256": input_sha256(HVG_PATH),
        "train_cells_sha256": hashlib.sha256(
            "\n".join(train_data.obs_names).encode("utf-8")
        ).hexdigest(),
        **{key: CONFIG[key] for key in ("layer", "n_latent", "max_epochs", "train_size", "batch_size",
                                         "early_stopping_patience")},
    }, sort_keys=True)
    scvi.model.SCVI.setup_anndata(train_data, layer=CONFIG["layer"])
    marker = directory / "settings.json"
    if (directory / "model.pt").is_file() and marker.is_file() and marker.read_text() == settings:
        history = pd.read_csv(directory / "history.csv", index_col=0)
        return scvi.model.SCVI.load(str(directory), adata=train_data), history, np.nan
    scvi.settings.seed = seed
    fitted = scvi.model.SCVI(train_data, n_latent=CONFIG["n_latent"], gene_likelihood=likelihood)
    started = perf_counter()
    fitted.train(
        accelerator=accelerator, devices=1, enable_progress_bar=False, max_epochs=CONFIG["max_epochs"], train_size=CONFIG["train_size"],
        batch_size=CONFIG["batch_size"], early_stopping=True, early_stopping_monitor="elbo_validation",
        early_stopping_patience=CONFIG["early_stopping_patience"], check_val_every_n_epoch=1,
    )
    minutes = (perf_counter() - started) / 60
    history = pd.DataFrame({
        "elbo_train": pd.to_numeric(fitted.history["elbo_train"].iloc[:, 0]),
        "elbo_validation": pd.to_numeric(fitted.history["elbo_validation"].iloc[:, 0]),
    })
    fitted.save(str(directory), overwrite=True, save_anndata=False)
    history.to_csv(directory / "history.csv", index_label="epoch")
    marker.write_text(settings)
    return fitted, history, minutes

def hvg_job():
    adata = load_input()
    sizes, size_baseline = sorted(set(CONFIG["grid_hvg"]) | {N_HVG}), N_HVG
    full = ad.read_h5ad(COUNTS_PATH)
    if not full.obs_names.equals(adata.obs_names):
        raise ValueError("The count snapshot and the HVG input must contain the same cells in the same order.")
    gene_ids = full.var_names.astype(str)
    cached = {size: METRICS / f"phase9_hvg_{size}_genes.csv" for size in sizes}
    if not hvg_ready():
        sc.pp.normalize_total(full, target_sum=TARGET_SUM, exclude_highly_expressed=False)
        sc.pp.log1p(full)
        for size in sizes:
            sc.pp.highly_variable_genes(full, n_top_genes=size, flavor="seurat",
                                        batch_key="donor_id", subset=False)
            chosen = gene_ids[full.var["highly_variable"].to_numpy()]
            pd.DataFrame({"gene": chosen}).to_csv(cached[size], index=False)
        HVG_SIGNATURE_PATH.write_text(hvg_signature(), encoding="utf-8")
    saved = set(adata.var_names.astype(str))
    rebuilt = set(pd.read_csv(cached[size_baseline])["gene"].astype(str))
    print(f"Reselected {size_baseline} HVGs overlap the saved Phase 2 list by "
          f"{len(saved & rebuilt) / len(saved | rebuilt):.1%} (Jaccard index).")


def load_variant(adata, size):
    full = ad.read_h5ad(COUNTS_PATH)
    genes = pd.read_csv(METRICS / f"phase9_hvg_{size}_genes.csv")["gene"].astype(str)
    positions = full.var_names.astype(str).get_indexer(genes)
    if (positions < 0).any():
        raise ValueError(f"Some genes of the {size}-gene list are missing from the count snapshot.")
    counts = sparse.csr_matrix(full.X)[:, positions].astype(np.float32)
    data = ad.AnnData(X=counts, obs=adata.obs[["donor_id", *LABELS]].copy(),
                      var=pd.DataFrame(index=genes.to_numpy()))
    data.layers["counts"] = data.X.copy()
    return data

def grid_job(run_id):
    run = {r["run_id"]: r for r in RUNS}[run_id]
    adata = load_input()
    signature = run_signature(run)
    latent_path = LATENT_DIR / f"{run_id}_latent.npy"
    finished = pd.read_csv(RUNS_CSV) if RUNS_CSV.is_file() else pd.DataFrame(columns=["run_id", "signature"])
    variants = {} if run["n_hvg"] == N_HVG else {run["n_hvg"]: load_variant(adata, run["n_hvg"])}
    data = adata if run["n_hvg"] == N_HVG else variants[run["n_hvg"]]
    fit_path = LATENT_DIR / f"{run_id}_fit.json"
    saved = json.loads(fit_path.read_text(encoding="utf-8")) if fit_path.is_file() else {}
    if saved.get("signature") == signature and latent_path.is_file():
        print(f"Reusing the trained latent space of {run_id}.", flush=True)
        latent, validation, minutes = np.load(latent_path), pd.Series(saved["validation"]), saved["minutes"]
    else:
        print(f"Training {run['run_id']} ({run['factor']}: {run['level']}) on {device_name}.", flush=True)
        latent, validation, minutes = fit_and_embed(data, run)
        np.save(latent_path, latent)
        fit_path.write_text(json.dumps({"signature": signature, "minutes": minutes,
                                        "validation": [float(v) for v in validation]}), encoding="utf-8")
    clusters = leiden_labels(build_graph(latent, adata.obs_names), CONFIG["leiden_resolution"], SEED)
    row = {
        "run_id": run["run_id"], "factor": run["factor"], "level": run["level"], "seed": run["seed"],
        "n_latent": run["n_latent"], "n_hvg": run["n_hvg"], "batch_key": run["batch_key"] or "none",
        "epochs_executed": len(validation), "minutes": round(minutes, 1),
        "val_loss_gain_last10_pct": round(late_gain(validation), 3),
        "final_elbo_validation": float(validation.iloc[-1]),
        **score_clusters(clusters, adata.obs), "signature": signature,
    }
    finished = pd.concat([finished[finished["run_id"] != run["run_id"]], pd.DataFrame([row])], ignore_index=True)
    finished.to_csv(RUNS_CSV, index=False)
    print(f"  {row['clusters']} clusters, ARI {row['ari_major']:.4f}, NMI {row['nmi_major']:.4f}, "
          f"{row['epochs_executed']} epochs in {minutes:.1f} minutes.", flush=True)


def leiden_job():
    adata = load_input()
    SCVI_NAME = f"scVI ({CONFIG['max_epochs']} epochs)"
    representations = {SCVI_NAME: np.load(LATENT_DIR / f"{BASELINE_ID}_latent.npy")}
    if PCA_PATH.is_file():
        saved_pca = ad.read_h5ad(PCA_PATH, backed="r")
        try:
            if saved_pca.obs_names.equals(adata.obs_names):
                representations["PCA (10 PCs)"] = np.asarray(saved_pca.obsm["X_pca_baseline"]).copy()
            else:
                print("The PCA file has different cells, so PCA is left out of the resolution comparison.")
        finally:
            saved_pca.file.close()
    else:
        print("The Phase 3 PCA file is missing, so only scVI is compared across resolutions.")

    leiden_rows = []
    for name, coordinates in representations.items():
        graph = build_graph(coordinates, adata.obs_names)
        for resolution in CONFIG["grid_resolutions"]:
            for leiden_seed in CONFIG["leiden_seeds"]:
                clusters = leiden_labels(graph, resolution, leiden_seed)
                leiden_rows.append({"representation": name, "resolution": resolution, "leiden_seed": leiden_seed,
                                    **score_clusters(clusters, adata.obs)})
    leiden_table = pd.DataFrame(leiden_rows)
    leiden_table.to_csv(METRICS / "phase9_leiden_sensitivity.csv", index=False)

def smoke_job():
    adata = load_input()
    chosen = np.sort(np.random.default_rng(SEED).choice(adata.n_obs, 6000, replace=False))
    small = adata[chosen].copy()
    small_train, small_held = small[:5000].copy(), small[5000:].copy()
    small_names, small_indicator = build_groups(small_held.obs["celltype_major"])
    for likelihood in ("nb", "zinb"):
        scvi.model.SCVI.setup_anndata(small_train, layer=CONFIG["layer"])
        tiny = scvi.model.SCVI(small_train, n_latent=CONFIG["n_latent"], gene_likelihood=likelihood)
        tiny.train(accelerator=accelerator, devices=1, max_epochs=2, enable_progress_bar=False, train_size=CONFIG["train_size"],
                   batch_size=CONFIG["batch_size"], early_stopping=False)
        sums = posterior_predictive_sums(tiny, small_held, small_indicator, likelihood, 2, SEED)
        if not all(np.isfinite(array).all() for array in sums):
            raise RuntimeError(f"The {likelihood} smoke test produced non-finite statistics.")
        float(tiny.get_elbo(adata=small_held, batch_size=CONFIG["batch_size"]))
        latent = tiny.get_latent_representation(batch_size=CONFIG["batch_size"])
        graph = build_graph(latent, small_train.obs_names)
        score_clusters(leiden_labels(graph, CONFIG["leiden_resolution"], SEED), small_train.obs)
        print(f"Clustering step passed for {likelihood.upper()}.")
        print(f"Smoke test passed for {likelihood.upper()} ({len(small_names)} groups, shapes {sums[0].shape}).")
        del tiny
        free_memory()
    del small, small_train, small_held
    free_memory()

def ppc_job(fold, likelihood):
    fold = int(fold)
    adata = load_input()
    donor_sizes = adata.obs["donor_id"].value_counts()
    donor_fold = adata.obs["donor_id"].map(assign_donor_folds(donor_sizes, CONFIG["ppc_folds"], SEED)).to_numpy()
    summary_rows, gene_rows, expression_rows = [], [], []
    held_mask = donor_fold == fold
    train_data = adata[~held_mask].copy()
    held = adata[held_mask].copy()
    group_names, indicator = build_groups(held.obs["celltype_major"])
    held_counts = sparse.csr_matrix(held.layers["counts"]).astype(np.float64)
    sizes = indicator.sum(axis=1).astype(np.float64)
    observed = moments(*observed_sums(held_counts, indicator), sizes)
    print(f"Fold {fold}: {train_data.n_obs:,} training cells, {held.n_obs:,} held-out cells from "
          f"{held.obs['donor_id'].nunique()} donors.", flush=True)
    fitted, history, minutes = train_or_load(f"fold{fold}_{likelihood}", train_data, likelihood, SEED + fold)
    try:
        held_elbo = float(fitted.get_elbo(adata=held, batch_size=CONFIG["batch_size"]))
    except Exception:
        held_elbo = np.nan
    total, squares, zeros, expected_mean, expected_zero = posterior_predictive_sums(
        fitted, held, indicator, likelihood, CONFIG["ppc_replicates"], SEED + 1000 * fold)
    replicated = moments(total, squares, zeros, sizes)
    check_zero = np.median(np.abs(zeros.mean(axis=0)[0] - expected_zero.mean(axis=0)[0]) / sizes[0])
    check_mean = np.median(np.abs(total.mean(axis=0)[0] - expected_mean.mean(axis=0)[0]) / sizes[0])
    if check_zero > 0.01:
        print(f"  Warning: sampled and analytic zero fractions differ by {check_zero:.4f} (median).")
    for index, group in enumerate(group_names):
        frame = gene_frame(index, observed, replicated, held.var_names)
        summary_rows.append({
            "fold": fold, "likelihood": likelihood, "group": group, "cells": int(sizes[index]),
            **error_metrics(frame),
            "held_out_elbo": held_elbo if index == 0 else np.nan,
            "epochs_executed": len(history), "train_minutes": minutes,
            "val_loss_gain_last10_pct": late_gain(history["elbo_validation"]) if index == 0 else np.nan,
            "sampler_check_zero": float(check_zero) if index == 0 else np.nan,
            "sampler_check_mean": float(check_mean) if index == 0 else np.nan,
        })
        if index == 0:
            gene_rows.append(frame.assign(fold=fold, likelihood=likelihood))
            bins = pd.qcut(frame["obs_mean"], 3, labels=["low", "medium", "high"])
            for level, part in frame.groupby(bins, observed=True):
                expression_rows.append({"fold": fold, "likelihood": likelihood,
                                        "expression": level, **error_metrics(part)})
    print(f"  {likelihood.upper()}: held-out ELBO {held_elbo:.2f}, "
          f"{len(history)} epochs, sampler check {check_zero:.4f}.", flush=True)
    del fitted
    free_memory()
    PARTS.mkdir(parents=True, exist_ok=True)
    stem = f"fold{fold}_{likelihood}"
    pd.concat(gene_rows).to_csv(PARTS / f"{stem}_genes.csv", index=False)
    pd.DataFrame(expression_rows).to_csv(PARTS / f"{stem}_expression.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(PARTS / f"{stem}_summary.csv", index=False)   # written last
    (PARTS / f"{stem}.json").write_text(part_signature(), encoding="utf-8")


JOBS = {"hvg": hvg_job, "grid": grid_job, "leiden": leiden_job, "smoke": smoke_job, "ppc": ppc_job}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in JOBS:
        raise SystemExit(f"Usage: python -m src.phase9_worker {{{'|'.join(JOBS)}}} "
                         "[arguments]. Normally the notebook runs this module.")
    for directory in (METRICS, FIGURES, LATENT_DIR, PPC_MODELS):
        directory.mkdir(parents=True, exist_ok=True)
    import_models()
    print(f"Job {sys.argv[1:]} on {device_name} with {thread_count} CPU thread(s)", flush=True)
    JOBS[sys.argv[1]](*sys.argv[2:])
