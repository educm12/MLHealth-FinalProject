# Deep generative models for single-cell breast cancer analysis

When does accounting for patient differences help us compare breast cancer cells? We use the [Wu et al. breast cancer atlas](https://www.nature.com/articles/s41588-021-00911-1) to explore that question for [Project 2](mlhc_projects.pdf#page=6). We compare PCA, scVI with and without donor conditioning, and the linearly decoded VAE (LDVAE). Our conclusions describe this atlas and its annotations.

[Final comparison notebook](notebooks/10_final_comparison.ipynb) · [Final figure](reports/phase10/figures/final_comparison.png)

## Answers to our research questions

### (a) Should we treat patient as a batch?

For broad immune comparisons, we use scVI with `donor_id` as a batch covariate. The donor-mixing ratio rose from 0.519 to 0.801 for T cells and from 0.529 to 0.760 for B cells. A ratio of 1 gives the mixing we would expect by chance within that compartment. Major immune-type enrichment stayed near 0.98. Fine B-cell enrichment dropped from 0.479 to 0.377, so we check fine states separately.

For **patient-associated tumour heterogeneity**, we keep uncorrected scVI as our reference and use donor conditioning as a sensitivity check. Conditioning increased malignant-cell mixing from 0.030 to 0.319 and reduced pooled intrinsic-subtype enrichment from 0.751 to 0.648. Within a donor, subtype and gene-module enrichment increased slightly. All 26 donors appeared in one technical batch apiece (donor–batch NMI 0.905), which limits our ability to separate biological and technical effects. [Mixing](reports/phase5/snapshots/donor_mixing.csv) · [Annotation preservation](reports/phase5/snapshots/label_preservation.csv)

### (b) Do latent clusters recover cell types and tumour states?

We recover the major and fine cell annotations to different degrees. In the common four-model comparison, donor-conditioned scVI gave the highest ARI for both major cell types (**0.3083**) and fine states (**0.4584**). Among 24,474 malignant epithelial cells, we rebuilt the graphs without intrinsic subtype labels. All cells had one of four usable intrinsic calls. Uncorrected scVI reached **ARI 0.2401 for intrinsic subtypes** and **0.8188 for donor identity**. Donor correction reduced the fraction of cells in donor-dominated clusters from 95.4% to 44.0% under our heuristic, while pooled subtype agreement fell. In a separate rerun, median within-donor ARI was below 0.02 for all three representations across the 19 eligible donors. These clusters capture some subtype structure, and much of the separation still tracks patients. [Model comparison](reports/phase10/metrics/model_comparison.csv) · [Tumour clustering](reports/phase6/snapshots/tumour_annotation_metrics.csv) · [Within-donor scores](reports/phase6/snapshots/intrinsic_subtype_within_donor_summary.csv)

### (e) What changes when we add zero inflation?

We trained NB and ZINB on the same training donors for each of three folds and drew 20 posterior predictive replicates for the held-out cells. ZINB reduced the gene mean error by **0.026 log2 units**, variance error by **0.050 log2 units** and zero-fraction error by **0.0045** on average. All three errors improved in each fold. Absolute predictive coverage remained low. For example, the 95% replicate intervals covered the observed zero fraction for about 8% of genes with NB and 12% with ZINB. These are conditional checks using the held-out cells' expression to infer their latents. The shared HVG panel was selected on the full atlas, so the results tell us about the relative fit of these likelihoods on this panel. [Fold-level checks](reports/phase9/snapshots/predictive_checks_by_fold.csv) · [Predictive figure](reports/phase9/snapshots/predictive_checks.png)

Questions (c) and (d), patient-level prediction and semi-supervised annotation, were outside our selected scope.

## Reproduce our work

Create a Python 3.12 environment from the project root and use its kernel in Jupyter. The requirements support CPU execution. For an NVIDIA run, install the matching [PyTorch build](https://docs.pytorch.org/get-started/locally/) in that environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.venv\Scripts\Activate.ps1`. Run each phase from the repository root or the `notebooks/` folder.

For Phases 1–9, download the [reference atlas from CELLxGENE](https://datasets.cellxgene.cziscience.com/a9e2497a-0600-4bbd-8095-0e1271b10b1d.h5ad) and place it at `data/breast_cancer.h5ad`. The download is public and the file is 847,792,908 bytes. From the repository root, you can run the following command (`curl.exe` in PowerShell).

```bash
curl --fail --location --output data/breast_cancer.h5ad https://datasets.cellxgene.cziscience.com/a9e2497a-0600-4bbd-8095-0e1271b10b1d.h5ad
```

Check the SHA-256 with `shasum -a 256 data/breast_cancer.h5ad` on macOS, `sha256sum data/breast_cancer.h5ad` on Linux or `Get-FileHash data/breast_cancer.h5ad` in PowerShell. It should match `5a91ae49f317b3d693efb7837335338fed76a81684c890506f879735597dc9c2`. Other atlas releases can differ in genes, annotations or layout.

- `data/processed/` stores the filtered counts, shared HVG input and individual representations.
- `results/models/` stores checkpoints and PCA parameters. Existing model paths remain valid, and Phases 5 and 7 check the saved training configurations before reuse.
- `reports/phaseN/metrics/` stores generated CSV tables and JSON summaries. `reports/phaseN/figures/` stores generated plots. The notebooks use [the same Matplotlib style](src/project.mplstyle).
- `reports/phaseN/snapshots/` holds selected reference outputs. Fresh runs write to `metrics/` and `figures/`. Changing versions or devices can change Leiden partitions. Phase 10 reads the published snapshots and works without the atlas or models.

### Notebook order and inputs

| Phase | Inputs from earlier phases | Files used downstream |
| --- | --- | --- |
| 1 · Explore | Reference atlas | QC and atlas composition reports. |
| 2 · Preprocess | Reference atlas | `data/processed/breast_cancer_filtered_counts.h5ad`, `data/processed/breast_cancer_hvg.h5ad` and `reports/phase2/metrics/preprocessing_summary.json`. |
| 3 · PCA | Phase 2 HVG input and preprocessing summary | `data/processed/breast_cancer_pca.h5ad` and `results/models/pca_parameters.npz`. |
| 4 · scVI | Phase 2 HVG input or the reference atlas. Phase 3 PCA is optional for the tumour comparison. | `data/processed/breast_cancer_scvi_no_batch.h5ad` and `results/models/scvi_no_batch/`. |
| 5 · Integration | Phase 2 HVG input and Phase 3–4 representations | `data/processed/breast_cancer_scvi_patient_batch.h5ad` and `results/models/scvi_patient_batch/`. |
| 6 · Clustering | Phase 2 HVG input and Phase 3–5 representations | Tumour clustering and within-donor summaries. |
| 7 · LDVAE | Phase 2 HVG input, Phase 3–5 representations and Phase 3 PCA parameters for loading comparisons | `data/processed/breast_cancer_ldvae.h5ad`, the LDVAE model, decoder loadings and the four-model comparison. |
| 8 · Biological analysis | Phase 2 HVG and full-count files, a matching Phase 4 model if available and Phase 7 loadings for the optional cross-check | Differential expression, marker recovery and donor-label permutations. |
| 9 · Robustness and generative checks | Phase 2 HVG input. The robustness grid also uses the full-count and PCA files. | Robustness and predictive-check tables and figures. |
| 10 · Final comparison | The committed snapshots listed in the [Phase 10 manifest](reports/phase10/metrics/summary.json) | Final comparison tables and figure. |

## Phases

### Phase 1 - Setup and data exploration

We inspected the count layers, expression matrices and annotations, and plotted the composition and quality distributions. The atlas has **100,064 cells, 28,523 genes and 26 donors**. `raw.X` was compatible with counts, and we recalculated QC from it. [Notebook](notebooks/01_data_exploration.ipynb) · [Snapshots](reports/phase1/snapshots/)

### Phase 2 - Preprocessing

We kept cells with at least 200 detected genes, at least 500 counts and at most 20% mitochondrial counts. We kept genes detected in at least three cells, which left **98,382 cells and 26,669 genes**. We normalized to 10,000 counts per cell, applied `log1p` and selected **2,000 HVGs** with donor-aware Seurat rankings. The HVG file holds normalized expression in `X` and matched raw counts in `layers["counts"]`. We also saved counts for all filtered genes for Phase 8. [Notebook](notebooks/02_preprocessing.ipynb) · [Snapshots](reports/phase2/snapshots/)

### Phase 3 - PCA baseline

We used centred PCA on log-normalized expression. Ten PCs explained **37.79%** of variance and gave 31 Leiden clusters with ARI 0.2746 and NMI 0.6709 against the nine major cell types. We saved 50 PCs for diagnostics and the first ten for comparisons. [Notebook](notebooks/03_pca_baseline.ipynb) · [Snapshots](reports/phase3/snapshots/)

In a clean macOS CPU rerun, preprocessing retained the same 98,382 cells and 2,000 HVGs and PCA reproduced the explained variance to two decimal places. With Scanpy 1.12.6, PyNNDescent 0.8.0 and igraph 1.0.0, Leiden found 33 clusters, with ARI 0.2612 and NMI 0.6656. New runs record the platform and package versions in `reports/phase3/metrics/pca_summary.json`. The Phase 10 comparison uses its own saved common-graph results.

### Phase 4 - scVI without donor correction

We fitted a negative binomial model with ten latent dimensions, seed 42, batches of 256 and a 90% cell-level training split. The Colab CPU reference ran for 100 epochs and yielded 51 clusters, ARI 0.2146 and NMI 0.6500. Later comparisons use the locally saved GPU fit. In Colab, place the Phase 2 HVG input at `/content/mlhealth_phase4/data/processed/breast_cancer_hvg.h5ad` to reuse it. Otherwise, the notebook rebuilds the input from `/content/data/breast_cancer.h5ad` and downloads the public reference file if it is missing. The output follows the shared layout under `/content/mlhealth_phase4/reports/phase4/`. [Notebook](notebooks/04_scvi_no_batch.ipynb) · [CPU reference results](reports/phase4/snapshots/)

To continue locally from Colab, set `EXPORT_RESULTS = True`, download `mlhealth_phase4_results.zip` and extract it from the local repository root. Keep the `data/processed/`, `results/models/` and `reports/phase4/` paths in the archive. For a GPU comparison like Phase 5, run Phase 4 on CUDA or use the corresponding saved GPU embedding. The Phase 4 CPU artifact gives a separate comparison.

### Phase 5 - Patient integration

We fitted scVI with `donor_id` and compared it with PCA and uncorrected scVI using the same cells and genes. We measured donor mixing within immune and malignant compartments and checked whether same-label neighbours were preserved. Run after Phases 2–4. [Notebook](notebooks/05_patient_integration.ipynb) · [Mixing figure](reports/phase5/snapshots/integration_comparison.png) · [Corrected UMAP](reports/phase5/snapshots/umap_patient_batch.png)

### Phase 6 - Clustering and tumour heterogeneity

We rebuilt the graphs for the three saved representations, compared clusters with major and fine annotations, and repeated the evaluation inside the malignant compartment. We used intrinsic subtype calls as a cell-level reference and clinical subtype as a patient-level descriptor. Donor composition, within-donor scores and exploratory marker lists help us distinguish subtype agreement from patient association. Run after Phases 2–5. [Notebook](notebooks/06_clustering_evaluation.ipynb) · [Snapshots](reports/phase6/snapshots/)

### Phase 7 - LDVAE interpretability

We fitted LDVAE on the shared counts and compared the latent representation with PCA and both scVI models on the same graph settings. In the common comparison, LDVAE had **ARI 0.2546** for major cell types, between uncorrected and donor-conditioned scVI. Reading the signed weights alongside factor scores gave us leads, such as a factor with high LYVE1 and F13A1 weights and higher scores in annotated myeloid cells. We compare the loadings with the ten PCA components saved by Phase 3. Standard scVI has a nonlinear decoder, so we compare its latent-space metrics. [Notebook](notebooks/07_ldvae_interpretability.ipynb) · [Loading figure](reports/phase7/snapshots/ldvae_factor_loadings.png) · [Four-model comparison](reports/phase7/snapshots/representation_quality_comparison.csv)

### Phase 8 - Biological analysis

We compared cell-level Wilcoxon rank-sum, scVI differential expression and paired donor-level pseudobulk for intrinsic tumour subtypes. For LumB, the three methods found **890, 0 and 287** significant genes, respectively, using FDR 0.05 and an absolute log2 fold-change threshold of 0.5. The cell-level and scVI tests used the 2,000 HVGs, while pseudobulk used the broader counts. Random donor groups produced about 814 calls on average in the cell-level test and 0.1 in pseudobulk. We treat the gene lists as leads and use marker panels and leave-one-donor-out checks to assess them. The notebook reads the saved scVI model and Phase 2 counts, with an optional Hallmark enrichment step that requires access to the gene-set library. [Notebook](notebooks/08_biological_analysis.ipynb) · [DE counts](reports/phase8/snapshots/differential_expression_counts.csv) · [Biology figure](reports/phase8/snapshots/biology_overview.png)

### Phase 9 - Robustness and generative checks

We changed latent dimension, HVG count, training seed, donor conditioning and Leiden resolution. The baseline ARI ranged from **0.2050 to 0.2327** over five seeds, and the donor-conditioned fit reached **0.3143** with the same 50-epoch budget. The notebook also fits the two likelihoods in three donor-held-out folds. Both parts take a few hours on a laptop CPU. Use `RUN_GRID` and `RUN_PPC` to select the parts, and `THREADS` to set worker threads. The subprocess worker runs from the project root and logs failures in `reports/phase9/phase9_jobs.log`. [Notebook](notebooks/09_robustness_generative_checks_isolated.ipynb) · [Worker](src/phase9_worker.py) · [Robustness runs](reports/phase9/snapshots/robustness_runs.csv)

### Phase 10 - Final comparison

The final notebook pulls the evidence for each question into one place. The model comparison uses the same graph settings for all four saved representations. Its scores can differ from those of the original Phase 3–5 partitions. Run all cells to rebuild the tables and the comparison figure from the reference CSVs. The manifest lists the files and checksums from that run. [Notebook](notebooks/10_final_comparison.ipynb) · [Metrics](reports/phase10/metrics/) · [Manifest](reports/phase10/metrics/summary.json)

### Sources for the final comparison

Use the [Phase 10 notebook](notebooks/10_final_comparison.ipynb) to regenerate the comparison tables and figure from the recorded snapshots. The [A0 poster PDF](reports/phase10/figures/project2_poster_A0.pdf) is included in the repository.

| Result | Saved source and how to regenerate it |
| --- | --- |
| Donor mixing and subtype preservation | [Mixing](reports/phase5/snapshots/donor_mixing.csv) and [preservation](reports/phase5/snapshots/label_preservation.csv). Phase 5 sections 5–6 compute and save `mixing_ratio` by compartment and `same_label_enrichment` by annotation. Use `T-cells` for the T-cell ratio and `Cancer Epithelial` with `calls` for pooled tumour subtype enrichment. |
| Atlas and methods | [Phase 2 run summary](reports/phase2/snapshots/preprocessing_summary.json) records the retained cells, genes and QC settings. The [Phase 5 run summary](reports/phase5/snapshots/summary.json) records the model settings and donor–batch overlap. |
| Model and tumour clustering | The [four-model comparison](reports/phase10/metrics/model_comparison.csv) uses the common-graph results from Phase 7. The [tumour metrics](reports/phase6/snapshots/tumour_annotation_metrics.csv) and [within-donor metrics](reports/phase6/snapshots/intrinsic_subtype_within_donor_summary.csv) come from Phase 6. Select `calls` for the pooled intrinsic-subtype ARI and NMI. |
| LDVAE loadings | [Factor weights](reports/phase7/snapshots/factor_top_genes.csv) and [cell-type associations](reports/phase7/snapshots/factor_celltype_associations.csv) come from Phase 7 sections 4–5. The final notebook joins the tables by factor. |
| Donor-aware expression | [Phase 8](notebooks/08_biological_analysis.ipynb) regenerates `phase8_null_experiment.csv` (section 8) and `phase8_control_recovery.csv` (section 4) in `reports/phase8/metrics/`. The saved notebook outputs show the mean discoveries across ten random donor splits and the T-cell marker recovery. |
| Generative checks | [Fold-level differences](reports/phase9/snapshots/predictive_checks_by_fold.csv) and the all-cells output in [Phase 9, section 4.3](notebooks/09_robustness_generative_checks_isolated.ipynb). Run with `RUN_GRID = False` and `RUN_PPC = True` to regenerate the per-fold errors and predictive-interval coverage. |

## What we would test next

Patient and processing batch overlap, several QC thresholds affect donors unevenly, and the robustness runs cover one atlas. We would want independent tumours before using these representations to make patient-level claims. A prediction study would also need a patient-level split and feature selection inside each training fold.

