# Deep Generative Models for Personalised Oncology

We study the Wu et al. (2021) breast cancer atlas to compare PCA, scVI and LDVAE in terms of cell types, patient effects and interpretability. Our project uses Python and Jupyter notebooks, following Project 2 in `mlhc_projects.pdf`.

**Phases 1-5, 8 and 9 are completed.** We update this README after each phase.

## Research questions

We address three questions from [Project 2](mlhc_projects.pdf#page=6).

- **(a) Biology versus patient effects.** Phase 5 tests when treating patient as a batch helps compare shared immune states and when it risks removing malignant-cell differences.
- **(b) Clustering in the latent space.** Phases 3 and 4 measure agreement with major cell types. Phase 6 tests whether unsupervised clustering also recovers finer cell states and tumour heterogeneity.
- **(e) Generative checks.** Phase 9 compares how well negative binomial and zero-inflated negative binomial scVI reproduce gene-level count statistics.

## Files and outputs

### Data

- `data/breast_cancer.h5ad`: original atlas, kept unchanged.
- `data/processed/breast_cancer_filtered_counts.h5ad`: counts after cell and gene filtering, including non-HVG genes.
- `data/processed/breast_cancer_hvg.h5ad`: common model input; log-normalized expression in `X` and counts in `layers["counts"]`.
- `data/processed/breast_cancer_pca.h5ad`: PCA scores, neighbour graph, UMAP and clusters.
- `data/processed/breast_cancer_scvi_no_batch.h5ad`: scVI embeddings, graph, UMAP and clusters without patient correction.
- `data/processed/breast_cancer_scvi_patient_batch.h5ad`: scVI embeddings, graph, UMAP and clusters with `donor_id` as a batch covariate.

### Notebooks and reusable code

- [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb): dataset structure, composition and quality control (QC).
- [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb): filtering, normalization and highly variable gene (HVG) selection.
- [03_pca_baseline.ipynb](notebooks/03_pca_baseline.ipynb): PCA, clustering and annotation agreement.
- [04_scvi_no_batch.ipynb](notebooks/04_scvi_no_batch.ipynb): reference scVI model without patient-batch correction, training diagnostics and clustering evaluation.
- [05_patient_integration.ipynb](notebooks/05_patient_integration.ipynb): donor-conditioned scVI and comparison of donor mixing and annotation preservation.
- [08_biological_analysis.ipynb](notebooks/08_biological_analysis.ipynb): differential expression with donors as replicates, comparison of three methods, marker panels, gene-set enrichment and a random donor-label diagnostic.
- [09_robustness_generative_checks_isolated.ipynb](notebooks/09_robustness_generative_checks_isolated.ipynb): robustness grid and negative binomial versus zero-inflated negative binomial predictive checks. Its heavy steps run in `notebooks/phase9_worker.py` (see Phase 9).
- `notebooks/phase9_worker.py`: training, clustering, HVG reselection and predictive-check code that the Phase 9 notebook runs in separate Python processes.
- `src/data_exploration.py`: expression-matrix inspection and cell QC.
- `src/preprocessing.py`: gene-detection counts and input-validation helpers.
- `src/evaluation.py`: ARI and NMI clustering scores.
- `src/visualization.py`: categorical embedding plots with consistent colors.

### Results and project files

- [Phase 4 report files](reports/phase4/): recorded run configuration, aggregate metrics, training history, cluster composition and figures.
- [Phase 5 report files](reports/phase5/): training history, donor mixing, annotation preservation, clustering agreement, UMAP panels and run settings.
- [Phase 8 report files](reports/phase8/): DE tables for each method, method agreement, threshold sensitivity, leave-one-donor-out stability, panel recovery, enrichment results, the random donor-label experiment, the summary figure and run settings.
- [Phase 9 report files](reports/phase9/): robustness runs, Leiden resolution tables, predictive-check tables by fold, gene, expression level and cell type, two figures, the job log and run settings.
- `results/figures/`: exploration, preprocessing, PCA and scVI figures.
- `results/metrics/`: CSV tables and JSON summaries with settings and results for each phase.
- `results/models/pca_parameters.npz`: PCA components, gene means and explained variance.
- `requirements.txt`: direct dependencies
- `mlhc_projects.pdf`: course project description.

## Phases

### Phase 1 - Setup and data exploration (completed)

Our goal was to understand the available data before choosing filters or models. We inspected `X`, `.raw`, layers, cell metadata and gene annotations, and plotted the number of cells per patient, clinical subtype and cell type. We also examined missing values, detected genes, total counts and mitochondrial percentages.

We configured the shared Python environment and Jupyter kernel. The atlas contains **100,064 cells, 28,523 genes, 26 patients and nine major cell types**. We identified `donor_id`, `celltype_major` and `subtype` as our main annotations.

`raw.X` is numerically compatible with counts, while `X` contains non-integer values. Both have **93.78% zeros**. Recalculated QC differs from the supplied columns, so we use our own QC for filtering. The full upstream processing history remains uncertain.

### Phase 2 - Preprocessing (completed)

We prepared one common set of cells and genes so that the later models can be compared fairly. We recalculated QC from the count-compatible matrix and checked retention by patient and cell type to see whether filtering affected some groups more strongly.

We kept cells with **at least 200 detected genes, 500 counts and at most 20% mitochondrial counts**, then genes detected in at least three retained cells. We retained **98,382 cells and 26,669 genes**, including all patients and major cell types.

We normalized to 10,000 counts per cell, applied `log1p` and selected **2,000 HVGs** using patient-aware Seurat dispersion rankings. We preserved matching counts for scVI. Filtering affected three patients more strongly, so threshold sensitivity remains a limitation.

The common HVG file stores normalized expression in `X` and original count values in `layers["counts"]`, with identical cell and gene order. We also saved all quality-filtered genes separately for later biological analysis. HVG selection uses the full atlas; a predictive study would need to repeat it using training patients only.

### Phase 3 - PCA baseline (completed)

We used PCA as a simple linear reference before training generative models. It summarizes the log-normalized expression matrix with a smaller number of components. We inspected explained variance to understand how much variation our chosen representation captures.

We fitted centered PCA without unit-variance scaling. The first **ten PCs explain 37.79%** of variance; 50 diagnostic PCs explain **53.41%**. We used ten PCs, 15 neighbours and Leiden resolution 1.0, with seed 42.

We obtained **31 clusters, ARI 0.2746 and NMI 0.6709** against the major cell types. We saved the baseline and used UMAP for visualization. These scores describe the full atlas rather than prediction on new patients.

Leiden clusters the neighbour graph built from the ten PCs. ARI and NMI measure agreement with the provided annotations, while UMAP helps us inspect the representation visually. Since the nine reference types are broad, several clusters can correspond to the same cell type. We kept the settings fixed rather than adjusting them to improve the scores.

### Phase 4 - scVI without patient-batch correction (completed)

We fitted scVI with a negative binomial likelihood on the preserved counts for **98,382 cells and 2,000 genes**. The model learned a 10-dimensional representation. We used seed 42, a 90% cell-level training split, batches of 256 cells and a maximum of 100 epochs. The reference run completed all 100 epochs on a Colab CPU in 40.1 minutes. The validation ELBO loss fell from 706.93 to 568.87 and levelled off near the end.

We compared Leiden clusters with the nine major cell-type annotations. Both representations used 15 neighbours and Leiden resolution 1.0.

| Representation | Clusters | ARI | NMI |
| --- | ---: | ---: | ---: |
| PCA | 31 | 0.2746 | 0.6709 |
| scVI without patient-batch correction | 51 | 0.2146 | 0.6500 |

PCA agreed more closely with the broad cell-type labels in this run. In scVI, 49 of 51 clusters contained at least 90% of a single major cell type. Tumour epithelial cells were the majority in 17 clusters and T cells in 11, showing that several clusters can represent the same broad type. These are descriptive results for this atlas and configuration. Phase 5 will quantify patient mixing alongside cell-type preservation.

This answers the major-cell-type part of question (b). Phase 6 will test whether the tumour epithelial clusters capture finer states.

#### Reproduce the Phase 4 tables and figures

1. Open [04_scvi_no_batch.ipynb](notebooks/04_scvi_no_batch.ipynb) in Google Colab. Select a CPU runtime to match the reported run. The notebook also supports CUDA.
2. Obtain the same `breast_cancer.h5ad` atlas file used in Phase 2. Upload it to `/content/data/breast_cancer.h5ad`, or use the notebook's Kaggle download if your account has access to that dataset. The notebook checks the file size and SHA-256 digest.
3. Run the setup, input preparation, full training and evaluation cells. The three-epoch CPU test is optional. Evaluation writes the CSV and JSON files to `/content/mlhealth_phase4/results/metrics/` and the PNGs to `/content/mlhealth_phase4/results/figures/`.

The reference environment and training settings are recorded in the [run summary](reports/phase4/scvi_no_batch_summary.json). The committed results include the [training history](reports/phase4/scvi_no_batch_training_history.csv), [training curve](reports/phase4/scvi_no_batch_training.png), [clustering metrics](reports/phase4/scvi_no_batch_clustering_metrics.csv), [cluster composition](reports/phase4/scvi_no_batch_cluster_celltype_counts.csv) and [UMAP panels](reports/phase4/scvi_no_batch_umap.png). The notebook's optional export cell packages the processed data, model and results for local use.

## Phase 5 - Patient integration (completed)

To answer question (a), we compared PCA, scVI without correction and scVI with `donor_id` as a batch covariate on the same 98,382 cells and 2,000 genes. The donor-conditioned fit completed 100 epochs on a local GPU in 9.6 minutes. This comparison uses the local GPU fit of uncorrected scVI, which yielded 52 clusters, ARI 0.2251 and NMI 0.6526. The Phase 4 reference above uses the Colab CPU fit. Corrected scVI yielded 33 clusters, ARI 0.3083 and NMI 0.6942 against the nine major cell types. [Clustering metrics](reports/phase5/clustering_agreement.csv)

**Immune cells.** Relative to uncorrected scVI, donor correction increased cross-donor mixing in all four immune compartments. The mixing ratio rose from 0.519 to 0.801 for T cells and from 0.529 to 0.760 for B cells, where 1 is the random reference within each compartment. Major immune-type neighbourhood enrichment stayed near 0.98. Fine B-cell annotation enrichment fell from 0.479 to 0.377. These results favour correction for comparing major immune types across patients, with a separate check when the analysis depends on fine B-cell states. [Donor mixing](reports/phase5/donor_mixing.csv) · [Annotation preservation](reports/phase5/label_preservation.csv)

**Malignant cells.** The mixing ratio rose from 0.030 to 0.319. Across the malignant compartment, intrinsic-subtype enrichment fell from 0.751 to 0.648 and gene-module enrichment fell from 0.500 to 0.481. Within donors, subtype and module enrichment were slightly higher after correction. We retain uncorrected scVI for analyses of patient-associated tumour heterogeneity and use the corrected representation as a sensitivity check. All 26 donors appeared in a single technical batch apiece, with donor–batch NMI 0.905. This overlap limits attribution of the changes to technical handling or biology. [Comparison figure](reports/phase5/integration_comparison.png) · [Run summary](reports/phase5/summary.json)

#### Reproduce the Phase 5 comparison

Run [05_patient_integration.ipynb](notebooks/05_patient_integration.ipynb) from the project root or the notebooks folder with the saved Phase 2 HVG input and the Phase 3 and 4 AnnData files. The notebook checks cell and gene order, trains the donor-conditioned scVI model and writes the comparison under [`reports/phase5/`](reports/phase5/). It reuses the fitted model when the training settings and input fingerprint match.

The [corrected UMAP](reports/phase5/umap_patient_batch.png) shows the same 30,000 cells coloured by major cell type, donor, Leiden cluster and clinical subtype. The donor panel complements the quantitative mixing results.

## Phase 6 - Clustering evaluation (planned)

To complete question (b), we will compare the saved representations using the same neighbour and Leiden settings. We will quantify agreement with major and finer author cell-type annotations using ARI, NMI and cluster composition. Within the annotated malignant epithelial compartment, we will rebuild the graph and cluster without using cell-state or subtype labels.

After clustering, we will compare the tumour clusters with the authors' single-cell intrinsic subtype labels where those labels can be matched to the atlas. We will report label coverage and cluster composition by donor. Marker programmes and recurrence across patients will help us assess whether clusters capture shared states or mainly reflect individual tumours. The patient-level clinical subtype provides context for this analysis.

## Phase 7 - LDVAE interpretability (planned)

We plan to train LDVAE and inspect its linear decoder loadings. We will look at the genes associated with each latent dimension and how those dimensions relate to the annotated cell types. We will compare its representation and gene loadings with PCA and scVI, discussing the trade-off between interpretability and representation quality.

## Phase 8 - Biological analysis (completed)

We asked which genes separate the tumour states and whether the differential expression (DE) results survive when the patient, not the cell, is the unit of replication. We worked on the **24,474 malignant epithelial cells with an intrinsic subtype call, from 20 donors**, and compared each call (Basal, Her2, LumA, LumB) with the other malignant cells using three methods:

- a **cell-level rank-sum test** (Mann-Whitney U) on log-normalized expression, with up to 3,000 cells per side;
- **scVI differential expression** on a fitted scVI model, which is also cell-level;
- a **paired pseudobulk test**: counts are summed per donor and group, normalized, and the log fold changes are tested across donors (at least 20 cells on each side, at least six donors, Benjamini-Hochberg correction). This is our donor-aware analysis.

A contrast is only testable when enough donors carry more than one call. When it is not, we report it as not testable and do not replace it with a different test. T cells against all other cells served as a positive control.

**What we found.**

| Subtype | Cell-level test | scVI | Paired pseudobulk |
| --- | ---: | ---: | ---: |
| Basal | 1,244 | 0 | 1 |
| Her2 | 997 | 0 | 0 |
| LumA | 1,276 | 0 | 3 |
| LumB | 890 | 0 | 287 |

Significant genes at FDR 0.05 and |log2 fold change| above 0.5. The cell-level and scVI tests use the 2,000 HVGs, the pseudobulk test uses about 14,000 genes.

- **Cell-level tests are not safe with patients as replicates.** When we split the donors at random into two meaningless groups (ten times), the cell-level test called **814 genes on average (40.7% of the 2,000 tested)** and the donor-level pseudobulk test **0.1**. The long lists of significant genes therefore describe patients as much as subtypes.
- **The positive control works.** In the T-cell contrast, five of six canonical markers (CD3D, CD3E, CD3G, CD2, TRAC, IL7R) were among the top 50 genes for the cell-level test and for scVI, and four of six for the pseudobulk test.
- **scVI is limited by patient heterogeneity.** No gene passed its FDR rule in any subtype, even with a smaller `delta`. The highest posterior probability of differential expression was 0.94 (Basal), 0.85 (Her2), 0.91 (LumA) and 0.84 (LumB), which cannot reach a 5% FDR. We therefore compare the methods through their top-ranked genes. The top 50 genes of the cell-level test and the pseudobulk test overlap little (median Jaccard index 0.05).
- **Known biology.** Ranked by log2 fold change, the pseudobulk test recovered **10 of 18 proliferation genes in LumB** (1 of 18 when ranked by its t-statistic). It did not recover the basal panel (0 of 10) or the HER2-amplicon panel (0 of 7). The paired test compares cells of different calls inside the same tumour, whereas the marker panels describe differences between tumours, so the two answer different questions. Gene-set enrichment on the pseudobulk statistics (MSigDB Hallmark) agreed with the biology: E2F targets and the G2-M checkpoint were higher in LumB (normalized enrichment score 4.12 and 3.71) and lower in Basal (-3.80 and -3.54), and epithelial-mesenchymal transition was higher in Basal (2.86). Twenty of the 28 subtype-programme pairs for the seven programmes named in our proposal reached FDR below 0.05.
- **Stability.** Removing one donor at a time changed the top 50 genes of the pseudobulk test noticeably: the median Jaccard index with the full list was 0.43 (Basal), 0.41 (Her2), 0.52 (LumA) and 0.69 (LumB), with minimum values of 0.28, 0.18, 0.33 and 0.56.

These are exploratory results from 20 donors, most of whom carry mostly one call, and the subtype calls are close to patient labels. We do not claim validated biology. The 2,000 HVGs were selected with all donors, and the scVI model is a single fit.

#### Reproduce the Phase 8 results

Run [08_biological_analysis.ipynb](notebooks/08_biological_analysis.ipynb) from the project root or the notebooks folder after Phase 2. It needs `data/processed/breast_cancer_hvg.h5ad` and the all-gene count snapshot, which it rebuilds from `data/breast_cancer.h5ad` if it is missing. It loads a saved scVI model only when it was trained on the same 2,000 genes. Otherwise it trains one with the Phase 4 settings (about 40 minutes on a CPU) and records this in the run summary. Gene-set enrichment is optional and needs `gseapy` and an internet connection. If the Phase 7 loadings are available, the notebook also compares them with the DE genes. Results are written to [`reports/phase8/`](reports/phase8/).

The cell-level test is implemented gene by gene instead of with scanpy's `rank_genes_groups`, because that function crashed our Jupyter kernel on the full set of cells.

## Phase 9 - Robustness and generative checks (completed)

**Scale.** To run on a laptop CPU we trained every model in this phase for at most **50 epochs** (Phase 4 used 100) with early stopping on the validation ELBO, and applied the same budget to all models that we compare. Absolute values are therefore not interchangeable with the Phase 4 numbers.

**Part A: robustness.** Starting from scVI without patient correction (ten latent dimensions, 2,000 HVGs, Leiden resolution 1.0), we changed one factor at a time and compared each change with the spread of five training seeds.

| Change | Clusters | ARI | NMI | Donor NMI |
| --- | ---: | ---: | ---: | ---: |
| Baseline, five seeds (mean) | 49.8 | 0.2185 | 0.6503 | 0.5254 |
| Latent dimensions 5 | 43 | 0.2147 | 0.6530 | 0.4707 |
| Latent dimensions 20 | 57 | 0.1992 | 0.6402 | 0.5522 |
| 1,000 HVGs | 45 | 0.2290 | 0.6608 | 0.4879 |
| 3,000 HVGs | 48 | 0.2230 | 0.6548 | 0.5256 |
| `donor_id` as batch | 32 | 0.3143 | 0.6971 | 0.3034 |

The seeds give an ARI range of 0.2050 to 0.2327, which we use as a noise band and not as a confidence interval. Changing the number of HVGs or using five latent dimensions stays inside the band for ARI. Twenty latent dimensions falls just below it and, like the number of clusters, depends on the latent size. **Conditioning on the donor is the only change that moves the ARI clearly above the band** and it lowers the agreement between clusters and donors (NMI from 0.53 to 0.30). This agrees with Phase 5. The validation loss still improved by at most 0.59% in the last ten epochs of the grid runs. The Leiden resolution changes the number of clusters directly: the mean ARI against the major cell types fell from 0.407 to 0.277 to 0.165 for PCA and from 0.312 to 0.215 to 0.157 for scVI at resolutions 0.5, 1.0 and 2.0, with scVI producing about 36, 50 and 69 clusters.

**Part B: negative binomial versus zero-inflated negative binomial (question e).** We split the 26 donors into three folds (9, 9 and 8 donors) with similar numbers of cells. For each fold we trained NB and ZINB scVI on the other donors with the same seed and settings, and drew 20 posterior predictive replicates for the held-out cells. We compared each gene's mean, variance and zero fraction with the observed counts, so the checks ask how well each likelihood describes unseen patients.

| Statistic (ZINB minus NB, mean over folds) | Change | Folds where ZINB is lower |
| --- | ---: | ---: |
| Median absolute log2 error, mean | -0.026 | 3 of 3 |
| Median absolute log2 error, variance | -0.050 | 3 of 3 |
| Mean absolute error, zero fraction | -0.0045 | 3 of 3 |

ZINB also had a higher held-out ELBO in every fold (about -647 against -698 on average), and its zero fraction was closer to the observed one for 70% of genes. The gene-level bootstrap intervals for the change in the zero-fraction and variance errors excluded zero in all three folds. The gain is **consistent but small**, and it is not uniform: the variance error barely changed in tumour epithelial cells and was slightly worse in fibroblasts (CAFs) and myeloid cells.

Neither likelihood describes the data well. The 95% predictive intervals cover only 13% of the genes for the mean, 24% to 25% for the variance and 8% (NB) or 12% (ZINB) for the zero fraction, and both models predict a larger variance than observed (median log2 bias of about 0.32 for NB and 0.19 for ZINB). The intervals reflect sampling variation given the fitted parameters, so coverage is a weak summary. The HVGs were selected with all donors, so the held-out donors influenced the gene panel in the same way for both models, and three folds with one seed do not support a significance test across folds.

#### Why Phase 9 uses a separate Python file

Training many scVI models, reclustering and sampling predictive replicates inside the notebook process **crashed the Jupyter kernel** on our machine. To avoid this, all heavy steps live in [`notebooks/phase9_worker.py`](notebooks/phase9_worker.py) and run, one at a time, in a fresh Python process started from the notebook: the HVG reselection, each training run of the grid, the Leiden resolution analysis, the smoke test, and every fold-and-likelihood pair of the predictive checks. The notebook itself only loads light libraries and never imports `torch`, `scvi` or `scanpy`, so a failing job cannot take the kernel down. Each finished job writes its results to disk and is skipped the next time we run the notebook, so an interrupted run resumes where it stopped. The output of each job is written to `reports/phase9/phase9_jobs.log`, and the number of threads is set at the top of the notebook (`THREADS`; use 1 if a job ends with a segmentation fault). The notebook and the worker must stay in the same folder.

#### Reproduce the Phase 9 results

Run [09_robustness_generative_checks_isolated.ipynb](notebooks/09_robustness_generative_checks_isolated.ipynb) from the project root or the notebooks folder with the Phase 2 HVG and count files and the Phase 3 PCA file. The notebook needs `phase9_worker.py` in the same folder. The grid (ten models, about nine minutes each on a laptop CPU) and the predictive checks (six models) take a few hours in total. The switches `RUN_GRID` and `RUN_PPC` run one part at a time. Tables and figures are written to [`reports/phase9/`](reports/phase9/) and the trained latents and models to `results/models/`.

## Phase 10 - Final comparison (planned)

We plan to bring together the saved results for PCA, scVI with and without integration, and LDVAE without retraining them. We will prepare figures, summaries and conclusions for our scientific poster, covering cell-type recovery, patient effects, interpretability and robustness. We will also discuss limitations and what these exploratory results can contribute to personalised oncology research.

The poster and final comparison will summarize the evidence for questions (a), (b) and (e), including where patient correction helps, which tumour states the clusters recover, and which count statistics each likelihood captures.

Patient-level clinical-subtype prediction remains an optional extension. If we explore it, we will split by patient and learn preprocessing and models within the training data, rather than reuse full-atlas features to report held-out performance.

