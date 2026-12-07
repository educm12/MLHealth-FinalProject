# Deep Generative Models for Personalised Oncology

We study the Wu et al. (2021) breast cancer atlas to compare PCA, scVI and LDVAE in terms of cell types, patient effects and interpretability. Our project uses Python and Jupyter notebooks, following Project 2 in `mlhc_projects.pdf`.

**Phases 1-5 are completed.** We update this README after each phase.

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
- `src/data_exploration.py`: expression-matrix inspection and cell QC.
- `src/preprocessing.py`: gene-detection counts and input-validation helpers.
- `src/evaluation.py`: ARI and NMI clustering scores.
- `src/visualization.py`: categorical embedding plots with consistent colors.

### Results and project files

- [Phase 4 report files](reports/phase4/): recorded run configuration, aggregate metrics, training history, cluster composition and figures.
- [Phase 5 report files](reports/phase5/): training history, donor mixing, annotation preservation, clustering agreement, UMAP panels and run settings.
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

## Phase 8 - Biological analysis (planned)

We plan to complement the loading analysis with differential expression and, if needed, gene-set enrichment. We will compare suitable scVI and Wilcoxon analyses and look for evidence supporting the biological interpretation of the groups. We will account for patient dependence and avoid treating cells from one patient as independent biological replicates.

## Phase 9 - Robustness and generative checks (planned)

We plan to test a manageable set of changes to latent dimensions, HVG counts, random seeds, patient integration and Leiden resolution. We will report variability and discuss the sensitivity of our conclusions, including the uneven cell retention observed during QC. We will choose relevant experiments rather than running every possible combination.

To answer question (e), we will fit scVI with negative binomial and zero-inflated negative binomial likelihoods on the same training cells and genes, keeping the other model settings fixed. For the same held-out cells from this atlas, we will draw posterior predictive count replicates and compare each gene's mean, variance and zero fraction with the observed counts. We will summarize errors and predictive intervals overall and by major cell type where sample sizes allow. We will report which statistics improve with zero inflation, where either likelihood fails, and whether the differences are consistent across replicates.

## Phase 10 - Final comparison (planned)

We plan to bring together the saved results for PCA, scVI with and without integration, and LDVAE without retraining them. We will prepare figures, summaries and conclusions for our scientific poster, covering cell-type recovery, patient effects, interpretability and robustness. We will also discuss limitations and what these exploratory results can contribute to personalised oncology research.

The poster and final comparison will summarize the evidence for questions (a), (b) and (e), including where patient correction helps, which tumour states the clusters recover, and which count statistics each likelihood captures.

Patient-level clinical-subtype prediction remains an optional extension. If we explore it, we will split by patient and learn preprocessing and models within the training data, rather than reuse full-atlas features to report held-out performance.
