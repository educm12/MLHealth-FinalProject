# Deep Generative Models for Personalised Oncology

We study the Wu et al. (2021) breast cancer atlas to compare PCA, scVI and LDVAE in terms of cell types, patient effects and interpretability. Our project uses Python and Jupyter notebooks, following Project 2 in `mlhc_projects.pdf`.

**Phases 1-4 are completed.** We update this README after each phase.

## Files and outputs

### Data

- `data/breast_cancer.h5ad`: original atlas, kept unchanged.
- `data/processed/breast_cancer_filtered_counts.h5ad`: counts after cell and gene filtering, including non-HVG genes.
- `data/processed/breast_cancer_hvg.h5ad`: common model input; log-normalized expression in `X` and counts in `layers["counts"]`.
- `data/processed/breast_cancer_pca.h5ad`: PCA scores, neighbour graph, UMAP and clusters.
- `data/processed/breast_cancer_scvi_no_batch.h5ad`: scVI embeddings, graph, UMAP and clusters without patient correction.

### Notebooks and reusable code

- [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb): dataset structure, composition and quality control (QC).
- [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb): filtering, normalization and highly variable gene (HVG) selection.
- [03_pca_baseline.ipynb](notebooks/03_pca_baseline.ipynb): PCA, clustering and annotation agreement.
- `src/data_exploration.py`: expression-matrix inspection and cell QC.
- `src/preprocessing.py`: gene-detection counts and input-validation helpers.
- `src/evaluation.py`: ARI and NMI clustering scores.
- `src/visualization.py`: categorical embedding plots with consistent colors.

### Results and project files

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

## Phase 4 - scVI (planned)

We plan to train scVI on the preserved counts using a Negative Binomial likelihood. We will use CUDA if it is available and keep CPU execution possible. We will inspect the training history, extract a latent representation, and apply the same initial neighbour-graph, Leiden and ARI/NMI setup as our PCA baseline. We will save the trained model, embeddings and scores. This phase has not started.

## Phase 5 - Patient integration (planned)

We plan to compare PCA, scVI without patient correction and scVI with `donor_id` as a batch variable. We will examine patient mixing together with cell-type preservation, considering malignant and immune cells separately where the annotations allow it. More patient mixing alone will not count as a better result, because some patient differences may be biological.

## Phase 6 - Clustering evaluation (planned)

We plan to compare the saved representations with a shared evaluation protocol. We will examine ARI/NMI, cluster composition, contingency matrices and silhouette scores where they are appropriate. This will extend the initial PCA evaluation and help us understand which groups each model separates or mixes.

## Phase 7 - LDVAE interpretability (planned)

We plan to train LDVAE and inspect its linear decoder loadings. We will look at the genes associated with each latent dimension and how those dimensions relate to the annotated cell types. We will compare its representation and gene loadings with PCA and scVI, discussing the trade-off between interpretability and representation quality.

## Phase 8 - Biological analysis (planned)

We plan to complement the loading analysis with differential expression and, if needed, gene-set enrichment. We will compare suitable scVI and Wilcoxon analyses and look for evidence supporting the biological interpretation of the groups. We will account for patient dependence and avoid treating cells from one patient as independent biological replicates.

## Phase 9 - Robustness (planned)

We plan to test a manageable set of changes to latent dimensions, HVG counts, random seeds, patient integration and Leiden resolution. We will report variability and discuss the sensitivity of our conclusions, including the uneven cell retention observed during QC. We will choose relevant experiments rather than running every possible combination.

## Phase 10 - Final comparison (planned)

We plan to bring together the saved results for PCA, scVI with and without integration, and LDVAE without retraining them. We will prepare figures, summaries and conclusions for our scientific poster, covering cell-type recovery, patient effects, interpretability and robustness. We will also discuss limitations and what these exploratory results can contribute to personalised oncology research.

Patient-level clinical-subtype prediction remains an optional extension. If we explore it, we will split by patient and learn preprocessing and models within the training data, rather than reuse full-atlas features to report held-out performance.
