# Spatiotemporal EEG Analysis (STIBS / braSTIBS) for Predicting Bipolar II Disorder Conversion

Research implementation of selected methods from the following article.

> **Hwang, H.-H.**, Kim, S., & Kim, J. S. (2026). Machine learning-based prediction of bipolar II disorder conversion in major depressive disorder using spatiotemporal EEG analysis: a 3-year prospective cohort study. *International Journal of Bipolar Disorders*. Published online 19 November 2026 (article in press). [https://doi.org/10.1186/s40345-026-00448-4](https://doi.org/10.1186/s40345-026-00448-4)

## Scope and data handling

For research only. The examples generate synthetic data. No clinical data, model artifacts or rights to access or redistribute participant data are included. Refer to the article's data availability statement. Use only authorized, trusted local files. Keep participant codes, inputs, logs, workbooks and predictions in restricted storage outside this project.

## Python setup

Validated with CPython 3.12.10 on Windows. In a fresh virtual environment, run these commands from the project root. The pins reflect the validation environment and may differ from the original study.

```bash
python -m pip install -r requirements.txt
python -m pip check
python examples/demo_synthetic.py
python examples/test_safeguards.py
```

## MATLAB workflow

Use MATLAB R2024b with Signal Processing, Wavelet and Statistics and Machine Learning Toolboxes. Parallel Computing Toolbox is optional for parallel execution. Install [EEGLAB](https://sccn.ucsd.edu/eeglab/) with Curry import, firfilt, clean_rawdata, AAR/SOBI and ICLabel plus a compatible REST wrapper exposing `ref_infinity(EEG)`.

Run the statistical regression check from the project root.

```matlab
addpath(genpath(fullfile(pwd,'matlab')))
test_stibs_statistics()
```

Start each batch with empty `data/preprocessed` and `data/clean60s_set` directories. Archive previous results separately. Selection records the accepted file list and SHA-256 digests of both SET and FDT files. Analysis and feature assembly check that list and the file contents before proceeding. Keep the selection report, EEG files and analysis together in private storage. Recreate older selections without digests from their verified inputs. These integrity checks require MATLAB with the JVM enabled.

For authorized analyses, initialize EEGLAB and switch to a fresh private directory after setting the path. Provide eyes-open 1 kHz Curry recordings in `data/raw_cdt`, a verified montage at `resources/channel_locations_62ch.ced` and one record per participant in `data/features/participants.xlsx`. `ID` is the unique recording basename without extension. `Group` is 0 for stable MDD, 1 for converted BD II and 2 for controls. Optional clinical columns are `BDI_II`, `STAI_S` and `STAI_T`.

```matlab
preprocess_resting_eeg_rest()
extract_clean60s_segment_qc()
run_stibs_analysis()
assemble_stibs_features()
welch_anova_three_groups(4)
```

- The workflow resamples to 250 Hz, applies 1–45 Hz filtering, reduces artifacts, re-references with REST and selects a 60 s segment. The S1.3 removal limit is 20% per decomposition. Verify SOBI, ICA, interpolation and montage settings independently. If only the AAR wrapper is available, it cannot certify the ocular removal count. Check `EEG.etc.sobiQC.verified` and independently confirm the cap before accepting any flagged recording.
- At word length 4 the predictors comprise one global STNRI, nine regional braSTNRI and 36 pairwise braSTIBS distances. Each non-randomness estimate uses 1,000 shuffled sequences. `run_stibs_analysis(false,true)` enables adaptive stopping for sensitivity analysis. The nine regions use 52 of 62 electrodes (S1.4). The ratio of autocorrelation-adjusted windows to the fewest patterns covering 95% of probability mass must exceed 10. `run_stibs_analysis(false,false,true)` additionally caps windows at the non-overlapping count for sensitivity analysis. Entropy weights include an offset of 5% of their unnormalized mean over the union of observed words (S1.5–S1.6).
- For exploratory lengths 5–8, verify eligibility and cohort coverage. When comparing lengths, use the fixed model, selector and sampler chosen at length 4 on the corresponding feature tables.
- The primary analysis uses Welch tests for 46 features, BH false discovery rate control and Games–Howell comparisons. Use `welch_anova_three_groups(4,true)` for permutation sensitivity only when exchangeability is defensible. `stibs_multivariate_outlier_qc()` is descriptive. Never filter the prediction cohort using group-informed QC.
- The assembler writes `stibs_features.xlsx` for group statistics and `stibs_ml_m4.xlsx` for classification. The latter excludes controls and clinical variables. Verify cohort coverage before comparing analyses.

## Classification

The reduced synthetic example calls the production MLP pipeline with mutual-information selection and SMOTE. For a prespecified evaluation of the reported leading combination, replace `../private` with the restricted path. The full run can require substantial CPU time.

```bash
python python/eeg_nested_cv_core.py --help
python python/eeg_nested_cv_core.py --input ../private/data/features/stibs_ml_m4.xlsx --id-col ID --label-col Group --positive-labels 1 --negative-labels 0 --include-regex "^(GlobalSTNRI$|braSTNRI_values_|braSTIBS_matrix_)" --models mlp --selector kbest_mi --sampler smote --outer-splits 5 --outer-repeats 20 --inner-splits 5 --n-iter 60 --n-boot 2000 --run-permutation --n-permutations 1000 --run-shap --n-jobs 1 --output-dir ../private/results_stibs
```

For the benchmark in [Supplementary Methods S1.7–S1.9](https://link.springer.com/article/10.1186/s40345-026-00448-4), replace `--models mlp --selector kbest_mi --sampler smote` with `--study-benchmark --random-state 42 --scoring roc_auc --threshold-mode youden` in the command above. Choose a new output directory. This preset sets 11 classifiers × 6 selectors × 6 samplers (396 combinations) including XGBoost and excluding QDA and random undersampling. It overrides custom model and combination lists. The evaluation and search budgets still come from the command line. A failed search stops the benchmark. Investigate the failed folds before proceeding.

With 396 screened combinations and 1,000 permutations, the smallest attainable Bonferroni-adjusted p-value is 396/1,001 (about 0.396). An adjusted p-value below 0.05 requires at least 7,920 permutations even with zero exceedances. This lower bound concerns resolution alone. Prespecify a permutation budget appropriate for the required precision and distinguish this benchmark from a single prespecified configuration.

The study used Python 3.11. Hyperparameter ranges, stage-specific random seeds and details of the autocorrelation adjustment may differ from the original analysis. In particular, the XGBoost positive-class weight grid `[1, 2, 4, 8]` is an implementation choice. Fixed combinations are ranked by pooled AUC, higher mean fold AUC and lower fold AUC SD. Subsequent fitting uses the leading combination. Fold comparisons use the within-repeat split count for the corrected resampled variance.

## Interpretation and safeguards

- Fold and seed summaries report sample standard deviations only when at least two values are finite. Undefined values appear as blank cells in the exported workbooks.
- Use an empty output directory per analysis and prespecified numeric predictors only. Exclude identifiers, follow-up outcomes and label-derived measures. Do not screen predictors or participants using group differences before cross-validation.
- A participant key keeps all repeated records in the same inner and outer partitions. Imputation, scaling, selection, resampling and tuning use training data. Calibration maximizes Youden's J on inner validation scores. Incomplete candidates are discarded. Failed calibration or an entirely failed search stops the analysis.
- Repeated out-of-fold scores are averaged per participant. Majority voting assigns ties to the positive class. Decision-function scores are transformed margins and should not be interpreted as probabilities. RBF-SVM probability calibration and MLP early stopping are disabled to avoid internal row-wise holdouts after resampling. Bootstrap intervals condition on the predictions and require at least 50 valid replicates. They omit uncertainty from refitting.
- Ranking candidates on pooled predictions is exploratory. A selected winner can have optimistic performance. Full permutations repeat tuning within that family or configuration. The raw Monte Carlo p-value is conditional on the choice. A Bonferroni bound covers screened candidates per prespecified metric only. It does not cover other outcomes, feature sets or seeds. The selection over families is not repeated under the null. Use a prespecified analysis or independent validation for confirmation.
- SHAP values describe a full-data refit. They have no causal interpretation. Class weights are never estimated from the full outcome vector.
- Check the effective split counts, fold metrics, warnings, predictions and summaries. Run-local keys must not be used to join independent runs. All outputs remain sensitive.

## Methodological Attribution

- The symbolic spatiotemporal information-based similarity (STIBS / STNRI / braSTIBS) formulation follows Wan et al. (2024), *Chaos*, 34(11), 113124.

## Citation

```bibtex
@article{hwang2026ijbd,
  author  = {Hwang, Hyeon-Ho and Kim, Sungkean and Kim, Ji Sun},
  title   = {Machine learning-based prediction of bipolar {II} disorder conversion in major depressive disorder using spatiotemporal {EEG} analysis: a 3-year prospective cohort study},
  journal = {International Journal of Bipolar Disorders},
  year    = {2026},
  doi     = {10.1186/s40345-026-00448-4}
}
```

## License

The [MIT License](LICENSE) covers this project’s original source. External tools, articles and data retain their respective terms. See [CITATION.cff](CITATION.cff).
