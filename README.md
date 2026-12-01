# LEO Satellite Signal Spoofing Detection

This project evaluates five models for detecting spoofed Iridium signals using the [Aerial Spoofing Detection Dataset](https://github.com/JosWigchert/AerialSpoofingDetectonDataset). Legitimate recordings are labeled `0`, and spoofed recordings are labeled `1`.

[View the notebook](LEO_Spoofing_DL.ipynb)

## Data Preparation and Splitting

The notebook derives the train, validation, and test file assignments from non-overlapping 256-sample windows using `StratifiedGroupKFold` with five folds and random seed `42`. The source file path serves as the group ID, keeping all windows from a file in the same split.

The first fold is used for testing, the second for validation, and the remaining three for training. The target proportions are approximately 60% training, 20% validation, and 20% testing. The actual proportions depend on the number of windows in each recording.

After assigning the files to splits, the notebook divides each recording into non-overlapping windows of 1,000 complex I/Q samples. All five models use these same windows and labels for the held-out evaluation. Each model prepares its inputs as described below. Standardization statistics and histogram bin edges are computed from training data.

## Models

| Model | I/Q samples per window | Input and training |
|---|---:|---|
| Sparse Autoencoder | 1,000 | Converts each I/Q window into a 224 × 224 histogram. It trains on legitimate windows only using L-BFGS and uses reconstruction mean squared error as its detection score. |
| 1D-CNN | 1,000 | Uses standardized I and Q channels and trains on both classes using Adam. |
| MACNN variant | 1,000 | Uses standardized I and Q channels, multiscale convolutions, and channel attention. It trains on both classes using Adam. |
| Isolation Forest | 1,000 | Uses standardized amplitude, power, spectral, and phase features. It fits on legitimate windows only. |
| Random Forest | 1,000 | Uses the same extracted features and trains on both classes. It uses the predicted probability of spoofing as its detection score. |

## Held-Out Test Results

The final table reports **Test ROC-AUC, accuracy, average precision, recall, and false positive rate**. Decision thresholds are selected on the validation set and applied to the test set to produce classifications and confusion matrices. Test ROC-AUC is computed from the test scores before thresholding.

All five models are evaluated on the same held-out windows. The notebook identifies the model with the highest Test ROC-AUC from the current run.

## Autoencoder Evaluation by Scenario and Altitude

Set `RUN_FIVE_FOLD = True` in Cell 4 to run the optional comparison by scenario and altitude. The five-fold evaluation trains the Sparse Autoencoder on legitimate windows from the training files in each fold. It then scores legitimate windows from the held-out files together with spoofed windows for each scenario and altitude.

The notebook reports the 5th percentile, median, and 95th percentile of ROC-AUC across the five folds. For comparison with [Wigchert et al.](https://arxiv.org/abs/2412.16008), use the results for the corresponding scenario and altitude.

## Output Files

| File | Contents |
|---|---|
| `spoofing_dl_results.csv` | Final held-out test metrics for the five models |
| `sparse_autoencoder_auc_by_altitude_folds.csv` | Autoencoder ROC-AUC by fold, scenario, and altitude (optional) |
| `sparse_autoencoder_auc_by_altitude.csv` | Autoencoder ROC-AUC summary by scenario and altitude (optional) |

## Split Limitation

Grouping by source file keeps windows from the same file together. Holding out entire recording sessions would require a verified mapping that assigns all files from each session to the same group.
