# LEO_Spoofing_DL
## Spoofing Detection Methodology

We use the Aerial Spoofing Detection Dataset for binary classification.
Legitimate recordings are labeled `0`, and spoofed recordings are
labeled `1`. Each I/Q file is divided into non-overlapping windows of
256 complex samples. Each window inherits the label and group ID of
its source file.

### Train, Validation, and Test Split

The split is performed by I/Q file. All windows from the same file
are assigned to exactly one split. For example, if a file is assigned
to the test set, every window from that file stays in the test set.

We use `StratifiedGroupKFold` with five folds and a random seed of 42.
The first fold is used for testing, the second for validation, and
the remaining three for training. This targets roughly 60% training,
20% validation, and 20% testing. The actual percentages can differ
because files contain different numbers of windows. Each split must
contain both legitimate and spoofed examples.

| Split | Purpose |
|---|---|
| Training | Fit the normalization parameters and train the models. The Sparse Autoencoder trains on legitimate windows only. The 1D-CNN and MACNN variant train on both classes. |
| Validation | Monitor training and select one detection threshold per model. The autoencoder uses legitimate windows for early stopping and both classes for threshold selection. |
| Test | Evaluate all three models on the same held-out files using their fixed validation thresholds. |

Normalization statistics are computed from the training split and
applied to all three splits. The Sparse Autoencoder scores each window
using reconstruction error. The 1D-CNN and MACNN variant output a
spoofing score. We report ROC-AUC, average precision, recall, and false
positive rate, along with a confusion matrix for each model.

### Split Limitation

The current group ID is the source file path. This guarantees separation
at the file level. Session-level separation requires a verified mapping
from files to recording sessions or attack runs. If one session spans
multiple files, those files must share a group ID before splitting.
