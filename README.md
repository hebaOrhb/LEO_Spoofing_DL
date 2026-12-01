# Detecting Spoofed Satellite Signals

A receiver can pick up a signal that appears to come from a satellite even when it comes from another transmitter. This is called **signal spoofing**. This project explores whether machine learning can tell genuine satellite signals apart from spoofed ones.

[View the project notebook](LEO_Spoofing_DL.ipynb)

## What data do we use?

We use the [Aerial Spoofing Detection Dataset](https://github.com/JosWigchert/AerialSpoofingDetectonDataset). It contains recordings of genuine Iridium satellite signals and spoofed signals collected during controlled drone experiments.

## How do we compare the models?

We divide each recording into short sections called **windows**. Every model receives the same windows, each containing **1,000 I/Q samples**. I/Q samples describe how the received radio signal changes over time.

We use one set of recordings to train the models, a second set to decide when each model should flag a signal, and a third set to test performance. All windows from a recording stay in the same set. This prevents a model from being trained and tested on different pieces of the same recording file.

## What models do we test?

| Model | How it looks for spoofing |
|---|---|
| Sparse Autoencoder | Turns each window into an image of how its signal samples are distributed. It learns what genuine images look like and flags images it struggles to reconstruct. |
| 1D-CNN | Learns patterns directly from the sequence of signal samples. |
| MACNN variant | Looks for patterns over shorter and longer parts of each signal window. |
| Isolation Forest | Learns what is typical of genuine signals and flags unusual windows. |
| Random Forest | Combines decisions from many decision trees to estimate whether a signal is spoofed. |

## How do we read the results?

The notebook compares all five models on the same test windows and identifies the model with the highest **Test ROC-AUC** in the current run. ROC-AUC measures how well a model ranks spoofed signals above genuine ones across different detection thresholds. A higher score means better separation.

We also report **accuracy**, the share of all decisions that were correct, and **recall**, the share of spoofed signals the model caught. The **false positive rate** shows how often genuine signals were incorrectly flagged.

## Comparison with the published study

The notebook also includes an optional experiment that evaluates the Sparse Autoencoder separately for each drone scenario and altitude. Set `RUN_FIVE_FOLD = True` in Cell 4 to run it. The experiment repeats the evaluation across five data splits for comparison with the corresponding conditions in the [published study](https://arxiv.org/abs/2412.16008).
