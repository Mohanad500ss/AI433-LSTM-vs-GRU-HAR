# LSTM vs GRU for Human Activity Recognition

**AI433 - Neural Networks and Deep Learning | Taibah University | Course Project (2026/2027)**

A controlled comparison of Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks for recognizing six daily activities from smartphone inertial signals.

- [Full project report (PDF)](report/AI433_LSTM_vs_GRU_Report.pdf)
- [Experiment notebook (code and saved outputs)](notebooks/AI433_LSTM_vs_GRU_UCI_HAR.ipynb)
- [Results table (CSV)](results/tables/model_comparison.csv)
- [All experiment figures](results/figures/)

## Research question

Does the more complex LSTM recurrent cell improve recognition accuracy enough to justify its additional computational cost compared with GRU?

## Dataset and methodology

The [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) contains inertial sensor recordings from 30 volunteers. Each input is a window of 128 time steps and nine sensor channels. The target classes are walking, walking upstairs, walking downstairs, sitting, standing and lying.

| Split | Subjects | Samples |
|---|---:|---:|
| Training | 17 | 5,952 |
| Validation | 4 | 1,400 |
| Test | 9 | 2,947 |

The official subject-wise test split is retained and four training subjects are held out for validation. Standardisation uses training statistics only.

```mermaid
flowchart LR
    A["128 × 9 sensor window"] --> B["Training-statistics standardisation"]
    B --> C["LSTM or GRU"]
    C --> D["Dense softmax · 6 classes"]
```

Both models use the same architecture and training protocol. Experiments include:

1. Identical baseline settings and a SimpleRNN reference.
2. One-factor-at-a-time sensitivity analysis.
3. Bayesian hyperparameter tuning with 15 trials per model, using validation accuracy.
4. Final evaluation on unseen test subjects using three seeds (42, 7, 2024).

## Results

Reported means and standard deviations from the saved notebook:

| Model | Configuration | Test accuracy | Macro F1 | Parameters | Training time |
|---|---|---:|---:|---:|---:|
| LSTM | Baseline | 89.35% ± 0.56 | 89.28% ± 0.55 | 19,334 | 34.5 s |
| GRU | Baseline | 89.19% ± 0.70 | 89.14% ± 0.76 | 14,790 | 20.2 s |
| LSTM | Tuned | **89.94% ± 0.48** | **89.96% ± 0.57** | 71,430 | 13.9 s |
| GRU | Tuned | 89.50% ± 0.70 | 89.44% ± 0.73 | **54,150** | **8.4 s** |

Standard deviations in accuracy and F1 are in percentage points; training time is mean total time on the recorded GPU runtime.

![Baseline and tuned test performance](results/figures/06_before_after_tuning.png)

The tuned LSTM achieved a macro F1 score 0.52 percentage points higher than GRU, a difference smaller than the largest observed seed-to-seed standard deviation (0.73 points). This suggests similar performance in this experiment, not a formal statistical equivalence test. GRU uses approximately 24% fewer parameters and 40% less total training time than the tuned LSTM in the recorded runs.

![Parameter counts and computational efficiency](results/figures/11_efficiency.png)

## Reproduce the experiment

**Recommended: Google Colab with a GPU runtime.**

1. Download the [notebook](notebooks/AI433_LSTM_vs_GRU_UCI_HAR.ipynb) from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and upload the notebook.
3. Choose **Runtime > Change runtime type**, then select a GPU if available.
4. Run all cells. The notebook downloads the dataset, trains the models, and exports figures and tables automatically.

The notebook retains the original code and recorded outputs. Set `FAST_MODE = True` in its configuration cell for a shortened smoke run; use `False` to reproduce the full experiment settings. Exact results and timing may vary with hardware, library versions and random seeds.

Recorded software versions: TensorFlow 2.21.0, Keras 3.13.2 and KerasTuner 1.4.8. See [requirements.txt](requirements.txt) for the Python dependencies.

For local Jupyter, install the dependencies and set the notebook's `HAR_DATA_ROOT` and `HAR_OUT_DIR` environment variables (or edit those two paths in its configuration cell) to writable paths outside Colab.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── AI433_LSTM_vs_GRU_UCI_HAR.ipynb
├── report/
│   └── AI433_LSTM_vs_GRU_Report.pdf
└── results/
    ├── figures/
    └── tables/
        └── model_comparison.csv
```

The figures are extracted from the original notebook's saved outputs. The dataset and generated training artifacts are not included; the notebook downloads the data and regenerates them.

## Course and authors

AI433 - Neural Networks and Deep Learning, Department of Artificial Intelligence and Data Science, College of Computer Science and Engineering, Taibah University.

Submitted to Prof. Mohammed Alsarem.

The project report includes the team members' names. University IDs are withheld in this public version for privacy.
