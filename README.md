# MUCAL

## Overview

MUCAL is an active learning framework based on partial feedback. It studies how to improve annotation efficiency through cost-aware sample and question selection under a limited annotation budget.

The framework supports multiple datasets, hierarchical question sets, different sample selection strategies, and budget-constrained active annotation.

## Project Structure

``` text
MUCAL/
├── main.py                         # Main entry point
├── configs/
│   ├── dataset/                    # Dataset files
│   ├── config.py                   # Experiment configuration
│   ├── init.py                     # Network initialization
│   ├── iters.py                    # Dataset loading and preprocessing
│   └── questions.py                # Question generation and cost calculation
├── model/
│   └── model.py                    # Core model and active learning logic
├── README.md
└── requirements.txt
```

Run commands from the project root directory. The dataset files are stored under `configs/dataset/`. Make sure the dataset paths in the configuration match this directory structure.

## Supported Datasets

-   CIFAR-10
-   CIFAR-100
-   TinyImageNet-200

## Requirements

Main dependencies:

-   Python
-   PyTorch
-   torchvision
-   NumPy
-   NLTK
-   Pillow
-   SciPy
-   Transformers

Install the required packages according to your environment:

``` bash
pip install -r requirements.txt
```

For WordNet-based question generation, download the NLTK WordNet corpus:

``` python
import nltk

nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Data Preparation

Place the dataset files under `configs/dataset/` and organize them according to the directory structure expected by the program.

TinyImageNet-200 require their corresponding dataset files to be prepared in advance.

Some optional experiments may require additional preprocessing files. Complete the corresponding preprocessing steps before running those experiments.

## Running Experiments

Run the main program from the project root:

``` bash
python main.py
```

Experiment settings can be modified in `configs/config.py` or passed through command-line arguments.

## Main Parameters

### 1. Dataset and Question Settings

-   `--name`: Dataset name.
-   `--data-dir`: Dataset directory. Set this to the location of the selected dataset under `configs/dataset/`.
-   `--question-set`: Question set type.

### 2. Annotation Budget

Each experiment runs for a maximum of 10 rounds. The per-round and total budgets for each dataset are shown below.

| Dataset | Per-round Budget (`round-budget-cost`) | Total Budget (`total-money`) |
|:---|---:|---:|
| CIFAR-10 | 25,000 | 250,000 |
| CIFAR-100 | 50,000 | 500,000 |
| TinyImageNet-200 | 300,000 | 3,000,000 |

The budget-related parameters are described below.

| Parameter | Description |
|:---|:---|
| `--round-budget-cost` | Annotation cost budget for each round |
| `--total-money` | Total annotation cost budget across all 10 rounds |

**Maximum number of rounds:** 10. After the tenth round, any remaining unused budget will not be used to start an additional round.

### 3. Selection Strategy and Cost Settings

-   `--score-rule`: Acquisition scoring rule. The default is `MUCAL`.
-   `--ifcost`: Whether to consider annotation costs in the acquisition
    function.
-   `--ifdiscount`: Whether to use discounted annotation costs.
-   `--uncertainty`: Whether to incorporate uncertainty into the
    acquisition function.
-   `--hybrid_mode`: Whether to enable the hybrid selection strategy.
-   `--decay_alpha`: Decay coefficient. The default value is `0.2`.

### 4. Other Settings

-   `--random-seed`: Random seed used to control experimental
    randomness.

## Experimental Outputs

Experimental outputs are saved under `result/`:

-   `result/annotations/`: Annotation records.
-   `result/logs/`: Training logs and experiment records.
-   `result/params/`: Saved model parameters.
