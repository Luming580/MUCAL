# MUCAL

## Overview

MUCAL is an active learning framework based on partial feedback. It
studies how to improve annotation efficiency through cost-aware sample
and question selection under a limited annotation budget.

The framework supports multiple datasets, hierarchical question sets,
different sample selection strategies, and budget-constrained active
annotation.

## Project Structure

``` text
project/
├── main.py                 # Main entry point
├── config.py               # Experiment configuration
├── model.py                # Core model and active learning logic
├── iters.py                # Dataset loading and preprocessing
├── questions.py            # Question generation and cost calculation
├── init.py                 # Network initialization
├── embedding\_hierarchy.py  # Embedding-based hierarchy
├── vagery.py               # VaGeRy module
├── prepare\_data.py         # Dataset preparation
└── script/
    └── data/               # Dataset files and preprocessing outputs
```

## Supported Datasets

* CIFAR-10
* CIFAR-100
* TinyImageNet-200
* ImageNet-64 (100-class subset)

## Requirements

Main dependencies:

* Python
* PyTorch
* torchvision
* NumPy
* NLTK
* Pillow
* SciPy
* Transformers

Install the required packages according to your environment.

For WordNet-based question generation, download the NLTK WordNet corpus:

``` python
import nltk
nltk.download('wordnet')
nltk.download('omw-1.4')
```

## Data Preparation

Use the following command to prepare the CIFAR datasets:

``` bash
python prepare\_data.py
```

TinyImageNet-200 and ImageNet-64 require their corresponding dataset files to be prepared in advance and organized according to the directory structure expected by the program.

Some optional experiments require additional preprocessing files.
Complete the corresponding preprocessing steps before running those
experiments.

## Running Experiments

Run the main program:

``` bash
python main.py
```

Experiment settings can be modified in `config.py` or passed through
command-line arguments.

### Main Parameters

**1. Dataset and Question Settings**

* `--name`: Dataset name.
* `--question-set`: Question set type.

**2. Annotation Budget**

Each experiment consists of 10 rounds. The per-round and total budgets
are set according to the dataset:

\---

Dataset                      Per-round budget              Total budget
(`round-budget-cost`)           (`total-money`)

\---

CIFAR-10                               25,000                   250,000

CIFAR-100                              50,000                   500,000

TinyImageNet-200                      300,000                 3,000,000

* `--round-budget-cost`: Annotation cost budget for each round.
* `--total-money`: Total annotation cost budget across all 10 rounds.

**3. Selection Strategy and Cost Settings**

* `--score-rule`: Acquisition scoring rule. The default is `EIG-COST`.
* `--ifcost`: Whether to consider annotation costs in the acquisition
  function.
* `--ifdiscount`: Whether to use discounted annotation costs.
* `--uncertainty`: Whether to incorporate uncertainty into the
  acquisition function.
* `--hybrid\_mode`: Whether to enable the hybrid selection strategy.
* `--decay\_alpha`: Decay coefficient. The default value is `0.2`.

**4. Other Settings**

* `--random-seed`: Random seed used to control experimental
  randomness.

## Experimental Outputs

Experimental outputs are saved in the configured model directory,
including:

* Training logs
* Model parameters
* Validation results
* Annotation cost statistics
* Question selection records

