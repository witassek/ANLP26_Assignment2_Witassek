# ANLP Assignment 2

**Author:** Yvo Witassek  
**Task:** Intent classification with a feedforward neural network.

## Requirements

- Python and NumPy for the model and training scripts
- Jupyter Notebook to run the notebook and Matplotlib to generate the figures

Install the dependencies in the Python environment used to run the project:

```bash
python -m pip install numpy
python -m pip install notebook matplotlib
```

## Project files

| Path | Purpose                                                                                                                   |
|---|---------------------------------------------------------------------------------------------------------------------------|
| `assignment2.py` | Selects and runs initial evaluation or training from the command line                                                     |
| `utils.py` | Loads the sentences and reference intents                                                                                 |
| `helper.py` | Runs training, measures accuracy and exports results to csv                                                               |
| `model/model_utils.py` | Builds the bag-of-words and one-hot label matrices and computes softmax, ReLU and its derivative                          |
| `model/ffnn.py` | Initializes the network, computes intent probabilities and predictions, propagates gradients and calculates cross-entropy |
| `data/dataset.csv` | Course dataset containing 1,000 sentences over 7 intents                                                                  |
| `activation_functions_witassek.ipynb` | Compares ReLU and sigmoid, plots the training losses and exports the figures to png                                       |
| `Assignment2_Report_Witassek.pdf` | Discussion report with training results, figures and interpretation                                                       |
| `Assignment2_AI_Documentation_Witassek.docx` | AI usage documentation table                                                                                              |
| `Assignment2_IndependentWork_Witassek.pdf` | Signed statement of independent work and AI use                                                                           |

## Execution

Run the following commands from the project directory containing `assignment2.py`, `data/` and `model/`.

### Full-batch evaluation and training

Measure the accuracy of the initial network:

```bash
python assignment2.py
```

Train the network for 1,000 epochs at a learning rate of 0.005 and measure accuracy before and after training:

```bash
python assignment2.py --train
```

Both commands write `batch_accuracy.csv`. If running both, run the initial evaluation first so the final file includes both measurements.

### Mini-batch and stochastic gradient descent

Run both bonus configurations with batch sizes 64 and 1 for 1,000 epochs, each at a learning rate of 0.005:

```bash
python assignment2.py --train --minibatch
```

### Notebook and figures

Open the notebook from the project directory:

```bash
jupyter notebook activation_functions_witassek.ipynb
```

## Output files

| File | Contents |
|---|---|
| `batch_accuracy.csv` | Initial accuracy and final accuracy when full-batch training is enabled |
| `batch_training_loss.csv` | Mean cross-entropy over all sentences before each full-batch update |
| `minibatch_accuracy.csv` | Shared initial accuracy and final accuracy for mini-batch training and SGD |
| `minibatch_training_loss_64.csv` | Mean cross-entropy over the current mini-batch before each update |
| `minibatch_training_loss_1.csv` | Cross-entropy of the current sentence before each SGD update |
| `batch_training_loss.png` | Mean cross-entropy across all 1,000 sentences as full-batch training progresses |
| `minibatch_training_loss.png` | Cross-entropy per update and mean recorded loss per epoch for mini-batch training and SGD |

The generated file `minibatch_training_loss_1.csv` (about 33 MB) is too large for GitHub's 25 MiB browser upload limit.

## Model configurations

The network uses counts of whitespace-separated tokens, with tokens occurring once pooled under `<UNK>`. It has 150 ReLU hidden neurons and a softmax output over seven intents. Both weight matrices and bias vectors are initialized from a uniform distribution between -1 and 1 using seed 1.

Full-batch training averages the cross-entropy gradient across all 1,000 sentences for one update per epoch. Mini-batch training and SGD average over up to 64 sentences and one sentence per update, respectively. All three procedures use the supplied corpus for both training and accuracy evaluation.

The course dataset is sampled from the [June 2017 custom intent engines benchmark](https://github.com/sonos/nlu-benchmark/tree/master/2017-06-custom-intent-engines).
