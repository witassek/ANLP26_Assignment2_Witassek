# ANLP Assignment 2

**Author:** Yvo Witassek  
**Task:** Intent classification with a feedforward neural network.

## Requirements

- Python and NumPy for the model and training scripts. The comparison runs use the same dependencies.
- Jupyter Notebook to run the notebooks and Matplotlib to generate the figures
- tqdm for the progress bar in comparison runs

Install the dependencies in the Python environment used to run the project:

```bash
python -m pip install numpy tqdm
python -m pip install notebook matplotlib
```

## Project Files

| Path                                         | Purpose                                                                                                                                                  |
| -------------------------------------------- |----------------------------------------------------------------------------------------------------------------------------------------------------------|
| `assignment2.py`                             | Runs the assignment procedures or the comparison configurations selected from the command line                                                           |
| `utils.py`                                   | Loads sentences and reference intents, removes course overlaps from Sonos, and splits the remaining Sonos sentences by intent                            |
| `helper.py`                                  | Runs training, records batch loss for the assignment runs, and writes training and test accuracy for the comparison endpoints                            |
| `model/model_utils.py`                       | Builds unigram or bigram count matrices and one-hot label matrices, computes softmax, and provides ReLU and sigmoid with their derivatives               |
| `model/ffnn.py`                              | Initializes the network, selects the hidden activation, computes intent probabilities and predictions, propagates gradients and calculates cross-entropy |
| `data/dataset.csv`                           | Course dataset containing 1,000 sentences over 7 intents                                                                                                 |
| `data/sonos_intents_all.csv` | Combined sonos benchmark data for the seven intents, used to derive the separate sonos training corpus and the shared test set                           |
| `activation_functions_witassek.ipynb`        | Compares ReLU and sigmoid, plots the training losses and exports the figures to png in `/results`                                                        |
| `model_comparison_witassek.ipynb` | Reads the comparison accuracy table, calculates training cost for each endpoint, and plots / evaluates training and test accuracy against their cost     |
| `Assignment2_Report_Witassek.pdf`            | Discussion report with training results, figures and interpretation                                                                                      |
| `Assignment2_AI_Documentation_Witassek.docx` | AI usage documentation table                                                                                                                             |
| `Assignment2_IndependentWork_Witassek.pdf`   | Signed statement of independent work and AI use                                                                                                          |

## Execution

Run the following commands from the project directory containing `assignment2.py`, `data/` and `model/`. The scripts create two output directories at the same level as `data/` and `model/`: `results/` for the assignment runs and `extension/` for the comparison runs.

### Full-Batch Evaluation and Training

Train the network for 1,000 epochs at a learning rate of 0.005. This command measures accuracy before the first update and after training, and writes both measurements to `results/batch_accuracy.csv`.

```bash
python assignment2.py --train
```

### Mini-Batch and Stochastic Gradient Descent

Run both bonus configurations with batch sizes 64 and 1 for 1,000 epochs, each at a learning rate of 0.005:

```bash
python assignment2.py --train --minibatch
```

### Comparison Runs

Run the complete comparison from the project directory.

```bash
python assignment2.py --compare
```

The command trains all 16 combinations of training corpus (course or sonos), feature representation (unigrams or bigrams), minimum training count (2 or 3), and hidden activation (ReLU or sigmoid). Every configuration uses batches of up to 64 sentences and is evaluated on its training corpus and the same held-out sonos test set.

Each run is evaluated after 1,000 updates and again after 1,000 complete epochs. Training continues from the intermediate state until the epoch budget is reached. The command therefore produces 32 evaluated model states from 16 training runs, with all measurements written to `extension/accuracy.csv`. The full comparison may take several hours.

To run just the 1,000-update comparison, use:

```bash
python assignment2.py --compare --max-updates 1000
```

The complete comparison already includes the 1,000-update results. The `--max-updates` option also accepts other positive update limits.

To continue an interrupted full comparison, use:

```bash
python assignment2.py --compare --resume
```

The script skips a configuration when its accuracy table contains the initial training, final training and test measurements for both endpoints. A configuration with an incomplete endpoint starts again from its initial parameters.

### Notebooks and Figures

Open the assignment notebook from the project directory after generating the assignment csv files:

```bash
jupyter notebook activation_functions_witassek.ipynb
```

Open the comparison notebook from the project directory once `extension/accuracy.csv` has been generated. The notebook calculates the training cost of each evaluated endpoint and plots its training and test accuracies against their costs:

```bash
jupyter notebook model_comparison_witassek.ipynb
```

## Output Files

| File | Contents |
| --- | --- |
| `results/batch_accuracy.csv` | Initial training accuracy and final training accuracy when full-batch training is enabled |
| `results/batch_training_loss.csv` | Mean cross-entropy over all training sentences before each full-batch update |
| `results/minibatch_accuracy.csv` | One initial training accuracy and the final training accuracy for each assignment batch size |
| `results/minibatch_training_loss_64.csv` | Mean cross-entropy over the current mini-batch before each update |
| `results/minibatch_training_loss_1.csv` | Cross-entropy for the current training sentence before each stochastic update |
| `extension/accuracy.csv` | Initial training accuracy, training accuracy at the endpoint, and test accuracy at the endpoint, with the corresponding counts and input width |
| `results/batch_training_loss.png` | Notebook figure showing full-batch training loss |
| `results/minibatch_training_loss.png` | Notebook figure showing loss per update and mean recorded loss per epoch for mini-batch training and SGD |


Rerunning full-batch training replaces its accuracy and loss csv files. The mini-batch and SGD runs each replace the loss file for their batch size and update the shared `results/minibatch_accuracy.csv`, which keeps one initial training accuracy and the final accuracy for each completed batch size.

A complete `--compare` run writes 96 measurement rows, with three rows per endpoint. Rerunning a configuration replaces its measurements for the endpoints evaluated in that call in `extension/accuracy.csv` and retains the rows for other configurations and budgets.

## Model Configurations

### Assignment Runs

The network uses counts of whitespace-separated tokens, with tokens occurring once pooled under `<UNK>`. It has 150 ReLU hidden neurons and a softmax output over seven intents. Both weight matrices and bias vectors are initialized from a uniform distribution between -1 and 1 using seed 1.

Full-batch training averages the cross-entropy gradient across all 1,000 sentences for one update per epoch. Mini-batch training and SGD average over up to 64 sentences and one sentence per update, respectively. All three procedures use the supplied corpus for both training and accuracy evaluation.

The course dataset is sampled from the [June 2017 custom intent engines benchmark](https://github.com/sonos/nlu-benchmark/tree/master/2017-06-custom-intent-engines).

### Extension Runs

The assignment measures accuracy on the course sentences used for training. The extension adds a second training corpus and evaluates every fitted model on the same held-out sentences. The comparisons vary the input representation, the minimum training frequency, the hidden activation and the amount of training before evaluation.

<table>
  <thead>
    <tr valign="top">
      <th align="left">Dimension</th>
      <th align="left">First setting</th>
      <th align="left">Second setting</th>
      <th align="left">Comparison</th>
    </tr>
  </thead>
  <tbody>
    <tr valign="top">
      <td>Feature representation</td>
      <td><strong>Unigrams.</strong> Count individual words. Words in the same sentence share a column, which records their frequencies.</td>
      <td><strong>Bigrams.</strong> Count ordered pairs of adjacent words. Consecutive pairs overlap when they share a word.</td>
     <td>Compare individual word frequencies with frequencies of ordered pairs of adjacent words, which encode local word order.</td>
    </tr>
    <tr valign="top">
      <td>Training corpus</td>
      <td><strong>Course.</strong> Fit the model on the 1,000 assignment sentences.</td>
      <td><strong>Sonos.</strong> Fit the model on the 11,223 sentences in the sonos training split.</td>
      <td>Compare training on two collections with the same seven intents. </td>
    </tr>
    <tr valign="top">
      <td>Minimum training frequency</td>
      <td><strong>2 occurrences.</strong> Give a feature its own row if it occurs at least twice in training.</td>
      <td><strong>3 occurrences.</strong> Give a feature its own row if it occurs at least three times in training.</td>
      <td>Test whether pooling features that occur exactly twice reduces the input dimension while retaining accuracy on held-out sentences.</td>
    </tr>
    <tr valign="top">
      <td>Hidden activation</td>
      <td><strong>ReLU.</strong> Preserve positive pre-activations and map non-positive values to zero.</td>
      <td><strong>Sigmoid.</strong> Map pre-activations smoothly to values between zero and one.</td>
      <td>Compare how the hidden values used to compute intent scores and the derivatives used to update the hidden parameters affect classification.</td>
    </tr>
    <tr valign="top">
      <td>Training budget</td>
      <td><strong>1,000 updates.</strong> Evaluate after the same number of parameter updates on either corpus.</td>
      <td><strong>1,000 epochs.</strong> Evaluate after the same number of complete passes through either corpus.</td>
      <td>Compare two states of each training run. At equal epochs, the larger corpus provides more updates. At equal updates, training makes more passes through the smaller corpus.</td>
    </tr>
    <tr valign="top">
      <td>Evaluation data</td>
      <td><strong>Training sentences.</strong> Measure accuracy on the corpus used to fit the model.</td>
      <td><strong>Test sentences.</strong> Measure accuracy on the same 2,807 held-out sonos sentences for every model.</td>
      <td>Measure fit to the training corpus and generalization to held-out sentences at the same parameter state.</td>
    </tr>
  </tbody>
</table>

The four training settings yield 16 configurations. Evaluating each at two budgets yields 32 model states, each with a training and a test accuracy.

Before splitting the sonos data, the code removes duplicate normalized forms and excludes sonos sentences whose normalized text matches or begins with that of a course sentence with the same intent. A seeded split within each intent produces 11,223 training sentences and 2,807 test sentences. The combined sonos file draws on the June 2017 data and includes matching intents from the [December 2016 benchmark](https://github.com/sonos/nlu-benchmark/tree/master/2016-12-built-in-intents).

For each corpus, representation and threshold, the training sentences determine the feature rows used in both matrices. Features below the threshold and test features absent from training count towards the shared `<UNK>` row in the corresponding sentence column. If `<UNK>` has zero counts throughout training, its incoming weights to the hidden layer start at zero so test counts in that row have zero contribution. Matched ReLU and sigmoid runs use the same matrices, initial parameters and shuffled batch order.