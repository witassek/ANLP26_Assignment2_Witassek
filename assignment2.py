import argparse
import numpy as np

from utils import load_dataset, prepare_comparison_data
from model.model_utils import bag_of_words_matrix, labels_matrix
from helper import batch_train, minibatch_train
from model.ffnn import NeuralNetwork


DATA_PATH = './data/dataset.csv'


def main():
    parser = argparse.ArgumentParser(
        description='Train feedforward neural network'
    )

    parser.add_argument(
        '--minibatch', dest='minibatch',
        help='Train feedforward neural network with mini-batch gradient descent/SGD',
        action='store_true'
    )

    parser.add_argument(
        '--train', dest='train',
        help='Turn on this flag when you are ready to train the model with backpropagation.',
        action='store_true'
    )

    ############################ STUDENT SOLUTION ####################
    # select the comparison mode from the command line
    parser.add_argument("--compare", action="store_true", help="Train and evaluate the comparison configurations")
    # stop comparison training at a specified update count, when requested;
    # by default, evaluate after 1000 updates and continue to the end of 1000 epochs
    parser.add_argument("--max-updates", type=int, default=None)
    # allow a restarted comparison to reuse completed configurations
    parser.add_argument("--resume", action="store_true", help="Skip completed comparison runs")
    args = parser.parse_args()
    # a fixed update budget must allow at least one training batch
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive")

    # run all 16 combinations of two feature representations, two training corpora,
    # two absolute frequency thresholds and two hidden activations;
    # every combination uses batch size 64, the budget (1000 epochs or fixed update count)
    # and the same unseen sonos test sentences for generalization, yielding 32 configurations total
    if args.compare:
        print("Training FFNN on extended comparison configurations...")
        # course training corpus and sonos data for the comparison split
        # removal of overlapping sonos sentences before the train/test split
        datasets = prepare_comparison_data(DATA_PATH, "./data/sonos_intents_all.csv")
        # select the held-out sentences and their reference intents in order
        test_sentences, test_intents, _ = datasets["test"]
        # use up to 64 training sentence columns to compute the gradient for each parameter update
        batch_size = 64
        # run all eight configurations with individual words (unigrams) as features;
        # run the same eight configurations with only adjacent word pairs (bigrams)
        for representation in ("unigram", "bigram"):
            # for the current representation, train on each corpus separately;
            # keep the held-out test sentences fixed when changing the training corpus
            for training_source in ("course", "sonos"):
                # select the sentences and reference intents that will form the training columns;
                # use the selected source name to identify the run
                train_sentences, train_intents, classes = datasets[training_source]
                # mark the reference intent of each training sentence in its corresponding column;
                # reuse these labels for both thresholds and both activations of this training corpus
                Y_train = np.asarray(labels_matrix((train_intents, classes)))
                # use the same intent rows as Y_train and retain the order of the held-out sentences;
                # changing the feature vocabulary changes the rows of X, while the reference intents in Y stay the same
                Y_test = np.asarray(labels_matrix((test_intents, classes)))
                # for this representation and training corpus, build a vocabulary at each threshold;
                # min_count is the minimum total number of training occurrences needed for a separate feature row
                for min_count in (2, 3):
                    # count corpus occurrences of unigrams or bigrams to define the vocabulary rows;
                    # fill each training column with the counts for that sentence
                    X_train = np.asarray(bag_of_words_matrix(train_sentences, train_sentences, min_count, representation))
                    # use the same features in held-out test sentences;
                    # count each feature occurrence in the row assigned by the training vocabulary;
                    # if a feature was unseen in training or fell below the threshold,
                    # add its count to the shared UNK row in that test sentence column
                    X_test = np.asarray(bag_of_words_matrix(test_sentences, train_sentences, min_count, representation))
                    # for this representation, training corpus and threshold, train two fresh models;
                    # reuse the same four matrices so only the hidden activation changes between the runs
                    for activation in ("relu", "sigmoid"):
                        # use one input per feature row, 150 hidden neurons and one output per intent row;
                        # select ReLU or sigmoid for the hidden neurons;
                        # use the same initialization seed so both activations start with the same weights and biases
                        model = NeuralNetwork(
                            input_size=X_train.shape[0],
                            hidden_size=150,
                            num_classes=Y_train.shape[0],
                            activation=activation
                        )

                        # check each feature row in X_train for a nonzero count across training sentences;
                        # invert this selection to find the features with zero counts in every training column;
                        # set the corresponding W1 columns to zero across all hidden neurons;
                        # those weights receive no training gradient, so a test-only unknown count
                        # would otherwise contribute through unchanged random weights
                        model.W1[:, ~np.any(X_train, axis=1)] = 0.0

                        # one training run for the current corpus, representation, threshold and activation
                        # fixed update limit when supplied, otherwise evaluation at 1000 updates and 1000 epochs
                        # initial training accuracy and endpoint training/test accuracy in the shared comparison csv
                        minibatch_train(
                            X_train, Y_train, model, train_flag=True,
                            batch_size=batch_size, max_updates=args.max_updates,
                            comparison=(training_source, representation, activation, min_count, X_test, Y_test),
                            resume=args.resume
                        )
        # end the comparison runs before loading data for the assignment procedure below
        return

    sentences, intent, unique_intent = load_dataset(DATA_PATH)

    # convert the sentences into vocabulary counts;
    # each row represents a feature and each column represents a sentence
    X = np.asarray(bag_of_words_matrix(sentences, sentences))
    # encode each reference intent as a 1 in the corresponding intent row;
    # each column represents the same sentence as the corresponding column of X
    Y = np.asarray(labels_matrix((intent, unique_intent)))
    # use one input per vocabulary feature in X, 150 hidden neurons as specified
    # and one output per reference intent row in Y;
    # use the default seed for reproducible initial weights and biases
    model = NeuralNetwork(input_size=X.shape[0], hidden_size=150, num_classes=Y.shape[0])
    ##################################################################

    if not args.minibatch:
        print("Training FFNN using batch gradient descent...")
        batch_train(X, Y, model, train_flag=args.train)
    else:
        print("Training FFNN using mini-batch gradient descent...")
        minibatch_train(X, Y, model, train_flag=args.train, batch_size=64)
        if args.train:
            minibatch_train(X, Y, model, train_flag=True, batch_size=1)


if __name__ == "__main__":
    main()
