import argparse
import numpy as np

from utils import load_dataset
from model.model_utils import bag_of_words_matrix, labels_matrix
from model.ffnn import NeuralNetwork
from helper import batch_train, minibatch_train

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

    args = parser.parse_args()

    sentences, intent, unique_intent = load_dataset(DATA_PATH)

    ############################ STUDENT SOLUTION ####################
    # convert the sentences into vocabulary counts;
    # each row represents a feature and each column represents a sentence
    X = np.asarray(bag_of_words_matrix(sentences))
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
        minibatch_train(X, Y, model, train_flag=args.train)


if __name__ == "__main__":
    main()
