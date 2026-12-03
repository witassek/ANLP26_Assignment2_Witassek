import numpy as np
import numpy.typing as npt
from collections import Counter
from typing import Tuple, List, Set


def bag_of_words_matrix(sentences: List[str]) -> npt.ArrayLike:
    """
    Convert the dataset into V x M matrix.
    """
    ############################# STUDENT SOLUTION ##########################
    # list[list[str]] containing the whitespace-separated tokens of each sentence;
    # list position preserves the sentence order used for the columns of X and Y
    tokenized_sentences = [sentence.split() for sentence in sentences]
    # maps each word to its total number of occurrences across all sentences;
    # repeated tokens within one sentence also count towards the corpus frequency
    word_counts = Counter(word for tokens in tokenized_sentences for word in tokens)
    # use one shared feature for all words with fewer than two corpus occurrences
    unknown_token = "<UNK>"
    vocabulary = {word if count >= 2 else unknown_token for word, count in word_counts.items()}
    # sort feature keys to preserve the same row order across runs;
    # dict{str : int} maps each feature key to its row index in X
    words = sorted(vocabulary)
    word_to_index = {word: index for index, word in enumerate(words)}
    # X has one row per vocabulary entry and one column per input sentence;
    # initialize with entries as 0 before accumulating within-sentence counts
    X = np.zeros((len(words), len(sentences)), dtype=np.float64)
    # retrieve each sentences column index and token list in input order
    for column, tokens in enumerate(tokenized_sentences):
        for word in tokens:
            # apply the same corpus-frequency threshold used to build the vocabulary;
            # single words contribute to the shared unknown row
            feature = word if word_counts[word] >= 2 else unknown_token
            row = word_to_index[feature]
            # count every token occurrence in the current sentence
            X[row, column] += 1

    # return the V x M feature matrix used as input to the neural network;
    # V rows represent the shared vocabulary and M columns represent the input sentences;
    # each entry therefore counts token occurrences for their sentences column in the corresponding feature row
    return X
    #########################################################################


def labels_matrix(data: Tuple[List[str], Set[str]]) -> npt.ArrayLike:
    """
    Convert the dataset into K x M matrix.
    """
    ############################# STUDENT SOLUTION ##########################
    # data is a tuple of reference intent list and the set of distinct intents with
    # labels containing one reference intent per sentence in input order and
    # unique_labels containing the distinct intents represented by the rows of Y
    labels, unique_labels = data
    # sort intents to preserve the same row order across runs;
    # dict{str : int} maps each intent to its row index in Y
    classes = sorted(unique_labels)
    label_to_index = {label: index for index, label in enumerate(classes)}
    # Y has one row per intent and one column per input sentence;
    # initialize all entries as 0
    Y = np.zeros((len(classes), len(labels)), dtype=np.float64)
    # retrieve each sentences column index and reference intent in input order
    for column, label in enumerate(labels):
        # find the row corresponding to the sentences reference intent
        row = label_to_index[label]
        # set the entry for that intent to 1 while the other entries in the column remain 0;
        # this one-hot column is the training target for the same sentence column in X
        Y[row, column] = 1.0

    # return the K x M label matrix used as the training target for the neural network;
    # K rows represent the distinct intents and M columns represent the input sentences;
    # each entry indicates whether its rows intent is the reference intent of its columns sentence
    return Y
    #########################################################################


def softmax(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    Softmax function.
    """
    ############################# STUDENT SOLUTION ##########################
    # convert the networks output scores into a probability distribution over intents
    # for each sentence by exponentiating and normalizing that sentences scores;
    # z is a matrix with K intent rows and M sentence columns
    scores = np.asarray(z, dtype=np.float64)
    # find the highest intent score for each sentence column
    max_scores = np.max(scores, axis=0, keepdims=True)
    # subtract the highest score in each sentence column from every score in that column;
    # the highest shifted score is 0 and all other scores are at most 0,
    # so their exponentials cannot exceed 1 and therefore cannot overflow;
    # the shift scales all exponential weights in a column by the same factor,
    # which cancels when each weight is divided by the column sum
    shifted_scores = scores - max_scores
    # exponentiate each shifted score to obtain a positive weight
    exponentials = np.exp(shifted_scores)
    # sum the K intent weights within each sentence column;
    # all weights in a column share that column sum as their denominator
    denominators = np.sum(exponentials, axis=0, keepdims=True)
    # divide each intent weight by the sum of weights for the same sentence / column;
    # return a K x M matrix with the same intent rows and sentence columns as z;
    # each entry is the probability of its row intent for its column sentence
    return exponentials / denominators
    #########################################################################


def relu(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    Rectified Linear Unit function.
    """
    ############################# STUDENT SOLUTION ##########################
    # z contains the pre-activation values of the hidden layer with
    # rows representing hidden neurons and columns representing sentences;
    # compare each pre-activation value with 0 and keep the larger value;
    # positive values retain their magnitude and negative values become 0;
    # return an array with the same shape as the input z, where each entry is now
    # the activation per hidden neuron and sentence
    return np.maximum(0, z).astype(np.float64)
    #########################################################################


def relu_prime(z: npt.ArrayLike) -> npt.ArrayLike:
    """
    First derivative of ReLU function.
    """
    ############################# STUDENT SOLUTION ##########################
    # z contains the pre-activation values of the hidden layer with
    # rows representing hidden neurons and columns representing sentences;
    # compare each pre-activation value with 0;
    # convert the comparison to 1 for positive values and 0 for zero or negative values;
    # return an array with the same shape as the input z, where each entry is now
    # the ReLU derivative per hidden neuron and sentence;
    # during backpropagation, multiply the loss gradient with respect to the activation
    # by this derivative to obtain the loss gradient with respect to the pre-activation;
    # 1 -> keep the gradient unchanged because a small change in a positive
    # pre-activation changes the activation by the same amount;
    # 0 -> set the gradient to zero because a small change within the negative range
    # leaves the activation unchanged, so the loss does not change through that activation;
    # at a pre-activation of exactly 0, use zero as specified in the assignment
    return (np.asarray(z) > 0).astype(np.float64)
    #########################################################################
