import numpy as np
import numpy.typing as npt
from collections import Counter
from typing import Tuple, List, Set


def bag_of_words_matrix(sentences: List[str], vocabulary_sentences: List[str],
                        min_count: int = 2, representation: str = "unigram") -> npt.ArrayLike:
    """
    Convert the dataset into V x M matrix.
    """
    ############################# STUDENT SOLUTION ##########################
    # tokens of the input sentences in the order of the columns of X
    tokenized_sentences = [sentence.split() for sentence in sentences]
    # tokens of the training sentences used to define the vocabulary rows
    vocabulary_tokens = [sentence.split() for sentence in vocabulary_sentences]
    # use ordered adjacent token pairs as features for the bigram representation
    if representation == "bigram":
        # bigram occurrences for the input sentence columns
        tokenized_sentences = [[f"{left} {right}" for left, right in zip(tokens, tokens[1:])]
                               for tokens in tokenized_sentences]
        # bigram occurrences in the training sentences used for the vocabulary
        vocabulary_tokens = [[f"{left} {right}" for left, right in zip(tokens, tokens[1:])]
                             for tokens in vocabulary_tokens]
    # total training occurrences per unigram or bigram, including repetition within a sentence
    word_counts = Counter(word for tokens in vocabulary_tokens for word in tokens)
    # shared vocabulary entry for features below the training count threshold
    unknown_token = "<UNK>"
    vocabulary = {word if count >= min_count else unknown_token for word, count in word_counts.items()}
    # reserve the shared row for unseen input features
    vocabulary.add(unknown_token)
    # sorted vocabulary for consistent feature row order across matrices
    words = sorted(vocabulary)
    # feature to row lookup for writing counts into X
    word_to_index = {word: index for index, word in enumerate(words)}
    # X has one row per vocabulary entry and one column per input sentence;
    # initialize with entries as 0 before accumulating within-sentence counts
    X = np.zeros((len(words), len(sentences)), dtype=np.float64)
    # sentence column paired with its unigram or bigram occurrences
    for column, tokens in enumerate(tokenized_sentences):
        # one increment per feature occurrence in the current sentence
        for word in tokens:
            # use the training count to select the feature row or the shared <UNK> row;
            # unseen features have a training count of zero
            feature = word if word_counts.get(word, 0) >= min_count else unknown_token
            # row index of the selected feature in the shared vocabulary
            row = word_to_index[feature]
            # add one occurrence to the selected feature row and sentence column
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


def sigmoid(z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Sigmoid function.
    """
    ############################# STUDENT SOLUTION ##########################
    # z contains the pre-activation values of the hidden layer with
    # rows representing hidden neurons and columns representing sentences;
    # convert the values to a float array for elementwise computation
    scores = np.asarray(z, dtype=np.float64)
    # take the exponential of the negative magnitude of each pre-activation;
    # this gives exp(-z) for non-negative values and exp(z) for negative values;
    # both exponents are at most zero, so their exponentials cannot overflow
    exponentials = np.exp(-np.abs(scores))
    # transform each pre-activation into an activation between 0 and 1;
    # use 1 / (1 + exp(-z)) for non-negative values and the equivalent
    # exp(z) / (1 + exp(z)) for negative values;
    # negative inputs give activations below 0.5, zero gives 0.5
    # and positive inputs give activations above 0.5
    activations = np.where(scores >= 0, 1 / (1 + exponentials), exponentials / (1 + exponentials))
    # return an array with the same shape as z, where each entry is now
    # the sigmoid activation per hidden neuron and sentence
    return np.asarray(activations, dtype=np.float64)
    #########################################################################


def sigmoid_prime(z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    First derivative of sigmoid function.
    """
    ############################# STUDENT SOLUTION ##########################
    # z contains the pre-activation values of the hidden layer with
    # rows representing hidden neurons and columns representing sentences;
    # compute the activation a at each pre-activation z
    activations = sigmoid(z)
    # compute the sigmoid derivative as a * (1 - a) at each position;
    # during backpropagation, multiply the loss gradient with respect to the activation
    # by this derivative to obtain the loss gradient with respect to the pre-activation;
    # at z = 0, the activation is 0.5 and the derivative is 0.25;
    # for strongly negative or positive z, the activation approaches 0 or 1 and the slope becomes small;
    # a small change in pre-activation then has little effect on activation, so the gradient is reduced;
    # return an array with the same shape as z, with one derivative per neuron and sentence
    return np.asarray(activations * (1 - activations), dtype=np.float64)
    #########################################################################
