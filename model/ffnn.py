import numpy as np
import numpy.typing as npt

from model.model_utils import softmax, relu, relu_prime, sigmoid, sigmoid_prime
from typing import Tuple, cast


class NeuralNetwork(object):
    def __init__(
        self, 
        input_size: int,
        hidden_size: int, 
        num_classes: int,
        seed: int = 1,
        activation: str = "relu"
    ):
        """
        Initialize neural network's weights and biases.
        """
        ############################# STUDENT SOLUTION ####################
        # input_size is the number of vocabulary features V represented by the rows of X;
        # num_classes is the number of intents K represented by the rows of Y;
        # hidden_size is the number of hidden neurons H;
        # determine fixed seed for reproducible initial weights and biases
        rng = np.random.default_rng(seed)

        # initialize one weight matrix and one bias vector for each of the two transitions:
        # vocabulary features -> hidden neurons -> intent scores;
        # draw a separate initial value (1, -1) for each connection weight and each bias

        # store the selected hidden activation and its matching derivative;
        # forward uses the activation and backward uses the derivative of that same function
        self.activation, self.activation_prime = {"relu": (relu, relu_prime),
                                                  "sigmoid": (sigmoid, sigmoid_prime)}[activation]

        # W1 has one row per hidden neuron and one column per vocabulary feature;
        # each entry is the weight used in the forward pass to scale
        # the corresponding feature count when computing the neuron pre-activation
        self.W1 = rng.uniform(-1.0, 1.0, size=(hidden_size, input_size))
        # b1 stores one bias per hidden neuron in a single column;
        # in the forward pass, it shifts the pre-activation of that neuron
        # by the same amount for every sentence
        self.b1 = rng.uniform(-1.0, 1.0, size=(hidden_size, 1))

        # W2 has one row per intent and one column per hidden neuron;
        # each entry is the weight used in the forward pass to scale
        # the corresponding hidden activation when computing the intent score
        self.W2 = rng.uniform(-1.0, 1.0, size=(num_classes, hidden_size))
        # b2 stores one bias per intent in a single column;
        # in the forward pass, it shifts the score of that intent
        # by the same amount for every sentence
        self.b2 = rng.uniform(-1.0, 1.0, size=(num_classes, 1))
        ###################################################################

    def forward(self, X: npt.ArrayLike) -> npt.ArrayLike:
        """
        Forward pass with X as input matrix, returning the model prediction
        Y_hat.
        """
        ######################### STUDENT SOLUTION ########################
        # X has vocabulary features as rows and sentences as columns;
        # each entry counts occurrences of its row feature per column / sentence

        # multiply each row of W1 by each sentence / column of X and sum the products;
        # each sum combines the weighted feature counts for one hidden neuron and sentence;
        # add the same b1 bias per neuron across all sentence columns to obtain
        # the H x M matrix of hidden pre-activations
        self.z1 = self.W1 @ X + self.b1

        # apply the selected hidden activation to each pre-activation in z1 to obtain the corresponding activations;
        # store the result in a1 at the same neuron and sentence position;
        # retain both arrays for backpropagation
        self.a1 = self.activation(self.z1)

        # multiply each row of W2 by each sentence column of a1 and sum the products;
        # each sum combines the weighted hidden activations for one intent and sentence;
        # add the same b2 bias per intent across all sentence columns to obtain
        # the K x M matrix of intent scores
        z2 = self.W2 @ self.a1 + self.b2

        # normalize the intent scores within each sentence column using softmax;
        # return the K x M prediction matrix with the same intent rows and sentence columns as Y;
        # each entry gives the predicted probability for that intent and sentence
        return softmax(z2)
        #####################################################################

    def predict(self, X: npt.ArrayLike) -> npt.ArrayLike:
        """
        Create a prediction matrix with `self.forward()`
        """
        ########################### STUDENT SOLUTION ###########################
        # use the vocabulary counts in X to compute intent probabilities through the hidden and output layers;
        # each sentence column contains one probability per intent / row
        probabilities = np.asarray(self.forward(X))
        # select one intent per sentence by finding the row index of the highest probability in each sentence column
        predicted_rows = np.argmax(probabilities, axis=0)
        # one column of intent row indices for comparison against all sentence predictions
        intent_rows = np.arange(probabilities.shape[0]).reshape(-1, 1)
        # broadcast the row indices against the selected intent per sentence;
        # convert each match to 1 and every other entry to 0
        predictions = (intent_rows == predicted_rows).astype(np.float64)
        # one-hot prediction matrix in the same intent and sentence order as Y;
        # prediction column -> 1 (selected / predicted intent), Y column -> 1 reference intent
        return predictions
        ######################################################################

    def backward(
        self, 
        X: npt.ArrayLike, 
        Y: npt.ArrayLike,
        probabilities: npt.ArrayLike | None = None
    ) -> Tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]:
        """
        Backpropagation algorithm.
        """
        ########################## STUDENT SOLUTION ###########################
        # calculate total cross-entropy loss gradient over the sentences in X for each weight and bias;
        # run forward pass: X -> hidden layer -> intent output;
        # W1, b1: vocabulary counts -> hidden pre-activation z1;
        # ReLU (keeps positive values, else 0): z1 -> a1;
        # sigmoid (maps negative values below 0.5, zero to 0.5 and positive values above 0.5): z1 -> a1;
        # W2, b2: a1 -> intent scores (with: softmax(scores) -> probabilities)
        X = np.asarray(X)

        # compute the intent probabilities if the caller has not already run forward on this batch;
        # when supplied, probabilities and the stored z1 and a1 must come from the same
        # forward pass on X with the current weights and biases
        if probabilities is None:
            probabilities = self.forward(X)
        probabilities = np.asarray(probabilities)
        hidden_activations = np.asarray(self.a1)

        # cross-entropy penalizes low probability for the reference intent;
        # softmax makes that probability depend on all intent scores for the sentence;
        # differentiating the loss with respect to each score gives its probability minus its one-hot target value in Y;
        # reference intent -> probability - 1 -> gradient <= 0;
        # other intents -> probability - 0 -> gradient >= 0
        output_gradients = probabilities - np.asarray(Y)

        # transpose W2 so each row contains the outgoing weights a hidden neuron;
        # for each sentence / column multiply each intent score gradient by the weight
        # connecting the hidden neuron to that intent and sum the products over intents;
        # gives the loss gradient for one hidden neuron activation (row) in one sentence (column)
        activation_gradients = self.W2.T @ output_gradients

        # multiply each gradient with respect to activation a1 by the function derivative
        # at the corresponding pre-activation z1;
        # this gives the gradient with respect to z1 for the same neuron and sentence;
        # ReLU derivative of 1 -> keep the gradient unchanged;
        # ReLU derivative of 0 -> set the gradient to 0
        # sigmoid derivative of a1 * (1 - a1) -> scale the gradient by the local slope;
        # as a1 approaches either 0 or 1, one factor in this product approaches 0,
        # so a progressively smaller fraction of the gradient is passed on
        hidden_gradients = activation_gradients * np.asarray(self.activation_prime(self.z1))

        # W2 stores the weights connecting hidden neurons to intent scores;
        # each row corresponds to an intent, each column to a hidden neuron;
        # changing one weight changes its intent score in proportion to the
        # activation of the connected hidden neuron for that sentence;
        # multiply the score gradient by that activation for each sentence;
        # sum these contributions to obtain one loss gradient per weight in W2
        dW2 = output_gradients @ hidden_activations.T
        # each b2 bias is added to the same intent score in every sentence;
        # sum the score gradients across sentence columns to obtain one gradient per bias;
        # keep a single column so each gradient is in the same intent row as its bias in b2
        db2 = np.sum(output_gradients, axis=1, keepdims=True)

        # W1 stores the weights connecting vocabulary features to hidden neurons;
        # each row corresponds to a hidden neuron, each column to a vocabulary feature;
        # changing one weight changes its hidden pre-activation in proportion to the
        # count of the connected feature for that sentence;
        # multiply the pre-activation gradient by that feature count for each sentence;
        # sum these contributions to obtain one loss gradient per weight in W1
        dW1 = hidden_gradients @ X.T
        # each b1 bias is added to the same hidden neuron pre-activation in every sentence;
        # sum the pre-activation gradients across sentence columns to obtain one gradient per bias;
        # keep a single column so each gradient is in the same neuron row as its bias in b1
        db1 = np.sum(hidden_gradients, axis=1, keepdims=True)

        # return one gradient array per parameter in the order W1, b1, W2, b2;
        # the training loop divides these sums by the batch size to obtain
        # the mean gradients used for the parameter update
        return cast((Tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]), (dW1, db1, dW2, db2))
        #######################################################################


def compute_loss(pred: npt.ArrayLike, truth: npt.ArrayLike) -> float:
    """
    Compute the cross entropy loss.
    """
    ########################## STUDENT SOLUTION ###########################
    # measure how much probability the network assigns to the reference intents;
    # combine the individual sentence losses into one mean loss to track during training

    # pred is probability matrix returned by forward(X) with one probability per intent row for each sentence column;
    # truth is the one-hit reference matrix Y, with 1 in the reference intent row for each sentence column (,else 0)
    probabilities = np.asarray(pred, dtype=np.float64)
    targets = np.asarray(truth)
    # select corresponding intent row and sentence column in pred (foward prob) through the reference matrix
    # to obtain the probability of the reference per sentence
    reference_probabilities = probabilities[targets == 1]
    # keep logs finite / represented for softmax = 0, by rounding to small values up to the smallest possible value
    reference_probabilities = np.maximum(reference_probabilities, np.finfo(np.float64).tiny)
    # take the negative logarithm of each reference probability to obtain the loss per sentence;
    # probability of 1 -> loss of 0
    sentence_losses = -np.log(reference_probabilities)

    # average the array / vector of losses per sentence
    # return the mean loss
    return float(cast(float, np.mean(sentence_losses)))
    #######################################################################
