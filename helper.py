from model.ffnn import compute_loss
import numpy as np
import csv
from copy import copy


def batch_train(X, Y, model, train_flag=False):
    ################################# STUDENT SOLUTION #############################
    # use sentence columns (X) and their reference intents (Y) to measure
    # correct intent classification by the network before and after training;
    # if training is enabled, use all sentences for one parameter update per epoch
    # and record mean cross-entropy to track the change in predictions

    # extract reference intents through their row index one-hot indication per sentence column
    reference_intents = np.argmax(Y, axis=0)
    # extract predicted intents through row index one-hot indication per prediction column
    initial_intents = np.argmax(model.predict(X), axis=0)
    # compare both intent indices per sentence in input order;
    # mean of matches gives the fraction of correctly classified sentences
    initial_accuracy = np.mean(initial_intents == reference_intents)
    print(f"Accuracy before training: {initial_accuracy:.2%}")
    # record the accuracy and state
    accuracy_rows = [("initial_accuracy", initial_accuracy)]

    # run the parameter updates when training is enabled
    if train_flag:
        # run 1000 epochs over all sentences per parameter update
        epochs = 1000
        # set learning rate (parameter range on mean gradient)
        learning_rate = 0.005
        # count sentence columns in X to obtain the number of examples per batch
        batch_size = X.shape[1]
        # backward returns a gradient sum per parameter;
        # scaling the sum by learning_rate / batch_size applies the learning rate to its mean
        update_scale = learning_rate / batch_size
        # collect one mean cross-entropy loss per epoch
        loss_history = []
        # measure the loss and update the parameters once per epoch
        for _ in range(epochs):
            # compute one probability per intent and sentence using the current parameters
            probabilities = model.forward(X)
            # use the reference intent in each column of Y to obtain the loss for that sentence;
            # store the mean across sentences before updating the parameters
            loss_history.append(compute_loss(probabilities, Y))
            # sum the contributions of all sentences to each weight and bias gradient;
            # compute gradient arrays before changing parameters
            dW1, db1, dW2, db2 = model.backward(X, Y)
            # subtract each scaled gradient from its parameter;
            # W1 connects vocabulary features to hidden neurons
            model.W1 -= update_scale * dW1
            # b1 shifts one hidden pre-activation per neuron
            model.b1 -= update_scale * db1
            # W2 connects hidden activations to intent scores
            model.W2 -= update_scale * dW2
            # b2 shifts one score per intent
            model.b2 -= update_scale * db2
        # extract predicted intents per prediction column
        final_intents = np.argmax(model.predict(X), axis=0)
        # compare both intent indices per sentence in input order;
        # mean of matches gives the fraction of correctly classified sentences after training
        final_accuracy = np.mean(final_intents == reference_intents)
        print(f"Accuracy after training: {final_accuracy:.2%}")
        # record the trained accuracy and state
        accuracy_rows.append(("trained_accuracy", final_accuracy))

        # save loss measurements to csv
        with open("batch_training_loss.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            # each row pairs the number of completed updates with the mean loss at that point
            writer.writerow(["completed_updates", "mean_loss"])
            # the first loss was measured before any update;
            # each subsequent list index counts how many updates preceded a measurement
            for completed_updates, mean_loss in enumerate(loss_history):
                writer.writerow([completed_updates, mean_loss])

    with open("batch_accuracy.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # each row pairs the measurement stage with the fraction of correct predictions
        writer.writerow(["stage", "accuracy"])
        # write the initial accuracy and, if training ran, the trained accuracy
        writer.writerows(accuracy_rows)
    ###############################################################################


def minibatch_train(X, Y, model, train_flag=False):
    ########################## STUDENT SOLUTION #############################
    # use sentence columns (X) and their reference intents (Y) to measure
    # correct intent classification by the network before and after training;
    # if training is enabled, compare batch sizes 64 and 1 from the same
    # initial parameters and record mean cross-entropy before each batch update

    # extract reference intents through their row index one-hot indication per sentence column
    reference_intents = np.argmax(Y, axis=0)
    # extract predicted intents through row index one-hot indication per prediction column
    initial_intents = np.argmax(model.predict(X), axis=0)
    # compare both intent indices per sentence in input order;
    # mean of matches gives the fraction of correctly classified sentences
    initial_accuracy = np.mean(initial_intents == reference_intents)
    print(f"Accuracy before training: {initial_accuracy:.2%}")
    # record the accuracy and state shared by both runs
    accuracy_rows = [("initial_accuracy", "", initial_accuracy)]

    # run the parameter updates when training is enabled
    if train_flag:
        # run 1000 epochs over all sentences for each batch size
        epochs = 1000
        # set the factor that scales the mean gradient in each parameter update
        learning_rate = 0.005
        # count sentence columns in X to obtain the number of examples per epoch
        sentence_count = X.shape[1]
        # use 64 sentences per mini-batch update and 1 sentence per stochastic gradient descent update
        for batch_size in (64, 1):
            # copy the model and give this run its own four parameter arrays;
            # both runs start with the same values and update their own arrays
            run_model = copy(model)
            run_model.W1 = model.W1.copy()
            run_model.b1 = model.b1.copy()
            run_model.W2 = model.W2.copy()
            run_model.b2 = model.b2.copy()
            # use the same seed to produce the same sentence order per epoch in both runs
            rng = np.random.default_rng(1)
            # count the updates completed before each loss measurement
            completed_updates = 0

            # save loss measurements to a separate CSV for each batch size
            with open(f"minibatch_training_loss_{batch_size}.csv", "w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                # each row pairs the epoch and completed update count with the mean batch loss
                writer.writerow(["epoch", "completed_updates", "mean_batch_loss"])
                # traverse all sentences once per epoch in random order
                for epoch in range(1, epochs + 1):
                    # shuffle sentence column indices before dividing them into batches
                    sentence_order = rng.permutation(sentence_count)
                    # measure the loss and update the parameters once per batch
                    for start in range(0, sentence_count, batch_size):
                        # select the next group of sentence columns
                        columns = sentence_order[start:start + batch_size]
                        # take the vocabulary counts for the selected sentences
                        batch_X = X[:, columns]
                        # take the reference intents for the same sentences in the same order
                        batch_Y = Y[:, columns]
                        # compute one probability per intent and sentence using the current parameters
                        probabilities = run_model.forward(batch_X)
                        # use the reference intent to obtain the sentence loss;
                        # average these losses over the current batch before updating the parameters
                        batch_loss = compute_loss(probabilities, batch_Y)
                        # record the loss against the number of updates already completed
                        writer.writerow([epoch, completed_updates, batch_loss])
                        # sum the contributions of the batch sentences to each weight and bias gradient;
                        # compute gradient arrays before changing parameters
                        dW1, db1, dW2, db2 = run_model.backward(batch_X, batch_Y)
                        # scale each gradient sum by the learning rate divided by the sentence count per batch
                        update_scale = learning_rate / len(columns)
                        # subtract each scaled gradient from its parameter;
                        # W1 connects vocabulary features to hidden neurons
                        run_model.W1 -= update_scale * dW1
                        # b1 shifts one hidden pre-activation per neuron
                        run_model.b1 -= update_scale * db1
                        # W2 connects hidden activations to intent scores
                        run_model.W2 -= update_scale * dW2
                        # b2 shifts one score per intent
                        run_model.b2 -= update_scale * db2
                        # count one completed update after updating all parameter arrays
                        completed_updates += 1

            # extract predicted intents through row index one-hot indication per prediction column
            final_intents = np.argmax(run_model.predict(X), axis=0)
            # compare both intent indices per sentence in input order;
            # mean of matches gives the fraction of correctly classified sentences after training
            final_accuracy = np.mean(final_intents == reference_intents)
            print(f"Accuracy after training (batch size {batch_size}): {final_accuracy:.2%}")
            # record the trained accuracy and state for this batch size
            accuracy_rows.append(("trained_accuracy", batch_size, final_accuracy))

    with open("minibatch_accuracy.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # each row pairs the measurement stage and batch size with the fraction of correct predictions
        writer.writerow(["stage", "batch_size", "accuracy"])
        # write the initial accuracy and, if training ran, the trained accuracy for each batch size
        writer.writerows(accuracy_rows)
    #########################################################################
