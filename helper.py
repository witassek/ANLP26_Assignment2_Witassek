from model.ffnn import compute_loss
from pathlib import Path
from copy import copy
from tqdm import tqdm
import numpy as np
import csv


def batch_train(X, Y, model, train_flag=False):
    ################################# STUDENT SOLUTION #############################
    # use sentence columns (X) and their reference intents (Y) to measure
    # correct intent classification by the network before and after training;
    # if training is enabled, use all sentences for one parameter update per epoch
    # and record mean cross-entropy to track the change in predictions

    # create the project results directory for the loss and accuracy of full-batch training
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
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
        # 1000 complete passes through the training columns, with one parameter update per pass
        epochs = 1000
        # learning rate applied to the mean gradient across all training sentences
        learning_rate = 0.005
        # number of sentence columns in the full training batch
        batch_size = X.shape[1]
        # divide each summed gradient by the sentence count and scale it by the learning rate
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
            # compute gradient arrays before changing parameters;
            # reuse the intent probabilities and hidden values computed for these sentence columns
            dW1, db1, dW2, db2 = model.backward(X, Y, probabilities=probabilities)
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

        # save one mean loss across all training sentences before each full-batch update
        with open(results_dir / "batch_training_loss.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            # each row pairs the number of completed updates with the mean loss at that point
            writer.writerow(["completed_updates", "mean_loss"])
            # the first loss was measured before any update;
            # each subsequent list index counts how many updates preceded a measurement
            for completed_updates, mean_loss in enumerate(loss_history):
                writer.writerow([completed_updates, mean_loss])

    # write the initial accuracy and the final accuracy after training ran
    with open(results_dir / "batch_accuracy.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        # each row pairs the measurement stage with the fraction of correct predictions
        writer.writerow(["stage", "accuracy"])
        # write the initial accuracy and, if training ran, the trained accuracy
        writer.writerows(accuracy_rows)
    ###############################################################################


def minibatch_train(X, Y, model, train_flag=False, batch_size=64,
                    max_updates=None, comparison=None, resume=False):
    ########################## STUDENT SOLUTION #############################
    # number of complete passes for an epoch run
    epochs = 1000
    # number of training sentence columns used in each complete pass
    sentence_count = X.shape[1]
    # one update per batch start (including final batch)
    batches_per_epoch = len(range(0, sentence_count, batch_size))
    # common stopping count for the epoch and update budgets
    total_updates = epochs * batches_per_epoch if max_updates is None else max_updates
    # evaluation schedule filled by the comparison branch only
    # empty schedule for assignment batches, with final evaluation after training
    evaluations = {}

    # comparison setup before training: schedule accuracy endpoints and load stored results
    if comparison is not None:
        # corpus, representation, activation, threshold and aligned test matrices
        training_source, representation, activation, min_count, X_test, Y_test = comparison
        # unit for complete passes or individual parameter updates
        budget_unit = "epochs" if max_updates is None else "updates"
        # count in the selected budget unit
        budget = epochs if max_updates is None else max_updates
        # final endpoint key in csv column order
        run_key = [batch_size, budget_unit, budget, training_source, representation, activation, min_count]
        # final endpoint at the last scheduled update
        evaluations[total_updates] = [run_key]
        # intermediate endpoint for the epoch run
        if max_updates is None:
            # reuse one set of predictions if both endpoints fall on update 1000
            evaluations.setdefault(1000, []).insert(0, [batch_size, "updates", 1000, *run_key[3:]])
        # progress label based on the configuration
        run_label = f"{training_source}/{representation}/{activation}/{min_count}"
        # comparison path for accuracy records
        accuracy_path = Path("extension") / "accuracy.csv"
        # feature rows of the training input matrix for notebook cost calculation
        input_rows = X.shape[0]
        # column order for configuration, measurement stage, accuracy, counts and input width
        header = ["batch_size", "budget_unit", "budget", "training_source", "representation", "activation",
                  "min_count", "stage", "accuracy", "accuracy_percent", "correct_count", "sentence_count",
                  "input_rows"]

        # stored rows for retaining other endpoints and checking resume
        saved_rows = []
        # pending write for added input counts in an existing table
        input_rows_added = False
        # load existing accuracy rows before selecting or replacing endpoints
        if accuracy_path.exists():
            # text stream for the shared comparison table
            with accuracy_path.open(newline="", encoding="utf-8") as file:
                # reader for the header and measurements in csv field order
                reader = csv.reader(file)
                # column names read separately from the measurements
                saved_header = next(reader, None)
                # stored measurement rows, excluding the header
                saved_rows = list(reader)
            # older comparison table ending at sentence_count
            # append an input_rows field to each stored measurement before filling known widths
            if saved_header == header[:-1]:
                # one empty final field per row, including rows for other vocabularies
                for row in saved_rows:
                    row.append("")
                # pending csv write for the added column, also when resume skips training
                input_rows_added = True
            # corpus, representation and threshold as the key for filling widths from the current X
            input_key = [training_source, representation, str(min_count)]
            # fill missing feature counts for rows using the same vocabulary
            for row in saved_rows:
                # same input settings and a missing feature count in the stored row
                if [row[3], row[4], row[6]] == input_key and row[-1] == "":
                    # number of feature rows shared across these activations and budgets
                    row[-1] = str(input_rows)
                    # flag for writing the updated feature count back to disk
                    input_rows_added = True

        # resume check before training: completion based on the saved accuracy rows
        # all required stages at every scheduled endpoint -> skip the configuration
        # any incomplete endpoint -> train the configuration from its initial parameters
        if resume and train_flag:
            # string keys matching the configuration fields in the saved csv
            endpoint_keys = [[str(value) for value in key] for keys in evaluations.values() for key in keys]
            # three required measurement stages in sorted order
            required_stages = ["initial_accuracy", "test_accuracy", "trained_accuracy"]
            # check each endpoint for one row per required stage
            for key in endpoint_keys:
                # stage field immediately after the matching configuration columns
                stages = [row[len(key)] for row in saved_rows if row[:len(key)] == key]
                # missing or repeated stage, for example after a run stopped after its intermediate export
                if sorted(stages) != required_stages:
                    # exit only the endpoint check and continue to model evaluation and training
                    break
            # all requested endpoints complete, with no break from the check
            else:
                # persist any new input counts even when training is skipped
                if input_rows_added:
                    # temporary path for the updated comparison table
                    temporary_path = accuracy_path.with_suffix(".tmp")
                    # stream for writing the new table before replacing the old one
                    with temporary_path.open("w", newline="", encoding="utf-8") as file:
                        # writer for the extended measurement rows
                        writer = csv.writer(file)
                        # current columns including the input width
                        writer.writerow(header)
                        # saved measurements with their updated feature counts
                        writer.writerows(saved_rows)
                    # replacement of the comparison table after the stream closes
                    temporary_path.replace(accuracy_path)
                # confirmation of a complete configuration without another training pass
                print(f"skip {run_label} ({batch_size}, {budget} {budget_unit})", flush=True)
                # end the call before another forward pass or parameter update
                return

        # end of comparison setup: reference intent per test column for later endpoint evaluation
        test_reference_intents = np.argmax(Y_test, axis=0)
    # assignment setup: paths for the shared accuracy table and the loss of this batch size
    else:
        # assignment path for the shared accuracy table
        accuracy_path = Path("results") / "minibatch_accuracy.csv"
        # separate loss file for the selected assignment batch size
        loss_path = accuracy_path.parent / f"minibatch_training_loss_{batch_size}.csv"
        # no configuration label in the assignment branch, with tqdm disabled for this branch below
        run_label = None

    # shared setup after branch selection: output directory and initial training accuracy
    # output directory for the selected run
    accuracy_path.parent.mkdir(exist_ok=True)
    # reference intent row per training sentence column
    reference_intents = np.argmax(Y, axis=0)
    # predicted intent row per training sentence column before the first update
    initial_intents = np.argmax(model.predict(X), axis=0)
    # count of matching predicted and reference intent rows
    initial_correct = np.count_nonzero(initial_intents == reference_intents)
    # fraction of correct initial predictions across the training sentences
    initial_accuracy = initial_correct / sentence_count
    # assignment-only preparation of the initial accuracy export
    if comparison is None:
        # initial accuracy message for the assignment
        print(f"Accuracy before training: {initial_accuracy:.2%}")
        # initial assignment row in csv field order
        accuracy_rows = [["initial_accuracy", "", initial_accuracy]]

    # shared training branch: batch updates for both modes, loss rows for the assignment,
    # training and test accuracy at scheduled endpoints for the comparison
    if train_flag:
        # step size applied to each mean batch gradient
        learning_rate = 0.005
        # separate model object for the current training run
        run_model = copy(model)
        # independent weights from vocabulary features to hidden neurons
        run_model.W1 = model.W1.copy()
        # independent bias column for the hidden neurons
        run_model.b1 = model.b1.copy()
        # independent weights from hidden activations to intent scores
        run_model.W2 = model.W2.copy()
        # independent bias column for the intent scores
        run_model.b2 = model.b2.copy()
        # fixed seed for the same sentence permutations across matched runs
        rng = np.random.default_rng(1)
        # update count before the first batch and first epoch index for loss rows
        completed_updates, epoch = 0, 1

        # shared progress context with one step per parameter update
        with tqdm(total=total_updates, desc=run_label, unit="update", disable=comparison is None) as progress:
            # loss stream opened only for an assignment run
            loss_file = loss_path.open("w", newline="", encoding="utf-8") if comparison is None else None
            # shared training loop with file closure on either exit
            try:
                # csv writer only when the assignment loss stream exists
                writer = csv.writer(loss_file) if loss_file is not None else None
                if writer is not None:
                    # columns for the epoch, pre-update position and mean batch loss
                    writer.writerow(["epoch", "completed_updates", "mean_batch_loss"])

                # same stopping count for full and partial passes
                while completed_updates < total_updates:
                    # shuffled column indices for the next grouping of training sentences
                    sentence_order = rng.permutation(sentence_count)
                    # one update per group of shuffled sentence columns
                    for start in range(0, sentence_count, batch_size):
                        # up to batch_size sentence indices from the current permutation
                        columns = sentence_order[start:start + batch_size]
                        # vocabulary count rows for the selected sentence columns
                        batch_X = X[:, columns]
                        # one-hot intent rows for the same sentence columns and order
                        batch_Y = Y[:, columns]
                        # intent probabilities per batch sentence from the current model
                        probabilities = run_model.forward(batch_X)
                        # before the update: assignment-only measurement from the current batch probabilities
                        # batch loss calculated and written only for assignment runs
                        if writer is not None:
                            # mean negative log probability of the reference intents
                            batch_loss = compute_loss(probabilities, batch_Y)
                            # loss row labeled with the update count before the batch update
                            writer.writerow([epoch, completed_updates, batch_loss])
                        # summed weight and bias gradients using the current forward pass
                        dW1, db1, dW2, db2 = run_model.backward(batch_X, batch_Y, probabilities=probabilities)
                        # step size divided by the actual sentence count to give the mean gradient
                        update_scale = learning_rate / len(columns)
                        # scaled gradient subtracted from the input-to-hidden weights
                        run_model.W1 -= update_scale * dW1
                        # scaled gradient subtracted from the hidden biases
                        run_model.b1 -= update_scale * db1
                        # scaled gradient subtracted from the hidden-to-output weights
                        run_model.W2 -= update_scale * dW2
                        # scaled gradient subtracted from the output biases
                        run_model.b2 -= update_scale * db2
                        # completed update counted after all four parameter arrays change
                        completed_updates += 1
                        # progress step for the completed parameter update
                        progress.update(1)

                        # after the update: comparison-only evaluation and export when a budget endpoint is reached
                        # ordinary batches in either mode continue without an accuracy export
                        # endpoint keys scheduled at the current update count
                        evaluation_keys = evaluations.get(completed_updates)
                        # evaluation of the current model only at a scheduled update
                        if evaluation_keys:
                            # predicted intent row per training sentence column
                            final_intents = np.argmax(run_model.predict(X), axis=0)
                            # predicted intent row per held-out test sentence column
                            test_predictions = np.argmax(run_model.predict(X_test), axis=0)
                            # number of correct predictions on the training columns
                            train_correct = np.count_nonzero(final_intents == reference_intents)
                            # number of correct predictions on the test columns
                            test_correct = np.count_nonzero(test_predictions == test_reference_intents)
                            # test sentence count for the test accuracy denominator
                            test_count = Y_test.shape[1]
                            # shared pre-update training baseline stored under each endpoint key;
                            # trained and test counts from the current model on their respective sentence columns
                            measurements = [("initial_accuracy", initial_correct, sentence_count),
                                            ("trained_accuracy", train_correct, sentence_count),
                                            ("test_accuracy", test_correct, test_count)]
                            # replace only the rows for the measured endpoint
                            for key in evaluation_keys:
                                # string fields in the same format as the stored configuration key
                                key_as_text = [str(value) for value in key]
                                # retain measurements belonging to other endpoints
                                saved_rows = [row for row in saved_rows if row[:len(key)] != key_as_text]
                                # one result row per accuracy stage at this endpoint
                                for stage, correct, total in measurements:
                                    # fraction of sentence columns with the correct prediction
                                    accuracy = correct / total
                                    # accuracy fraction, percentage, exact counts and input width
                                    saved_rows.append([*key_as_text, stage, accuracy, accuracy * 100,
                                                       correct, total, input_rows])
                            # temporary path for the complete replacement table
                            temporary_path = accuracy_path.with_suffix(".tmp")
                            # stream for the complete replacement table
                            with temporary_path.open("w", newline="", encoding="utf-8") as file:
                                # writer for retained and newly measured rows
                                accuracy_writer = csv.writer(file)
                                # column names before the measurement rows
                                accuracy_writer.writerow(header)
                                # all endpoints in the same column order
                                accuracy_writer.writerows(saved_rows)
                            # replacement of the accuracy table after the stream closes
                            temporary_path.replace(accuracy_path)
                            # status labels for the budgets measured at this update
                            measured_budgets = ", ".join(f"{key[2]} {key[1]}" for key in evaluation_keys)
                            # training and test percentages for the completed endpoints
                            tqdm.write(f"{measured_budgets} | train {train_correct / sentence_count:.2%} "
                                       f"| test {test_correct / test_count:.2%}")
                        # leave the batch loop at the final scheduled update
                        if completed_updates == total_updates:
                            break
                    # epoch label for the next pass through the training columns
                    epoch += 1
            finally:
                # close the assignment stream after completion or interruption
                if loss_file is not None:
                    loss_file.close()

        # after the batch loop: return from the comparison branch, or evaluate the final assignment model
        # comparison accuracies already written at the scheduled updates
        if comparison is not None:
            return

        # final intent prediction per assignment training sentence
        final_intents = np.argmax(run_model.predict(X), axis=0)
        # fraction of final predictions matching the training reference intents
        final_accuracy = np.mean(final_intents == reference_intents)
        # final accuracy for the selected assignment batch size
        print(f"Accuracy after training (batch size {batch_size}): {final_accuracy:.2%}")
        # final assignment accuracy row in the same format as the initial measurement
        accuracy_rows.append(["trained_accuracy", batch_size, final_accuracy])

    # final export after assignment evaluation or a comparison call without training
    # trained comparison runs already returned after writing their scheduled endpoints
    if comparison is not None:
        # string key for matching rows read from the csv
        key_as_text = [str(value) for value in run_key]
        # retention of stored rows belonging to other endpoints
        retained_rows = [row for row in saved_rows if row[:len(run_key)] != key_as_text]
        # initial comparison measurement with counts and input width
        rows_to_write = retained_rows + [[*key_as_text, "initial_accuracy", initial_accuracy,
                                          initial_accuracy * 100, initial_correct, sentence_count, input_rows]]
    else:
        # default assignment table with no retained measurements
        saved_rows = []
        # read the other batch size result when the current call performed training
        if accuracy_path.exists() and train_flag:
            # text stream for the assignment accuracy table
            with accuracy_path.open(newline="", encoding="utf-8") as file:
                # reader for the previous measurement rows
                reader = csv.reader(file)
                # skip the column names before loading the stored measurements
                next(reader, None)
                # previous assignment results in csv field order
                saved_rows = list(reader)
        # final accuracy rows for assignment batch sizes other than the current one
        retained_rows = [row for row in saved_rows if row[0] == "trained_accuracy" and row[1] != str(batch_size)]
        # one initial measurement followed by the retained and current trained measurements
        rows_to_write = accuracy_rows[:1] + retained_rows + accuracy_rows[1:]
        # assignment columns for the stage, batch size and accuracy
        header = ["stage", "batch_size", "accuracy"]

    # shared csv write after the export branch has selected its header and measurement rows
    # write the selected assignment or initial-only comparison table
    with accuracy_path.open("w", newline="", encoding="utf-8") as file:
        # writer for the assignment or initial-only comparison table
        writer = csv.writer(file)
        # column names before the measurement rows
        writer.writerow(header)
        # retained and current measurements in the same column order
        writer.writerows(rows_to_write)
    #########################################################################
