import csv
import random
import re
import unicodedata
from typing import Tuple, List, Set


def load_dataset(filename: str, encoding: str = "latin1") -> Tuple[List[str], List[str], Set[str]]:
    intent = []
    unique_intent = []
    sentences = []
    with open(filename, "r", encoding=encoding) as f:
        data = csv.reader(f, delimiter=",")
        for row in data:
            sentences.append(row[0])
            intent.append(row[1])
    unique_intent = set(intent)
    return sentences, intent, unique_intent


def prepare_comparison_data(course_path, sonos_path, seed=1):
    # prepare course and sonos training sets and one test set shared by both;
    # keep all course sentences for course training;
    # exclude sonos sentences that match course sentences before splitting
    # the remaining sonos rows into training and test data

    # load course sentences, their reference intents and the set of intents
    course = load_dataset(course_path, encoding="utf-8")
    course_sentences, course_intents, classes = course
    # load sonos sentences and their reference intents in matching order, intent set is assumed identical
    sonos_sentences, sonos_intents, _ = load_dataset(sonos_path, encoding="utf-8")

    # build one comparison key per sentence in each dataset;
    # each key stays at the same list position as its original sentence
    match_keys = {}
    # process each dataset with its source name and the corresponding list of original sentences
    for source, sentences in (("course", course_sentences), ("sonos", sonos_sentences)):
        # collect the comparison keys of the current dataset in sentence order
        keys = []
        for sentence in sentences:
            # separate string for overlap matching, with the original sentence retained for training
            match_text = sentence
            # course-only repair of known misread character pairs in the matching string
            if source == "course":
                # restore the lead character before a character representing a continuation byte
                repaired = re.sub(r"[ãå](?=[\x80-\xbf])", lambda match: match.group().upper(), match_text)
                # decode the repaired bytes only when a matching pair was changed
                if repaired != match_text:
                    # recover the byte sequence from latin-1 and decode it as utf-8
                    match_text = repaired.encode("latin1").decode("utf-8")
            # split accented letters into base letters and combining marks and make capitalization irrelevant
            normalized = unicodedata.normalize("NFKD", match_text).casefold()
            # keep letters and digits in original order;
            # discard the separated accent marks, punctuation and whitespace
            key = "".join(character for character in normalized if character.isalnum())
            # append the comparison string derived from this sentence;
            # later use its position to recover the corresponding sentence and intent
            keys.append(key)
        # store the completed list under course / sonos for the subsequent comparison
        match_keys[source] = keys

    # create one set per reference intent to collect distinct course comparison keys
    course_keys = {label: set() for label in classes}
    # pair each course comparison key with the reference intent at the same list position
    for key, label in zip(match_keys["course"], course_intents):
        # omit empty comparison keys
        if key:
            course_keys[label].add(key)
    # collect distinct keys in sets and convert each completed set to a tuple for startswith;
    # many course sentences are shortened versions of sonos sentences;
    # a course key can therefore match the entire sonos key or only its beginning
    prefixes = {label: tuple(keys) for label, keys in course_keys.items()}
    # create one list per intent for the sonos rows eligible for training or test;
    # each row will contain an original sentence and its reference intent
    rows_by_intent = {label: [] for label in classes}
    # record the comparison keys of accepted rows across all intents to retain each form once
    seen_keys = set()
    # read each sonos sentence together with its reference intent and comparison key;
    # decide whether the original sentence can enter the pool used for the split
    for sentence, label, key in zip(sonos_sentences, sonos_intents, match_keys["sonos"]):
        # require a comparison key with at least one letter or digit;
        # skip forms already retained in the sonos pool;
        # exclude any sonos key that starts with a course key for the same intent
        if key and key not in seen_keys and not key.startswith(prefixes[label]):
            # store the original sentence with its intent for later matrix creation
            rows_by_intent[label].append((sentence, label))
            # record its key
            seen_keys.add(key)

    # use a fixed seed and process intents in sorted order;
    # this reproduces the sentence assignment fox fixed input files
    rng = random.Random(seed)
    # collect the original sentence and intent pairs assigned to each split across all intents
    train_rows, test_rows = [], []
    # split each intent separately so the test set receives about one fifth of every intent
    for label in sorted(classes):
        # shuffle the retained rows within this intent before assigning them to a split
        rows = rows_by_intent[label]
        rng.shuffle(rows)
        # calculate how many rows of this intent belong in the shared test set
        test_count = round(0.20 * len(rows))
        # add the first test_count shuffled rows of this intent to the shared test set
        test_rows.extend(rows[:test_count])
        # add the remaining shuffled rows of the same intent to the sonos training set
        train_rows.extend(rows[test_count:])

    # unpack the sonos training rows into a tuple of original sentences and their reference intents;
    # the sentence and intent at each position will form corresponding columns in the training matrices
    train_sentences, train_intents = zip(*train_rows)
    # unpack the shared test rows in the same form;
    # each test sentence keeps its reference intent at the same position for evaluation
    test_sentences, test_intents = zip(*test_rows)
    # return all three datasets in loader format;
    # course and sonos supply the alternative training data;
    # test supplies the same evaluation sentences for every comparison / run
    return {"course": course, "sonos": (list(train_sentences), list(train_intents), classes),
            "test": (list(test_sentences), list(test_intents), classes)}
