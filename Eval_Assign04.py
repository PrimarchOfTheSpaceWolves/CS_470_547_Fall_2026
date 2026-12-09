###############################################################################
# IMPORTS
###############################################################################

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix)
from General_Assign04 import *
import Assign04

###############################################################################
# CALCULATE METRICS
###############################################################################

def compute_metrics(ground, pred):
    all_labels = list(range(len(CLASS_NAMES)))
    merged_labels = [label for label in all_labels if label != SEGMENTED_INDEX]

    scores = {}
    scores["accuracy"] = accuracy_score(y_true=ground, y_pred=pred)
    scores["f1"] = f1_score(y_true=ground, y_pred=pred, labels=all_labels,
                            average="macro", zero_division=0)
    # Same, but band and segmented neutrophils count as ONE class
    scores["f1_merged"] = f1_score(y_true=merge_neutrophils(ground),
                                   y_pred=merge_neutrophils(pred),
                                   labels=merged_labels,
                                   average="macro", zero_division=0)
    return scores

###############################################################################
# GET PREDICTIONS FROM MODEL
###############################################################################

def get_predictions_and_ground(model, dataloader, device):
    # Set model to evaluation mode
    model.eval()
    # Create lists for ground and pred
    all_ground = []
    all_pred = []

    with torch.no_grad():
        for X, y in dataloader:
            # Append ground truth info
            all_ground.append(y)

            # Move data to device
            X, y = X.to(device), y.to(device)

            # Run prediction
            pred = model(X)

            # Get largest class prediction
            pred = pred.argmax(1)

            # Move to CPU
            pred = pred.cpu()

            # Append to list
            all_pred.append(pred)

    # Convert to single Tensor and then numpy
    all_ground = torch.concat(all_ground).numpy()
    all_pred = torch.concat(all_pred).numpy()

    return {"ground": all_ground, "pred": all_pred}

###############################################################################
# PRINTS RESULTS (to STDOUT or file)
###############################################################################
def print_results(approach_data, stream=sys.stdout):
    boundary = "****************************************"

    ###########################################################################
    # Names and descriptions
    ###########################################################################

    print(boundary, file=stream)
    print("APPROACHES: ", file=stream)
    print(boundary, file=stream)
    print("", file=stream)

    for approach_name in approach_data:
        print("*", approach_name, file=stream)
        print("\t", Assign04.get_approach_description(approach_name), file=stream)
        print("", file=stream)

        # Grab at least one model metric list
        model_metrics = approach_data[approach_name]["metrics"]

    ###########################################################################
    # Results
    ###########################################################################

    print(boundary, file=stream)
    print("RESULTS:", file=stream)
    print(boundary, file=stream)

    # Create header
    header = "APPROACH"
    for data_type in model_metrics:
        data_metrics = model_metrics[data_type]
        for key in data_metrics:
            header += "\t" + data_type + "_" + key
    table_data = header + "\n"

    # Add data
    for approach_name in approach_data:
        model_metrics = approach_data[approach_name]["metrics"]
        table_data += approach_name

        for data_type in model_metrics:
            data_metrics = model_metrics[data_type]
            for key in data_metrics:
                cell_string = "\t%.4f" % data_metrics[key]
                table_data += cell_string
        table_data += "\n"

    print(table_data, file=stream)
    print("(f1 = macro F1 over all 8 classes)", file=stream)
    print("(f1_merged = macro F1 with band and segmented neutrophils as ONE class)", file=stream)
    print("", file=stream)

    ###########################################################################
    # Confusion matrices
    ###########################################################################

    print(boundary, file=stream)
    print("TESTING CONFUSION MATRICES:", file=stream)
    print("(rows = true class, columns = predicted class)", file=stream)
    print(boundary, file=stream)
    for approach_name in approach_data:
        confusion = approach_data[approach_name]["confusion"]
        print("*", approach_name, file=stream)
        print("\t" + "\t".join(CLASS_CODES), file=stream)
        for i in range(len(CLASS_CODES)):
            row_string = CLASS_CODES[i]
            for j in range(len(CLASS_CODES)):
                row_string += "\t%d" % confusion[i][j]
            print(row_string, file=stream)
        print("", file=stream)

    ###########################################################################
    # Models
    ###########################################################################

    print(boundary, file=stream)
    print("MODEL ARCHITECTURES:", file=stream)
    print(boundary, file=stream)
    for approach_name in approach_data:
        model = approach_data[approach_name]["model"]
        print("*", approach_name, file=stream)
        print(model, file=stream)
        print("", file=stream)

###############################################################################
# MAIN
###############################################################################

def main():
    # Get names of all approaches
    all_names = Assign04.get_approach_names()

    # Which one?
    print("Approach names (-1 for all):")
    for i in range(len(all_names)):
        print(str(i) + ". " + all_names[i])
    choice = int(input("Enter choice: "))

    if choice < 0:
        chosen_approach_names = all_names
    else:
        chosen_approach_names = [all_names[choice]]

    approach_data = {}

    for approach_name in chosen_approach_names:
        print("EVALUATING APPROACH:", approach_name)
        approach_data[approach_name] = {}

        # Create only the testing data transform
        transform = Assign04.get_data_transform(approach_name, training=False)

        # Load blood cell data
        training_data = load_data("train", transform)
        val_data = load_data("val", transform)
        test_data = load_data("test", transform)

        # Create dataloaders
        batch_size = Assign04.get_batch_size(approach_name)
        train_dataloader = DataLoader(training_data, batch_size=batch_size)
        val_dataloader = DataLoader(val_data, batch_size=batch_size)
        test_dataloader = DataLoader(test_data, batch_size=batch_size)

        # Set number of classes
        class_cnt = len(CLASS_NAMES)

        # Create the model
        model = Assign04.create_model(approach_name, class_cnt)
        print("MODEL:", approach_name)
        print(model)

        # Move to GPU if possible
        device = get_device()
        print(f"Using {device} device")

        model = model.to(device)

        # Load up previous weights
        model_path = os.path.join(OUT_DIR, "model_" + approach_name + ".pth")
        model.load_state_dict(torch.load(model_path, map_location=torch.device(device)))
        print("Model loaded from:", model_path)
        approach_data[approach_name]["model"] = model

        # Evaluate
        train_eval_data = get_predictions_and_ground(model, train_dataloader, device)
        print("Data acquired from training...")
        val_eval_data = get_predictions_and_ground(model, val_dataloader, device)
        print("Data acquired from validation...")
        test_eval_data = get_predictions_and_ground(model, test_dataloader, device)
        print("Data acquired from testing...")

        # Get metric values
        model_metrics = {}
        model_metrics["TRAINING"] = compute_metrics(**train_eval_data)
        model_metrics["VALIDATION"] = compute_metrics(**val_eval_data)
        model_metrics["TESTING"] = compute_metrics(**test_eval_data)

        # Store model metrics
        approach_data[approach_name]["metrics"] = model_metrics

        # Store testing confusion matrix
        approach_data[approach_name]["confusion"] = confusion_matrix(
            y_true=test_eval_data["ground"], y_pred=test_eval_data["pred"],
            labels=list(range(class_cnt)))

    # Print and save metrics
    print_results(approach_data)
    if len(chosen_approach_names) == 1:
        result_filename = chosen_approach_names[0] + "_RESULTS.txt"
    else:
        result_filename = "ALL_RESULTS.txt"

    with open(os.path.join(OUT_DIR, result_filename), "w") as f:
        print_results(approach_data, stream=f)

if __name__ == "__main__":
    main()
