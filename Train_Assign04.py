###############################################################################
# IMPORTS
###############################################################################

import os
import time
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from General_Assign04 import *
import Assign04

###############################################################################
# SAVE A PREVIEW OF WHAT THE NETWORK ACTUALLY SEES
# (One batch of training images AFTER the training data transform)
###############################################################################

def save_preview(dataloader, preview_path, max_images=32):
    images, labels = next(iter(dataloader))
    save_image(images[:max_images], preview_path, nrow=8, normalize=True)

###############################################################################
# MAIN
###############################################################################

def main():
    # Create output directory
    os.makedirs(OUT_DIR, exist_ok=True)

    # Get names of all approaches
    all_names = Assign04.get_approach_names()

    # Which one?
    print("Approach names:")
    for i in range(len(all_names)):
        print(str(i) + ". " + all_names[i])
    choice = int(input("Enter choice: "))
    approach_name = all_names[choice]

    # Create data transforms
    train_transform = Assign04.get_data_transform(approach_name, training=True)
    val_transform = Assign04.get_data_transform(approach_name, training=False)

    # Load blood cell data
    # NOTE: The testing data is deliberately NOT loaded here!
    training_data = load_data("train", train_transform)
    val_data = load_data("val", val_transform)

    # Create dataloaders
    batch_size = Assign04.get_batch_size(approach_name)
    train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_data, batch_size=batch_size)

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

    # Save a preview of the (transformed) training images
    preview_path = os.path.join(OUT_DIR, "preview_" + approach_name + ".png")
    save_preview(train_dataloader, preview_path)
    print("Preview of training inputs saved to:", preview_path)

    # Train classifiers
    start_time = time.time()
    print("Training " + approach_name + "...")
    model = Assign04.train_model(approach_name, model, device, train_dataloader, val_dataloader)
    print("Training complete!")
    print("Time taken:", (time.time() - start_time))

    # Save the model
    model_path = os.path.join(OUT_DIR, "model_" + approach_name + ".pth")
    torch.save(model.state_dict(), model_path)
    print("Model saved to:", model_path)

if __name__ == "__main__":
    main()
