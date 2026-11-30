import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets
from torchvision.transforms import v2
import numpy as np
import cv2
import math as m

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(784, 32),
            nn.ReLU(),
            nn.Linear(32, 10)
        )
    
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

def main():
    device = (torch.accelerator.current_accelerator().type
              if torch.accelerator.is_available() else "cpu")
    
    print(f"Using {device} device...")
    model = NeuralNetwork().to(device)
    print(model)
    
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", total)
    
if __name__ == "__main__":
    main()
    