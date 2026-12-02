import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets
from torchvision.transforms import v2
import numpy as np
import cv2
import math as m

def play_with_softmax():
    logits = torch.tensor([[2.0, 1.0, 0.1, -1.0]])
    target = torch.tensor([0])
    probs = torch.exp(logits)/torch.exp(logits).sum(dim=1, keepdim=True)
    manual_loss = -torch.log(probs[0, target[0]])
    
    loss_fn = nn.CrossEntropyLoss()
    builtin_loss = loss_fn(logits, target)
    
    print(f"Probs: {probs}")
    print(f"Manual: {manual_loss.item()}")
    print(f"Built-in: {builtin_loss.item()}")
    
    big = logits*100
    probs = torch.exp(big)/torch.exp(big).sum(dim=1, keepdim=True)
    manual_loss = -torch.log(probs[0, target[0]])
    print(f"Big manual: {manual_loss.item()}")
    
    shifted = big - big.max(dim=1, keepdim=True).values
    probs = torch.exp(shifted)/torch.exp(shifted).sum(dim=1, keepdim=True)
    manual_loss = -torch.log(probs[0, target[0]])
    print(f"Shifted manual: {manual_loss.item()}")
    
    builtin_loss = loss_fn(big, target)
    print(f"Big Built-in: {builtin_loss.item()}")
    

def main():
    play_with_softmax()

if __name__ == "__main__":
    main()
    