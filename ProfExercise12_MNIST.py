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
    
def train(dataloader, model, loss_fn,
          optimizer, device):
    
    size = len(dataloader.dataset)
    model.train()
    for batch, (X,y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if batch % 100 == 0:
            loss = loss.item()
            current = (batch+1)*len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
    
def test(dataloader, model, loss_fn, data_name, device):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for X,y in dataloader:
            X,y = X.to(device),y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"{data_name} Error: \n Accuracy: {(100*correct):>0.1f}%, ",
          f"Ave loss: {test_loss:>8f}\n")
    return test_loss

def main():
    device = (torch.accelerator.current_accelerator().type
              if torch.accelerator.is_available() else "cpu")
    
    print(f"Using {device} device...")
    model = NeuralNetwork().to(device)
    print(model)
    
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", total)
    
    data_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ])
    
    training_data = datasets.MNIST(root="data", train=True,
                                   download=True, transform=data_transform)
    testing_data = datasets.MNIST(root="data", train=False,
                                    download=True, transform=data_transform)
        
    batch_size = 64
    train_ds = DataLoader(training_data, batch_size=batch_size, shuffle=True)
    test_ds = DataLoader(testing_data, batch_size=batch_size)
        
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 5
    for epoch in range(epochs):
        print("** EPOCH", (epoch+1))
        train(train_ds, model, loss_fn, optimizer, device)
        train_loss = test(train_ds, model, loss_fn, "TRAIN", device)
        test_loss = test(test_ds, model, loss_fn, "TEST", device)
        
    torch.save(model.state_dict(), "mnist_mlp.pth")
        
    print("Done!")
    
if __name__ == "__main__":
    main()
    