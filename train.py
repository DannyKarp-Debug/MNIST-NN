from model import Net
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent
# print(PROJECT_DIR) # = C:\Users\riko6\Desktop\NN course\NN\MNIST-NN


input_size = 784 # number of pixels in the image (28x28 for MNIST)
hidden_size = 400 # ~ input + output / 2    
output_size = 10 # 10 options (0-9)
epochs = 10
batch_size = 100
learning_rate = 0.001


train_dataset = datasets.MNIST(root = PROJECT_DIR / 'data',
                               train = True,
                               transform = transforms.ToTensor(),
                               download = True)

test_dataset = datasets.MNIST(root =  PROJECT_DIR / 'data',
                              train = False,
                              transform = transforms.ToTensor())

train_loader = torch.utils.data.DataLoader(dataset = train_dataset,
                                          batch_size = batch_size,
                                          shuffle = True)

test_loader = torch.utils.data.DataLoader(dataset = test_dataset,
                                         batch_size = batch_size,
                                         shuffle = False)



net = Net()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

for epoch in range(10):
    for images, labels in train_loader:
        images = images.view(-1, 28*28)
        optimizer.zero_grad()
        outputs = net(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch [{epoch+1}/10], Loss: {loss.item():.4f}")
    

torch.save(net.state_dict(), PROJECT_DIR / 'model.pth')