from model import Net
import torch
import torchvision.datasets as datasets
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

net = Net()
net.load_state_dict(torch.load(r"C:\Users\DanielKarp\OneDrive - Global-e\Desktop\NN\cum\MNIST-NN\mnist_model.pth"))
net.eval()

test_dataset = datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())
image, label = test_dataset[11]

plt.imshow(image.squeeze(), cmap="gray")
plt.title(f"True Label: {label}")
plt.show()

image = image.view(-1, 28*28)
with torch.no_grad():
    output = net(image)
    predicted = torch.argmax(output, 1)

print(f"True: {label}, Predicted: {predicted.item()}")