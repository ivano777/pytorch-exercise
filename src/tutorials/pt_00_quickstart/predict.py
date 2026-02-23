import torch
from torch.utils.data import DataLoader, Subset

from model import NeuralNetwork
from data_setup import load_test_data

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
model = NeuralNetwork().to(device)
model.load_state_dict(torch.load("model.pth", weights_only=True))

# classes = [
#     "T-shirt/top",
#     "Trouser",
#     "Pullover",
#     "Dress",
#     "Coat",
#     "Sandal",
#     "Shirt",
#     "Sneaker",
#     "Bag",
#     "Ankle boot",
# ]

model.eval()

test_data = load_test_data()
classes = test_data.classes

x, y = test_data[0][0], test_data[0][1]

# with torch.no_grad():
#
#     x = x.to(device).unsqueeze(0)
#
#     pred = model(x)
#     predicted, actual = classes[pred[0].argmax(0)], classes[y]
#     print(f'Predicted: "{predicted}", Actual: "{actual}"')
subset_size = 100
test_data_sub = Subset(test_data, range(subset_size))
test_dataloader = DataLoader(test_data_sub, batch_size=subset_size)
correct = 0
with torch.no_grad():
    for X, y in test_dataloader:
        X, y = X.to(device), y.to(device)
        pred = model(X)
        correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    print(f'Predicted: "{correct/subset_size*100:.2f}%"')
