from torchvision import datasets
from torchvision.transforms import ToTensor

def load_test_data():
    return datasets.FashionMNIST(root="data", train=False, download=True, transform=ToTensor())
def load_training_data():
    return datasets.FashionMNIST(root="data", train=True, download=True, transform=ToTensor())