import torch

print(f"PyTorch installato correttamente! Versione: {torch.__version__}")

data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)

print("Il tuo primo tensore su CPU:")
print(x_data)

print(f"Dispositivo utilizzato: {x_data.device}")