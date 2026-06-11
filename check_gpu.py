import torch

if torch.cuda.is_available():
    print("True → CUDA disponível")
else:
    print("False → execução via CPU")
