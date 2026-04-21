import torch

print("PyTorch version:", torch.__version__)
print("IPEX available:", torch.__version__)
print("Intel GPU available:", torch.xpu.is_available())

if torch.xpu.is_available():
    print("Intel GPU name:", torch.xpu.get_device_name(0))