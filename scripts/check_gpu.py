"""Check that PyTorch can use the RTX 5050 (Blackwell needs a CUDA 12.8+ build)."""
import torch

print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA not available: install the cu128 wheel and a recent NVIDIA driver")
i = 0
cap = torch.cuda.get_device_capability(i)
free, total = torch.cuda.mem_get_info(i)
print(f"GPU: {torch.cuda.get_device_name(i)} | capability {cap} | VRAM {total / 2**30:.1f} GB ({free / 2**30:.1f} GB free)")
print("bf16 supported:", torch.cuda.is_bf16_supported())
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
print("matmul ok:", float((x @ x).float().abs().mean()) > 0)
