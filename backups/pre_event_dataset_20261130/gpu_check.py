from __future__ import annotations

import json

import torch

from project_core import gpu_status, require_cuda


def main() -> int:
    info = gpu_status()
    print(json.dumps(info, indent=2))
    device = require_cuda("RTX 3050")
    a = torch.randn(512, 512, device=device)
    b = a @ a.T
    torch.cuda.synchronize()
    if not torch.isfinite(b).all().item():
        raise RuntimeError("The RTX 3050 matrix-operation smoke check returned invalid values.")
    print(f"CUDA operation passed on {torch.cuda.get_device_name(device)}; allocated="
          f"{torch.cuda.memory_allocated(device) / 1024**2:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
