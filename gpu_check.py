from __future__ import annotations

import torch

from event_core import load_config, require_gpu, run_device_summary


def main() -> int:
    config = load_config()
    device = require_gpu(config)
    # Execute CUDA work and synchronize so this verifies actual device use, not visibility alone.
    left = torch.randn((512, 512), device=device)
    right = torch.randn((512, 512), device=device)
    result = left @ right
    torch.cuda.synchronize(device)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("CUDA matrix check returned a non-finite result.")
    print("RTX 3050 CUDA verification passed:")
    for key, value in run_device_summary(device).items():
        print(f"  {key}: {value}")
    print(f"  matrix_result_device: {result.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
