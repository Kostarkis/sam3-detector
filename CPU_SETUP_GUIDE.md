# How to Run SAM 3 on CPU: A Step-by-Step Technical Guide

Meta's Segment Anything Model 3 (SAM 3) is a powerful zero-shot object detection and segmentation model. However, out of the box, it is fundamentally designed and hardcoded to run on NVIDIA GPUs with CUDA and Triton support. 

This document explains all the technical nuances, roadblocks, and code patches required to successfully force SAM 3 to run end-to-end on a CPU-only environment.

---

## 1. Python Environment & Dependency Hell
SAM 3 relies on a massive tree of dependencies that don't always play nicely on modern Windows CPU environments.
*   **Python 3.12:** We set the project up specifically on Python 3.12. Earlier versions (like 3.10) caused fatal errors with `pkg_resources` when trying to resolve dependencies for some of SAM 3's older sub-packages.
*   **CPU-Only PyTorch:** We explicitly installed the CPU-only flavor of `torch` and `torchvision` to prevent PyTorch from endlessly searching for non-existent CUDA drivers.
*   **Hugging Face Hub:** The SAM 3 checkpoints are gated on Hugging Face. We had to implement an active Hugging Face CLI login session using a generated access token before the model would even attempt to download its 3GB weights.

## 2. The Triton Dependency Block
The biggest immediate roadblock is `triton`. Triton is an open-source library for writing highly efficient custom GPU kernels.
*   **The Problem:** SAM 3's video processing and tracking modules rely heavily on custom Triton kernels (e.g., for Euclidean Distance Transforms, Connected Components, and Non-Maximum Suppression). When you try to import SAM 3 on a CPU, Python attempts to parse these files, sees `import triton`, and immediately crashes because Triton cannot be installed or run without an NVIDIA GPU.
*   **The Fix:** Even though we are only doing *image* inference (and never actually executing the video tracking functions), Python still parses those files at startup. We had to go into the `.venv` library files and **mock the Triton module**. 
    *   We modified four critical files: `edt.py`, `connected_components.py`, `nms.py`, and `sigmoid_focal_loss.py`.
    *   We replaced the failing `import triton` lines with a dummy Python class that gracefully swallows decorators like `@triton.jit` and `@triton.autotune` so the Python interpreter wouldn't crash during the initial import phase.

## 3. Hardcoded CUDA References in the Architecture
Once SAM 3 could successfully import on a CPU, it crashed again the moment we tried to build the model.
*   **The Problem:** Many of the internal PyTorch modules in SAM 3 (specifically the Transformer decoders and position encodings) explicitly hardcoded their tensors to initialize on the GPU (e.g., `device="cuda"`).
*   **The Fix:** We had to patch the core architecture files (`position_encoding.py` and `decoder.py`). Wherever the code said `device="cuda"`, we dynamically replaced it with PyTorch's native detection: `device="cuda" if torch.cuda.is_available() else "cpu"`.

## 4. CUDA Memory Pinning Errors
After the model successfully loaded into CPU memory, passing an image and text prompt through the forward pass caused a new crash deep inside the geometry encoders.
*   **The Problem:** On line 648 of `geometry_encoders.py`, SAM 3 uses `.pin_memory()` to optimize tensor transfers from RAM to VRAM. Pinned memory strictly requires a CUDA accelerator. Without a GPU, this line threw a `RuntimeError: Cannot access accelerator device when none is available.`
*   **The Fix:** We wrapped the pinning logic in a conditional check:
    ```python
    if torch.cuda.is_available():
        scale = scale.pin_memory().to(device=boxes_xyxy.device, non_blocking=True)
    else:
        scale = scale.to(device=boxes_xyxy.device)
    ```

## 5. Visualizer Memory Leak (Out-of-Memory Exception)
Finally, after SAM 3 successfully generated predictions on the CPU, the script crashed with a massive memory allocation error (OOM) while trying to draw the segmentation masks on the output image using Matplotlib.
*   **The Problem:** When running inference with broad text prompts (like `"window"`) on high-resolution images (e.g., 3024x4032), SAM 3 might detect upwards of 80 objects. The original visualization code created a brand new `3024 x 4032 x 4` RGBA NumPy float array (approx. 46 MB) for *every single mask*. Matplotlib attempted to hold all 80 huge arrays in memory simultaneously, immediately exhausting available RAM and crashing.
*   **The Fix:** We rewrote the `show_masks` function in `main.py` so that it allocates exactly **one** single overarching RGBA overlay array. As we loop through the masks, we use fast NumPy boolean indexing to sequentially blend each mask's color into that single overlay array, and then we pass only that one merged array to Matplotlib. This drastically reduced the memory overhead and completely eliminated the OOM crashes.

---

### Summary of Patched Files
To replicate this CPU compatibility, the following library files (`venv/Lib/site-packages/sam3/`) were modified:
1. `model/edt.py` *(Triton Mock)*
2. `perflib/triton/connected_components.py` *(Triton Mock)*
3. `perflib/triton/nms.py` *(Triton Mock)*
4. `train/loss/sigmoid_focal_loss.py` *(Triton Mock)*
5. `model/position_encoding.py` *(CUDA hardcode removal)*
6. `model/decoder.py` *(CUDA hardcode removal)*
7. `model/geometry_encoders.py` *(Memory pinning skip)*
