# SAM 3 Object Detector

This project uses Meta's Segment Anything Model 3 (SAM 3) for text-prompted object detection and segmentation.

## Features
- Text-prompted object detection & segmentation
- Automatic mask visualization with bounding boxes and confidence scores
- CPU and GPU support (auto-detected)
- CLI interface with customizable arguments

## Setup

1. **Create & Activate Virtual Environment (Python 3.12):**
   ```powershell
   py -3.12 -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install Dependencies:**
   ```powershell
   pip install -r requirements.txt
   pip install git+https://github.com/facebookresearch/sam3.git
   ```

3. **Authenticate with Hugging Face** (required for model checkpoints):
   ```powershell
   pip install huggingface_hub
   huggingface-cli login
   ```
   You need to request access at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) first.

## Usage

You can use the detector in two ways: **Interactive Mode** (recommended) or **Single Image Mode**.

### 1. Interactive Mode (Recommended)
This mode loads the 3GB SAM 3 model into your memory only once. You can then quickly test multiple images and prompts without waiting for the model to re-load each time.

```powershell
python main.py --interactive
```

**Workflow:**
1. The model will load (takes a few moments).
2. You'll be prompted to enter the path to an image (e.g., `data/samples/sample.png`).
3. Enter a text prompt describing what to detect (e.g., `window`, `car`).
4. Press Enter for the default output name (`data/outputs/output.png`) or type a custom one.
5. The result will pop up immediately!
6. Type `quit` to exit at any time.

### 2. Single Image Mode
This runs a single detection and immediately exits. Useful for automation or scripts.

```powershell
python main.py --image data/samples/sample.png --prompt "dog"
```

---

### Arguments
| Argument        | Default      | Description                               |
|-----------------|-------------|-------------------------------------------|
| `--image`       | `data/samples/sample.jpg`| Path to input image                       |
| `--prompt`      | `object`    | Text prompt for what to detect            |
| `--output`      | `data/outputs/output.png`| Path to save annotated output image       |
| `--device`      | auto        | Device to use (`cuda` / `cpu`)            |
| `--confidence`  | `0.3`       | Confidence threshold for predictions (0.0 to 1.0)|
| `--interactive` | (flag)      | Run in interactive mode to load model once|

### Examples
```powershell
# Interactive mode with lower confidence threshold
python main.py --interactive --confidence 0.15

# Single image mode
python main.py --image data/samples/photo.jpg --prompt "person"
python main.py --image data/samples/scene.jpg --prompt "car" --output data/outputs/cars_detected.png
```

## Output
The script saves an annotated image (`data/outputs/output.png`) containing:
- Colored segmentation masks overlaid on the detected objects (Memory-optimized for processing hundreds of masks cleanly on CPU).
- Green bounding boxes precisely outlining detected elements.
- Confidence scores displayed above each detection box.
