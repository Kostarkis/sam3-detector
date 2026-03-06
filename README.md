# SAM 3 Object Detector

This project is a setup for utilizing Meta's Segment Anything Model 3 (SAM 3) for detecting and segmenting objects in images.

## Features
- Base inference script (`main.py`)
- Configured Python environment with PyTorch and OpenCV dependencies

## Setup

1. **Activate Virtual Environment:**
   ```bash
   venv\Scripts\activate
   ```

2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install SAM 3:**
   SAM 3 leverages the SAM 2 architecture with modifications for concept prompting. Install it from the official meta repository.
   ```bash
   pip install git+https://github.com/facebookresearch/segment-anything-2.git
   ```

4. **Run Inference:**
   Place an image named `sample.jpg` in the root directory and run:
   ```bash
   python main.py
   ```
