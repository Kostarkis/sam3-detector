import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse
import sys

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def show_masks(image, masks, boxes, scores, prompt, output_path="output.png"):
    """Display the image with overlaid segmentation masks and bounding boxes."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)

    if len(masks) == 0:
        print("No objects detected.")
    else:
        # Create a single overlay image to save memory (prevents OOM with many masks)
        h, w = masks[0].shape[-2:]
        overlay = np.zeros((h, w, 4), dtype=np.float32)
        
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            # Overlay mask with random color
            color = np.concatenate([np.random.random(3), [0.5]])
            mask_np = mask.cpu().numpy() if torch.is_tensor(mask) else mask
            
            # Blend into the single overlay
            mask_bool = mask_np.reshape(h, w) > 0
            overlay[mask_bool] = color

        # Draw the single blended overlay once
        ax.imshow(overlay)
        
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):

            # Draw bounding box
            if torch.is_tensor(box):
                box = box.cpu().numpy()
            x0, y0, x1, y1 = box
            rect = plt.Rectangle(
                (x0, y0), x1 - x0, y1 - y0,
                edgecolor="lime", facecolor="none", lw=2
            )
            ax.add_patch(rect)

            score_val = score.item() if torch.is_tensor(score) else score
            ax.text(
                x0, y0 - 5, f"{score_val:.2f}",
                color="white", fontsize=10, backgroundcolor="green"
            )

    ax.set_title(f'SAM 3 — Prompt: "{prompt}" — {len(masks)} object(s) found')
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved result to {output_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="SAM 3 Object Detector")
    parser.add_argument("--image", default="data/samples/sample.jpg", help="Path to input image")
    parser.add_argument("--prompt", default="object", help="Text prompt describing what to detect")
    parser.add_argument("--output", default="data/outputs/output.png", help="Path to save output image")
    parser.add_argument("--device", default=None, help="Device to use (cuda/cpu, auto-detected if omitted)")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold for predictions")
    parser.add_argument("--interactive", action="store_true", help="Run in interactive loop to process multiple images/prompts without reloading the model")
    args = parser.parse_args()

    # Auto-detect device
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build model (done once)
    print("Loading SAM 3 model (this may take a moment on first run)...")
    model = build_sam3_image_model(device=device)
    processor = Sam3Processor(model, device=device, confidence_threshold=args.confidence)

    if args.interactive:
        print("\n=== Interactive Mode ===")
        print("The model is now loaded in memory. Type 'quit' to exit.")
        while True:
            img_path = input("\nImage path (e.g. data/samples/sample.png) or 'quit': ").strip()
            if img_path.lower() in ["quit", "exit"]:
                break
            if not img_path:
                continue

            prompt_text = input("Text prompt (e.g. 'dog'): ").strip()
            if not prompt_text:
                continue
                
            out_path = input("Output path (press Enter for 'data/outputs/output.png'): ").strip()
            if not out_path:
                out_path = "data/outputs/output.png"

            try:
                print(f"Loading image: {img_path}")
                image = Image.open(img_path).convert("RGB")
                
                print("Processing image...")
                state = processor.set_image(image)
                
                print(f'Running inference with prompt: "{prompt_text}"')
                output = processor.set_text_prompt(state=state, prompt=prompt_text)
                
                masks = output["masks"]
                boxes = output["boxes"]
                scores = output["scores"]
                print(f"Found {len(masks)} object(s)")
                
                # Visualize results
                show_masks(np.array(image), masks, boxes, scores, prompt_text, out_path)
            except Exception as e:
                print(f"Error: {e}")
    else:
        # Load single image
        print(f"Loading image: {args.image}")
        try:
            image = Image.open(args.image).convert("RGB")
        except FileNotFoundError:
            print(f"Error: Image '{args.image}' not found.")
            print("Usage: python main.py --image <path_to_image> --prompt <text_prompt>")
            sys.exit(1)

        # Set image
        print("Processing image...")
        state = processor.set_image(image)

        # Run inference
        print(f'Running inference with prompt: "{args.prompt}"')
        output = processor.set_text_prompt(state=state, prompt=args.prompt)

        masks = output["masks"]
        boxes = output["boxes"]
        scores = output["scores"]

        print(f"Found {len(masks)} object(s)")

        # Visualize results
        show_masks(np.array(image), masks, boxes, scores, args.prompt, args.output)


if __name__ == "__main__":
    main()
