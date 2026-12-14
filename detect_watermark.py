"""Detect watermarks in every image in a directory."""

import argparse
from math import comb
from pathlib import Path
import sys

import torch
from PIL import Image
from torchvision import transforms

from utils.models import SecretDecoder


MESSAGE_BITS = "110110011110000111011100001011100100011001110001"
DECODER_CHECKPOINT = Path(__file__).resolve().parent / "ckpts/pretained_latentwm.pth"
TARGET_FPR = 1e-6
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def get_threshold(bit_count, target_fpr):
    # Match the threshold calculation used in generate_text2img.py.
    for threshold in range(bit_count + 1):
        tail_probability = sum(comb(bit_count, i) for i in range(threshold + 1, bit_count + 1)) / 2**bit_count
        if tail_probability <= target_fpr:
            return threshold
    return bit_count


def main():
    parser = argparse.ArgumentParser(description="Detect watermarks in images in a directory.")
    parser.add_argument("-image_dir", type=Path, help="Directory containing images to check.")
    parser.add_argument(
        "--decoder-checkpoint",
        type=Path,
        default=DECODER_CHECKPOINT,
        help="Path to the trained secret decoder checkpoint.",
    )
    args = parser.parse_args()

    if not args.image_dir.is_dir():
        parser.error(f"Image directory not found: {args.image_dir}")
    if not args.decoder_checkpoint.is_file():
        parser.error(f"Decoder checkpoint not found: {args.decoder_checkpoint}")

    image_paths = sorted(
        path for path in args.image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        parser.error(f"No images found in: {args.image_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.decoder_checkpoint, map_location=device, weights_only=True)
    decoder = SecretDecoder(output_size=len(MESSAGE_BITS), weights=None)
    decoder.load_state_dict(checkpoint["sec_decoder"])
    decoder = decoder.to(device).eval()

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
    )
    expected_bits = torch.tensor([bit == "1" for bit in MESSAGE_BITS], device=device).unsqueeze(0)
    threshold = get_threshold(len(MESSAGE_BITS), TARGET_FPR)
    print(f"Detection threshold: {threshold}/{len(MESSAGE_BITS)}")

    detected_count = 0
    total_matches = 0
    processed_count = 0
    with torch.inference_mode():
        for image_path in image_paths:
            try:
                with Image.open(image_path) as image:
                    image_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            except (OSError, ValueError) as exc:
                print(f"Skipping {image_path}: {exc}", file=sys.stderr)
                continue

            decoded_bits = decoder(image_tensor.float()).argmax(dim=-1).bool()
            matches = int((decoded_bits == expected_bits).sum().item())
            detected = matches >= threshold
            processed_count += 1
            total_matches += matches
            detected_count += detected
            print(
                f"{image_path.name}: {matches}/{len(MESSAGE_BITS)} bits "
                f"({matches / len(MESSAGE_BITS):.2%}), "
                f"watermark {'detected' if detected else 'not detected'}"
            )

    if processed_count == 0:
        parser.error(f"No readable images found in: {args.image_dir}")

    print(f"Images checked: {processed_count}")
    print(f"Watermarks detected: {detected_count}/{processed_count} ({detected_count / processed_count:.2%})")
    print(f"Mean bit accuracy: {total_matches / (processed_count * len(MESSAGE_BITS)):.2%}")


if __name__ == "__main__":
    main()
