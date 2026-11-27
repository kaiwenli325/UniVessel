"""Local phase map generation for UniVessel.

This script computes a local phase map for each fundus image using the
monogenic-signal phase congruency implementation from ``phasepack``. The
phase map encodes structural features (edges and lines) while suppressing
device- and modality-dependent intensity and contrast variations, and it is
used in UniVessel as an intermediate modality that bridges structure and
style during image generation.

For each input image the local phase ``ft`` is normalised from ``[-pi/2, pi/2]``
to ``[0, 255]``, optionally restricted to the field of view defined by a
circular mask, and saved as an 8-bit ``*_phase.tif`` image.

Example
-------
    python gen_phase_maps.py \
        --image_dir sample_data/images \
        --output_dir sample_data/outputs \
        --mask sample_data/mask.png
"""

import argparse
import os

import cv2
import numpy as np
from phasepack import phasecongmono

# Local phase is defined on [-pi/2, pi/2]; use this range to normalise to [0, 1].
FT_MIN = -np.pi / 2.0
FT_MAX = np.pi / 2.0
FT_RANGE = FT_MAX - FT_MIN


def apply_mask(mask, image):
    """Keep image pixels only where the field-of-view mask is non-zero."""
    return cv2.bitwise_and(image, image, mask=mask)


def compute_phase_map(image_path, mask=None):
    """Compute the normalised, 8-bit local phase map for a single image."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img = img.astype(np.float32) / 255.0
    # phasecongmono returns (M, orientation, phase, threshold); we use the phase.
    _, _, ft, _ = phasecongmono(img)

    norm_ft = (ft - FT_MIN) / FT_RANGE
    ft_img = np.clip(norm_ft * 255.0, 0, 255).astype(np.uint8)

    if mask is not None:
        ft_img = apply_mask(mask, ft_img).astype(np.uint8)
    return ft_img


def main():
    parser = argparse.ArgumentParser(
        description="Generate local phase maps from fundus images."
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default="sample_data/images",
        help="Directory containing input images.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sample_data/outputs",
        help="Directory where phase maps are written.",
    )
    parser.add_argument(
        "--mask",
        type=str,
        default="sample_data/mask.png",
        help="Optional circular field-of-view mask. Pass an empty string to disable.",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_phase",
        help="Suffix appended to each output file name (before the extension).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    mask = None
    if args.mask:
        mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {args.mask}")

    image_names = sorted(os.listdir(args.image_dir))
    if not image_names:
        print(f"No images found in {args.image_dir}")
        return

    for name in image_names:
        image_path = os.path.join(args.image_dir, name)
        if not os.path.isfile(image_path):
            continue

        current_mask = mask
        if mask is not None:
            probe = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if probe is not None and mask.shape != probe.shape:
                current_mask = cv2.resize(
                    mask, (probe.shape[1], probe.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

        phase_img = compute_phase_map(image_path, mask=current_mask)
        stem = os.path.splitext(name)[0]
        out_path = os.path.join(args.output_dir, f"{stem}{args.suffix}.tif")
        cv2.imwrite(out_path, phase_img)
        print(f"Saved {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
