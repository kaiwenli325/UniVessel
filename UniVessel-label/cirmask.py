import argparse
import os

import cv2
import numpy as np


def process_images_and_points(png1_path, txt1_path, png2_path, txt2_path,
                              cirmask_path, target_size=2048):
    # 1. Read the circular field-of-view mask.
    if not os.path.exists(cirmask_path):
        print(f"Error: cirmask not found at {cirmask_path}")
        return

    cirmask = cv2.imread(cirmask_path, cv2.IMREAD_GRAYSCALE)
    cirmask[cirmask > 0] = 255
    cirmask = cv2.resize(cirmask, (target_size, target_size),
                         interpolation=cv2.INTER_NEAREST)

    h, w = cirmask.shape

    # ================= PART 1: mask the images =================
    for png_path in [png1_path, png2_path]:
        if os.path.exists(png_path):
            img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)

            # Binarise.
            img[img > 0] = 255

            # Zero out everything outside the FOV: keep only pixels where both
            # the mask and the image are 255.
            img_masked = cv2.bitwise_and(img, cirmask)

            cv2.imwrite(png_path, img_masked)

    # ================= PART 2: filter the coordinates =================
    # Coordinate file format is "x y" (column, row).
    coords1 = []
    coords2 = []

    if os.path.exists(txt1_path):
        try: coords1 = np.loadtxt(txt1_path, ndmin=2)
        except: pass
    
    if os.path.exists(txt2_path):
        try: coords2 = np.loadtxt(txt2_path, ndmin=2)
        except: pass

    # Paired points must have matching counts.
    if len(coords1) != len(coords2):
        print(f"Error: point counts do not match ({len(coords1)} vs {len(coords2)}).")
        print("Skipping point filtering to avoid mismatch.")
        return

    if len(coords1) == 0:
        print("  No points to filter.")
        return

    valid_indices = []

    def is_valid(x, y, mask, height, width):
        # Out of bounds -> invalid.
        if x < 0 or x >= width or y < 0 or y >= height:
            return False
        # Mask value 0 marks a removed (out-of-FOV) region.
        if mask[y, x] == 0:
            return False
        return True

    for i in range(len(coords1)):
        p1 = coords1[i]
        p2 = coords2[i]

        # txt is (x, y) -> (col, row); cast to int for pixel indexing.
        x1, y1 = int(p1[0]), int(p1[1])
        x2, y2 = int(p2[0]), int(p2[1])

        # Keep a pair only when both points are inside the FOV.
        if is_valid(x1, y1, cirmask, h, w) and is_valid(x2, y2, cirmask, h, w):
            valid_indices.append(i)

    coords1_filtered = coords1[valid_indices]
    coords2_filtered = coords2[valid_indices]

    # Overwrite the originals.
    np.savetxt(txt1_path, coords1_filtered, fmt='%.4f')
    np.savetxt(txt2_path, coords2_filtered, fmt='%.4f')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='FOV masking and bifurcation-pair filtering.')

    parser.add_argument('--target_png_file1', type=str, required=True, help='First mask image.')
    parser.add_argument('--target_txt_file1', type=str, required=True, help='First coordinate file.')
    parser.add_argument('--target_png_file2', type=str, required=True, help='Second mask image.')
    parser.add_argument('--target_txt_file2', type=str, required=True, help='Second coordinate file.')
    parser.add_argument('--cirmask_path', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "sample_data", "mask.png"),
                        help='Circular field-of-view mask.')

    args = parser.parse_args()

    process_images_and_points(
        args.target_png_file1,
        args.target_txt_file1,
        args.target_png_file2,
        args.target_txt_file2,
        args.cirmask_path
    )