"""Random affine augmentation for mask / bifurcation pairs.

Generates a single random affine transform (rotation + scaling + translation +
shear) and applies it consistently to a vessel mask and to its bifurcation
coordinates, producing a second, warped view. The 2x3 affine matrix is saved as
the ground-truth transform used to supervise registration.
"""

import argparse
import math
import os
import random

import cv2
import numpy as np


class DataAugmentor:
    def __init__(self, angle_range=(-15, 15),
                 scale_range=(0.9, 1.1),
                 translate_range=(-50, 50),
                 shear_range=(-10, 10)):  # shear angle range (degrees)
        self.angle_range = angle_range
        self.scale_range = scale_range
        self.translate_range = translate_range
        self.shear_range = shear_range

        # The matrix generated once and reused so every file shares the same transform.
        self.current_matrix = None
        self.h = 0
        self.w = 0

    def generate_random_transform(self, h, w):
        """Build a 2x3 affine matrix combining rotation, scale, translation and shear."""
        self.h, self.w = h, w
        center_x, center_y = w / 2, h / 2

        # Random parameters.
        angle = random.uniform(*self.angle_range)
        scale = random.uniform(*self.scale_range)
        tx = random.uniform(*self.translate_range)
        ty = random.uniform(*self.translate_range)

        # Shear: convert angle to its tangent.
        shear_deg_x = random.uniform(*self.shear_range)
        shear_deg_y = random.uniform(*self.shear_range)
        sh_x = math.tan(math.radians(shear_deg_x))
        sh_y = math.tan(math.radians(shear_deg_y))

        print(f"[-] Augmentation: Rot={angle:.1f} deg, Scale={scale:.2f}, "
              f"ShearX={shear_deg_x:.1f} deg, Tx={tx:.1f}")

        # (A) Translate the centre to the origin.
        Mat_Center = np.array([
            [1, 0, -center_x],
            [0, 1, -center_y],
            [0, 0, 1],
        ])

        # (B) Shear matrix.
        Mat_Shear = np.array([
            [1,    sh_x, 0],
            [sh_y, 1,    0],
            [0,    0,    1],
        ])

        # (C) Rotation + scaling about the origin, expanded to 3x3.
        M_rs = cv2.getRotationMatrix2D((0, 0), angle, scale)
        Mat_RotScale = np.eye(3)
        Mat_RotScale[:2] = M_rs

        # (D) Translate back to the centre plus the random translation.
        Mat_Back = np.array([
            [1, 0, center_x + tx],
            [0, 1, center_y + ty],
            [0, 0, 1],
        ])

        # Compose: Back * RotScale * Shear * Center (applied right-to-left).
        Mat_Final_3x3 = Mat_Back @ (Mat_RotScale @ (Mat_Shear @ Mat_Center))

        self.current_matrix = Mat_Final_3x3[:2, :]
        return self.current_matrix

    def apply_to_image(self, image_path, output_path, fill_value=0):
        """Apply the current transform to an image."""
        if self.current_matrix is None:
            raise ValueError("Call generate_random_transform() first.")

        if not os.path.exists(image_path):
            print(f"Warning: image not found {image_path}")
            return

        img = cv2.imread(image_path)
        warped = cv2.warpAffine(
            img, self.current_matrix, (self.w, self.h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=fill_value,
        )
        cv2.imwrite(output_path, warped)

    def apply_to_points(self, txt_path, output_txt_path):
        """Apply the current transform to a set of coordinates."""
        if self.current_matrix is None:
            raise ValueError("Call generate_random_transform() first.")

        if not os.path.exists(txt_path):
            print(f"Warning: txt not found {txt_path}")
            return

        try:
            coords = np.loadtxt(txt_path, ndmin=2)  # [[x, y], ...]
            if coords.size == 0:
                open(output_txt_path, "w").close()
                return

            # Homogeneous coordinates [x, y, 1], shape (N, 3).
            ones = np.ones((coords.shape[0], 1))
            points_homogeneous = np.hstack([coords, ones])

            # (2x3) @ (3xN) -> (2xN), then transpose to (N, 2).
            transformed = (self.current_matrix @ points_homogeneous.T).T

            with open(output_txt_path, "w") as f:
                for x, y in transformed:
                    f.write(f"{x:.4f} {y:.4f}\n")

            print(f"    Saved {len(transformed)} augmented points.")
        except Exception as e:
            print(f"Error transforming points: {e}")

    def save_matrix(self, output_path):
        """Save the 2x3 affine matrix as the ground-truth transform."""
        if self.current_matrix is None:
            print("Warning: matrix is None, cannot save.")
            return
        try:
            np.savetxt(output_path, self.current_matrix, fmt="%.6f")
            print(f"    Saved GT matrix to: {output_path}")
        except Exception as e:
            print(f"Error saving matrix: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Affine augmentation of mask / point pairs.")
    parser.add_argument("--in_png_path", type=str, required=True,
                        help="Input mask image.")
    parser.add_argument("--in_txt_path", type=str, required=True,
                        help="Input bifurcation coordinates.")
    parser.add_argument("--out_png_path", type=str, required=True,
                        help="Output (warped) mask image.")
    parser.add_argument("--out_txt_path", type=str, required=True,
                        help="Output (warped) coordinates.")
    parser.add_argument("--out_gt_path", type=str, required=True,
                        help="Output ground-truth affine matrix.")
    parser.add_argument("--angle_range", type=float, nargs=2, default=(-20, 20))
    parser.add_argument("--scale_range", type=float, nargs=2, default=(0.80, 1.15))
    parser.add_argument("--translate_range", type=float, nargs=2, default=(-600, 600))
    parser.add_argument("--shear_range", type=float, nargs=2, default=(-10, 10))
    args = parser.parse_args()

    augmentor = DataAugmentor(
        angle_range=tuple(args.angle_range),
        scale_range=tuple(args.scale_range),
        translate_range=tuple(args.translate_range),
        shear_range=tuple(args.shear_range),
    )

    if os.path.exists(args.in_png_path):
        ref_img = cv2.imread(args.in_png_path, cv2.IMREAD_GRAYSCALE)
        h, w = ref_img.shape[:2]

        # Generate the matrix first so all files share the same transform.
        augmentor.generate_random_transform(h, w)

        augmentor.apply_to_image(args.in_png_path, args.out_png_path, fill_value=0)
        if os.path.exists(args.in_txt_path):
            augmentor.apply_to_points(args.in_txt_path, args.out_txt_path)
        augmentor.save_matrix(args.out_gt_path)

        print("Batch augmentation complete.")
    else:
        print("Input mask not found.")
