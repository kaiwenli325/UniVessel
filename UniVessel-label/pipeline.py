"""Vessel-mask generation pipeline for UniVessel-label.

For each iteration this pipeline:
  1. runs ``main.py`` (RetinaSim) to simulate an initial vessel graph (``.am``);
  2. renders the graph into a vessel mask with ``vis.py``;
  3. binarises the mask, resizes it to ``--target_size`` and restricts it to
     the circular field of view, as in ``pipeline_registration.py``;
  4. saves it to the output directory.

No flipping or affine augmentation is applied. Use
``pipeline_registration.py`` to generate paired data for registration.

Example
-------
    python pipeline.py --num_iterations 10 --cirmask_path sample_data/mask.png
"""

import argparse
import os
import shutil
import subprocess

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPT_MAIN = "main.py"
SCRIPT_VIS = "vis.py"


def run_pipeline(args):
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.temp_root, exist_ok=True)

    # Circular field-of-view mask, binarised and resized to the output size.
    fov_mask = None
    if args.cirmask_path:
        fov_mask = cv2.imread(args.cirmask_path, cv2.IMREAD_GRAYSCALE)
        if fov_mask is None:
            raise FileNotFoundError(f"Could not read mask: {args.cirmask_path}")
        fov_mask[fov_mask > 0] = 255
        fov_mask = cv2.resize(fov_mask, (args.target_size, args.target_size),
                              interpolation=cv2.INTER_NEAREST)

    temp_run_name = "temp_run_buffer"
    temp_run_dir = os.path.join(args.temp_root, temp_run_name)

    for i in range(1, args.num_iterations + 1):
        idx_name = f"idx_{i}"
        print(f"\n{'=' * 20} Processing: {idx_name} {'=' * 20}")

        # ---- Step 1: simulate a vessel graph with main.py
        cmd_main = [
            args.python_exe, SCRIPT_MAIN,
            "--path", args.temp_root,
            "--name", temp_run_name,
            "--overwrite_existing", "True",
            "--quiet", "True",
        ]
        try:
            subprocess.run(cmd_main, check=True, cwd=HERE)
        except subprocess.CalledProcessError:
            print(f"Error: main.py failed at {idx_name}")
            continue

        am_path = os.path.join(temp_run_dir, "cco", "retina_cco.am")
        if not os.path.exists(am_path):
            print(f"Error: could not find generated file: {am_path}")
            continue

        # ---- Step 2: render the graph into a mask
        # vis.py also writes bifurcation coordinates; they are kept in the temp
        # directory and discarded.
        png_path = os.path.join(temp_run_dir, "mask.png")
        txt_path = os.path.join(temp_run_dir, "bifurcations.txt")
        cmd_vis = [
            args.python_exe, SCRIPT_VIS,
            "--filepath", am_path,
            "--output_png", png_path,
            "--output_txt_path", txt_path,
        ]
        try:
            subprocess.run(cmd_vis, check=True, cwd=HERE)
        except subprocess.CalledProcessError:
            print(f"Error: vis.py failed at {idx_name}")
            continue

        # ---- Step 3: binarise, resize and restrict to the field of view
        # Same post-processing as pipeline_registration.py (resize, then FOV mask).
        img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Error: mask not generated at {idx_name}")
            continue
        img[img > 0] = 255
        img = cv2.resize(img, (args.target_size, args.target_size),
                         interpolation=cv2.INTER_NEAREST)
        if fov_mask is not None:
            img = cv2.bitwise_and(img, fov_mask)
        out_path = os.path.join(args.output_dir, f"mask_{idx_name}.tif")
        cv2.imwrite(out_path, img)
        print(f"Saved {out_path}")

        # ---- Clean the temp run directory for the next iteration
        shutil.rmtree(temp_run_dir, ignore_errors=True)

    print("All tasks completed.")


def create_parser():
    parser = argparse.ArgumentParser(
        description="UniVessel-label vessel-mask generation pipeline."
    )
    parser.add_argument("--output_dir", default=os.path.join(HERE, "mask_data_gen"),
                        help="Directory where generated masks are saved.")
    parser.add_argument("--temp_root", default=os.path.join(HERE, "temp_sim_workspace"),
                        help="Scratch directory for main.py (cleaned each iteration).")
    parser.add_argument("--cirmask_path",
                        default=os.path.join(HERE, "sample_data", "mask.png"),
                        help="Circular field-of-view mask. Pass an empty string to disable.")
    parser.add_argument("--target_size", type=int, default=2048,
                        help="Output mask resolution (square).")
    parser.add_argument("--num_iterations", type=int, default=10,
                        help="Number of masks to generate.")
    parser.add_argument("--python_exe", default="python",
                        help="Python interpreter used to run the sub-scripts.")
    return parser


if __name__ == "__main__":
    run_pipeline(create_parser().parse_args())
