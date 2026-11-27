"""Registration-data generation pipeline for UniVessel-label.

Generates paired vessel masks, paired bifurcation coordinates and the
ground-truth affine matrix between the two views, for training registration
networks.

For each iteration this pipeline:
  1. runs ``main.py`` (RetinaSim) to simulate an initial vessel graph (``.am``);
  2. renders the graph into a vessel mask and bifurcation coordinates with
     ``vis.py`` (curved vessels via spline control points,
     collision-aware layout);
  3. binarises the mask and resizes both mask and coordinates to a target size;
  4. applies a random affine transform (``affine_augmentor.py``) to create a
     second, warped view together with the ground-truth affine matrix, which is
     used as supervision for registration;
  5. restricts both views to a modality-specific field of view and filters
     out-of-FOV bifurcation pairs (``cirmask.py``);
  6. collects the generated masks, coordinates and ground-truth files into
     shared output directories.

All paths are configurable via command-line arguments; the defaults are
relative to this file so the pipeline runs out of the box inside the repository.
"""

import argparse
import os
import shutil
import subprocess

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Script names (resolved relative to this file).
SCRIPT_MAIN = "main.py"
SCRIPT_VIS = "vis.py"
SCRIPT_AFF = "affine_augmentor.py"
SCRIPT_OPS = "cirmask.py"


def resize_image_and_points(image_path, txt_path, target_size=(2048, 2048)):
    """Binarise + resize a mask and rescale its coordinate file in place."""
    if not image_path:
        return

    ref_img = cv2.imread(image_path)
    if ref_img is None:
        print(f"Error: could not read {image_path}")
        return

    h, w = ref_img.shape[:2]
    target_w, target_h = target_size
    scale_x = target_w / w
    scale_y = target_h / h

    curr_img = cv2.imread(image_path)
    curr_img[curr_img > 0] = 255
    resized_img = cv2.resize(
        curr_img, (target_w, target_h), interpolation=cv2.INTER_NEAREST
    )
    cv2.imwrite(image_path, resized_img)

    # Rescale the coordinate file (overwrites the original).
    if os.path.exists(txt_path):
        try:
            coords = np.loadtxt(txt_path, ndmin=2)
            if coords.size > 0:
                coords[:, 0] *= scale_x  # x
                coords[:, 1] *= scale_y  # y
                np.savetxt(txt_path, coords, fmt="%.4f")
        except Exception as e:
            print(f"    Warning: failed to resize coords in {txt_path}: {e}")


def run_pipeline(args):
    python_exe = args.python_exe

    for d in (args.result_root, args.collect_dir, args.txt_dir, args.gt_dir, args.temp_root):
        os.makedirs(d, exist_ok=True)

    for i in range(1, args.num_iterations + 1):
        idx_name = f"idx_{i}"

        final_dest_dir = os.path.join(args.result_root, idx_name)
        os.makedirs(final_dest_dir, exist_ok=True)

        print(f"\n{'=' * 20} Processing batch: {idx_name} {'=' * 20}")

        # ---- Step 1: simulate a vessel graph with main.py in a temp directory
        temp_run_name = "temp_run_buffer"
        generated_am_path = os.path.join(
            args.temp_root, temp_run_name, "cco", "retina_cco.am"
        )
        cmd_main = [
            python_exe, SCRIPT_MAIN,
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

        # ---- Step 2: copy the generated .am into the batch folder
        target_am_file = os.path.join(final_dest_dir, f"retina_cco_{idx_name}.am")
        if os.path.exists(generated_am_path):
            shutil.copy2(generated_am_path, target_am_file)
        else:
            print(f"Error: could not find generated file: {generated_am_path}")
            continue

        # ---- Step 3: clean the temp run directory for the next iteration
        temp_run_dir = os.path.join(args.temp_root, temp_run_name)
        try:
            shutil.rmtree(temp_run_dir)
        except Exception as e:
            print(f"      Warning: could not clean temp dir: {e}")

        # ---- Step 4: render the graph into a mask + bifurcation coordinates
        target_png_file = os.path.join(final_dest_dir, f"mask_orig_{idx_name}.png")
        target_txt_file = os.path.join(final_dest_dir, f"mask_orig_txt_{idx_name}.txt")
        cmd_vis = [
            python_exe, SCRIPT_VIS,
            "--filepath", target_am_file,
            "--output_png", target_png_file,
            "--output_txt_path", target_txt_file,
        ]
        subprocess.run(cmd_vis, check=True, cwd=HERE)

        if not os.path.exists(target_png_file):
            print("Error: PNG not generated, skipping.")
            continue

        # ---- Optional horizontal flip (adds left/right-eye variation)
        target_png_file1 = os.path.join(final_dest_dir, f"mask_{idx_name}_1.tif")
        target_txt_file1 = os.path.join(final_dest_dir, f"mask_coordi_{idx_name}_1.txt")
        if args.flip_threshold > 0 and i >= args.flip_threshold:
            img = cv2.imread(target_png_file)
            if img is not None:
                height, width = img.shape[:2]
                img_flipped = cv2.flip(img, 1)  # horizontal mirror
                cv2.imwrite(target_png_file1, img_flipped)
                os.remove(target_png_file)

                if os.path.exists(target_txt_file):
                    try:
                        coords = np.loadtxt(target_txt_file, ndmin=2)
                        if coords.size > 0:
                            coords[:, 0] = width - coords[:, 0]
                            np.savetxt(target_txt_file1, coords, fmt="%.4f")
                            os.remove(target_txt_file)
                    except Exception as e:
                        print(f"      Warning: failed to flip coords: {e}")
            else:
                print("      Warning: failed to read image for flipping.")
        else:
            img = cv2.imread(target_png_file)
            cv2.imwrite(target_png_file1, img)
            os.remove(target_png_file)

            coords = np.loadtxt(target_txt_file, ndmin=2)
            np.savetxt(target_txt_file1, coords, fmt="%.4f")
            os.remove(target_txt_file)

        # ---- Binarise + resize mask (and coordinates) to the target size
        resize_image_and_points(
            target_png_file1, target_txt_file1,
            target_size=(args.target_size, args.target_size),
        )

        # ---- Step 5: affine transform -> second (warped) view + GT matrix
        target_png_file2 = os.path.join(final_dest_dir, f"mask_{idx_name}_2.tif")
        target_txt_file2 = os.path.join(final_dest_dir, f"mask_coordi_{idx_name}_2.txt")
        target_gt_txt = os.path.join(final_dest_dir, f"mask_{idx_name}.txt")
        cmd_aff = [
            python_exe, SCRIPT_AFF,
            "--in_png_path", target_png_file1,
            "--in_txt_path", target_txt_file1,
            "--out_png_path", target_png_file2,
            "--out_txt_path", target_txt_file2,
            "--out_gt_path", target_gt_txt,
        ]
        subprocess.run(cmd_aff, check=True, cwd=HERE)

        # ---- Step 6: restrict to FOV and filter out-of-FOV bifurcation pairs
        cmd_ops = [
            python_exe, SCRIPT_OPS,
            "--target_png_file1", target_png_file1,
            "--target_txt_file1", target_txt_file1,
            "--target_png_file2", target_png_file2,
            "--target_txt_file2", target_txt_file2,
            "--cirmask_path", args.cirmask_path,
        ]
        subprocess.run(cmd_ops, check=True, cwd=HERE)

        # ---- Collect results into the shared output directories
        for src, dst_dir, dst_name in (
            (target_png_file1, args.collect_dir, f"mask_{idx_name}_1.tif"),
            (target_txt_file1, args.txt_dir, f"mask_coordi_{idx_name}_1.txt"),
            (target_png_file2, args.collect_dir, f"mask_{idx_name}_2.tif"),
            (target_txt_file2, args.txt_dir, f"mask_coordi_{idx_name}_2.txt"),
            (target_gt_txt, args.gt_dir, f"mask_gt_{idx_name}.txt"),
        ):
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dst_dir, dst_name))
            else:
                print(f"Error: expected output missing: {src}")

        print(f"Success: batch {idx_name} finished.\n")

    print("All tasks completed.")


def create_parser():
    parser = argparse.ArgumentParser(
        description="UniVessel-label registration-data generation pipeline."
    )
    out = os.path.join(HERE, "registration_data_gen")
    parser.add_argument("--result_root", default=os.path.join(out, "masks_gen_raw_data"),
                        help="Per-batch raw outputs (one subfolder per iteration).")
    parser.add_argument("--collect_dir", default=os.path.join(out, "masks_gen"),
                        help="Collected vessel masks.")
    parser.add_argument("--txt_dir", default=os.path.join(out, "masks_txt_gen"),
                        help="Collected bifurcation coordinate files.")
    parser.add_argument("--gt_dir", default=os.path.join(out, "masks_gt"),
                        help="Collected ground-truth affine matrices.")
    parser.add_argument("--temp_root", default=os.path.join(HERE, "temp_sim_workspace"),
                        help="Scratch directory for main.py (cleaned each iteration).")
    parser.add_argument("--cirmask_path",
                        default=os.path.join(HERE, "sample_data", "mask.png"),
                        help="Circular field-of-view mask for the target modality.")
    parser.add_argument("--num_iterations", type=int, default=10,
                        help="Number of label pairs to generate.")
    parser.add_argument("--flip_threshold", type=int, default=5,
                        help="Iterations with index >= this value are horizontally "
                             "flipped. Set to 0 to disable flipping.")
    parser.add_argument("--target_size", type=int, default=2048,
                        help="Output mask resolution (square).")
    parser.add_argument("--python_exe", default="python",
                        help="Python interpreter used to run the sub-scripts.")
    return parser


if __name__ == "__main__":
    run_pipeline(create_parser().parse_args())
