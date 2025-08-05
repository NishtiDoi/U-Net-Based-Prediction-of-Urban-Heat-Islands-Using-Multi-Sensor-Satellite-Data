import os
import shutil
import numpy as np
def copy_and_fix_transposed_files(src_dir, dest_dir):
    import os, shutil, numpy as np

    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    for fname in os.listdir(src_dir):
        src_path = os.path.join(src_dir, fname)
        dest_path = os.path.join(dest_dir, fname)
        shutil.copy2(src_path, dest_path)

    print(f" Copied files from {src_dir} to {dest_dir}")

    for fname in os.listdir(dest_dir):
        if fname.endswith("_input.npy"):
            file_id = fname.replace("_input.npy", "")
            paths = {
                "input": os.path.join(dest_dir, f"{file_id}_input.npy"),
                "target": os.path.join(dest_dir, f"{file_id}_target.npy"),
                "mask": os.path.join(dest_dir, f"{file_id}_mask.npy"),
            }

            # Fix input
            arr_input = np.load(paths["input"])
            if arr_input.shape == (8, 669, 558):
                print(f" Transposing input: {file_id}")
                arr_input = arr_input.transpose(0, 2, 1)
                np.save(paths["input"], arr_input)

            # Fix target
            arr_target = np.load(paths["target"])
            if arr_target.shape == (669, 558):
                print(f" Transposing + adding channel to target: {file_id}")
                arr_target = arr_target.transpose(1, 0).reshape(1, 558, 669)
                np.save(paths["target"], arr_target)
            elif arr_target.shape == (558, 669):
                print(f" Adding channel to target: {file_id}")
                arr_target = arr_target.reshape(1, 558, 669)
                np.save(paths["target"], arr_target)
            elif arr_target.shape == (1, 669, 558):
                print(f" Transposing target: {file_id}")
                arr_target = arr_target.transpose(0, 2, 1)
                np.save(paths["target"], arr_target)

            # Fix mask
            arr_mask = np.load(paths["mask"])
            if arr_mask.shape == (669, 558):
                print(f" Transposing + adding channel to mask: {file_id}")
                arr_mask = arr_mask.transpose(1, 0).reshape(1, 558, 669)
                np.save(paths["mask"], arr_mask)
            elif arr_mask.shape == (558, 669):
                print(f" Adding channel to mask: {file_id}")
                arr_mask = arr_mask.reshape(1, 558, 669)
                np.save(paths["mask"], arr_mask)
            elif arr_mask.shape == (1, 669, 558):
                print(f" Transposing mask: {file_id}")
                arr_mask = arr_mask.transpose(0, 2, 1)
                np.save(paths["mask"], arr_mask)


#N here put the inpput directory and then output in the working space (runtime one) 
copy_and_fix_transposed_files(
    "/kaggle/input/uhi-data/train_processed_d/train_processed_d",
    "/kaggle/working/train_processed_d"
)
copy_and_fix_transposed_files(
    "/kaggle/input/uhi-data/val_processed_d/val_processed_d",
    "/kaggle/working/val_processed_d"
)
copy_and_fix_transposed_files(
    "/kaggle/input/uhi-data/test_processed_d/test_processed_d",
    "/kaggle/working/test_processed_d"
)

train_dir = "/kaggle/working/train_processed_d"
val_dir = "/kaggle/working/val_processed_d"
test_dir = "/kaggle/working/test_processed_d"
