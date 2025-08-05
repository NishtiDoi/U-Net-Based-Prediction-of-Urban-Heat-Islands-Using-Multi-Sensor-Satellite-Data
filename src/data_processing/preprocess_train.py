import os
import numpy as np
import rasterio
import albumentations as A

# Define Paths
raw_tiff_dir = "D:/data/train"
output_dir = "G:/My Drive/UHI_Project_vscode/data/train_processed_d_1"
os.makedirs(output_dir, exist_ok=True)

# Data Augmentation
augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
])

def remove_outliers_iqr(data):
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return np.clip(data, lower, upper)

def minmax_scale(arr):
    return (arr - np.min(arr)) / (np.max(arr) - np.min(arr) + 1e-8)

def process_tiff(file_path, output_dir):
    # with rasterio.open(file_path) as src:
    #     all_bands = src.read()  # shape: (9, H, W)
    try:
        with rasterio.open(file_path) as src:
            bands = []

            for i in range(1, src.count + 1):
                try:
                    band = src.read(i)
                    bands.append(band)
                except Exception as band_error:
                    print(f"[❌] Error reading band {i} in {file_path}: {band_error}")
                    return  # Skip this file if any band fails

            all_bands = np.stack(bands)  # shape: (9, H, W)

        target = all_bands[0]       # MODIS_LST
        inputs = all_bands[1:9]     # 8 predictor bands

        # Clip outliers for bands EXCEPT AOD (B1) and MODIS_LST (target)
        for i in range(inputs.shape[0]):
            if i != 0:
                inputs[i] = remove_outliers_iqr(inputs[i])

        # Normalize
        inputs = np.array([minmax_scale(band) for band in inputs])
        target = minmax_scale(target)

        # Fill NaNs
        inputs = np.nan_to_num(inputs, nan=0.0)
        target = np.nan_to_num(target, nan=0.0)

        # Valid mask from AOD and LST (non-zero)
        aod_band = inputs[0]
        valid_mask = ((aod_band != 0) & (target != 0)).astype(np.float32)  # shape: (H, W)

        # Augment input, target, and mask together
        stacked = np.concatenate([inputs, target[np.newaxis, ...], valid_mask[np.newaxis, ...]], axis=0)
        augmented = augment(image=stacked.transpose(1, 2, 0))
        stacked = augmented["image"].transpose(2, 0, 1)

        inputs = stacked[:8]
        target = stacked[8:9]
        valid_mask = stacked[9:]

        # Save
        filename = os.path.splitext(os.path.basename(file_path))[0]
        np.save(os.path.join(output_dir, f"{filename}_input.npy"), inputs)
        np.save(os.path.join(output_dir, f"{filename}_target.npy"), target)
        np.save(os.path.join(output_dir, f"{filename}_mask.npy"), valid_mask)

        print(f"[✅] Processed {file_path}")

    except Exception as e:
        print(f"[❌] Skipped {file_path}: {e}")

# Run over all files
tif_files = sorted([f for f in os.listdir(raw_tiff_dir) if f.endswith(".tif")])
for tif in tif_files:
    process_tiff(os.path.join(raw_tiff_dir, tif), output_dir)

print(f"Processed {len(tif_files)} TIFF files.")



