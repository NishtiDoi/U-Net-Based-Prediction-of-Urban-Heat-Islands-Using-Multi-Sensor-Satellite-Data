import os
import numpy as np
import rasterio

# Define Paths
raw_tiff_dir = "D:/data/test_raw_d"  # Adjust path if needed
output_dir = "D:/data/test_processed_d2"
os.makedirs(output_dir, exist_ok=True)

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
    try:
        with rasterio.open(file_path) as src:
            bands = []
            for i in range(1, src.count + 1):
                try:
                    band = src.read(i)
                    bands.append(band)
                except Exception as band_error:
                    print(f"[❌] Error reading band {i} in {file_path}: {band_error}")
                    return  # Skip this file if a band fails

            all_bands = np.stack(bands)  # shape: (9, H, W)

        target = all_bands[0]       # MODIS_LST
        inputs = all_bands[1:9]     # 8 predictor bands

        # Clip outliers for bands EXCEPT AOD (B1) and MODIS_LST (target)
        for i in range(inputs.shape[0]):
            if i != 0:
                inputs[i] = remove_outliers_iqr(inputs[i])

        # Normalize
        inputs = np.array([minmax_scale(band) for band in inputs])
        target_min, target_max = np.min(target), np.max(target)
        target_norm = (target - target_min) / (target_max - target_min + 1e-8)

        # Fill NaNs
        inputs = np.nan_to_num(inputs, nan=0.0)
        target_norm = np.nan_to_num(target_norm, nan=0.0)

        # Valid mask from AOD and LST (non-zero)
        aod_band = inputs[0]
        valid_mask = ((aod_band != 0) & (target_norm != 0)).astype(np.float32)

        # Save
        filename = os.path.splitext(os.path.basename(file_path))[0]
        np.save(os.path.join(output_dir, f"{filename}_input.npy"), inputs)
        np.save(os.path.join(output_dir, f"{filename}_target.npy"), target_norm)
        np.save(os.path.join(output_dir, f"{filename}_mask.npy"), valid_mask)
        np.save(os.path.join(output_dir, f"{filename}_minmax.npy"), np.array([target_min, target_max]))

        print(f"[✅] Processed {file_path}")

    except Exception as e:
        print(f"[❌] Skipped {file_path}: {e}")

# Run over all files
tif_files = sorted([f for f in os.listdir(raw_tiff_dir) if f.endswith(".tif")])
for tif in tif_files:
    process_tiff(os.path.join(raw_tiff_dir, tif), output_dir)

print(f"Processed {len(tif_files)} TIFF files in '{output_dir}'")
