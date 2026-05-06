# U-Net Based Prediction of Urban Heat Islands Using Multi-Sensor Satellite Data

This repository contains the code and implementation for the research paper on predicting Urban Heat Islands (UHI) leveraging multi-sensor satellite imagery (MODIS and Sentinel-2) through advanced Deep Learning architectures.

## Project Overview

Urban Heat Islands (UHI) are areas in a city that are significantly warmer than their surrounding rural areas due to human activities. This project aims to accurately predict UHI effects by combining spatial and temporal satellite data. We employ two primary neural network architectures implemented in PyTorch:

1. **ResNet U-Net**: A spatially-focused U-Net architecture utilizing a ResNet backbone to extract complex spatial geographical features.
2. **ConvLSTM U-Net**: A spatio-temporal architecture combining Convolutional Long Short-Term Memory (ConvLSTM) networks with U-Net to process time-series satellite data along with spatial features.

## Repository Structure

```
.
├── data/                   # Data directory (raw and processed data)
├── notebooks/              # Jupyter notebooks for data exploration and testing
│   ├── datachecking.ipynb
│   ├── modis_test.ipynb
│   ├── preprocess_checking.ipynb
│   └── sentinel2_test.ipynb
├── src/                    # Source code for the project
│   ├── data_processing/    # Scripts for downloading and preprocessing satellite data
│   │   ├── download_data.py
│   │   ├── modis_data.py
│   │   ├── sentinel2_data.py
│   │   └── preprocess_*.py
│   ├── resnet_unet/        # ResNet-UNet model, dataset, training, and evaluation
│   │   ├── model.py
│   │   ├── train.py
│   │   └── ...
│   └── convlstm_unet/      # ConvLSTM-UNet model, dataset, training, and evaluation
│       ├── model_convlstm_unet.py
│       ├── convlstm_train.py
│       └── ...
└── requirements.txt        # Python dependency list
```

## Setup & Installation

**1. Clone the repository:**
```bash
git clone https://github.com/Anushka1431/Paper_code-U-NET-BASED-PREDICTION-OF-URBAN-HEAT-ISLANDS-USING-MULTI-SENSOR-SATELLITE-DATA.git
cd Paper_code-U-NET-BASED-PREDICTION-OF-URBAN-HEAT-ISLANDS-USING-MULTI-SENSOR-SATELLITE-DATA
```

**2. Create and activate a virtual environment (optional but recommended):**
```bash
python -m venv uhi_env
source uhi_env/bin/activate  # On Windows use `uhi_env\Scripts\activate`
```

**3. Install dependencies:**
The project uses PyTorch, Earth Engine API, and other data processing tools.
```bash
pip install -r requirements.txt
```

*(Note: You will need to authenticate your Google Earth Engine account using `earthengine authenticate` if you are downloading raw data via the `earthengine-api`)*

## Usage Guide

### 1. Data Processing
Before training, data must be fetched and processed:
- Use scripts in `src/data_processing/` to pull data from Earth Engine (MODIS/Sentinel-2).
- Preprocess and structure data into tensors using `preprocess_train.py` and `preprocess_val.py`.

### 2. Exploratory Data Analysis
Check the `notebooks/` directory to visualize raw and processed data (e.g., `datachecking.ipynb`, `modis_test.ipynb`) to ensure data dimensions and qualities are consistent.

### 3. Training the Models
Navigate to the respective model directories to start training runs.

**For ResNet U-Net:**
```bash
cd src/resnet_unet
python train.py
```

**For ConvLSTM U-Net:**
```bash
cd src/convlstm_unet
python convlstm_train.py
```

### 4. Evaluation
Use the corresponding evaluation scripts (`evaluate.py` or `evaluate_convlstm.py`) to generate metrics and prediction maps based on your test set.
