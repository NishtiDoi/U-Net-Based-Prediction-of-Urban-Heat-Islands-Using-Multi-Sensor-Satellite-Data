
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from resnet_unet.dataset import UHIDataset
from resnet_unet.model import ResNetUNet
import torch.nn.functional as F
import math

train_dir = "data/train_processed_d"
val_dir = "data/val_processed_d"
batch_size = 8
epochs = 30
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = UHIDataset(train_dir)
val_dataset = UHIDataset(val_dir)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = ResNetUNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5, verbose=True)

def compute_metrics(outputs, targets, mask):
    valid_pixels = (mask > 0)
    if valid_pixels.sum() == 0:
        print("[⚠️] Warning: No valid pixels in mask")
        return 0.0, 0.0, 0.0

    outputs = outputs[valid_pixels]
    targets = targets[valid_pixels]

    mse = F.mse_loss(outputs, targets).item()
    mae = F.l1_loss(outputs, targets).item()
    r2_score = 1 - torch.sum((outputs - targets) ** 2) / (torch.sum((targets - targets.mean()) ** 2) + 1e-8)

    if math.isnan(mse) or math.isnan(mae) or math.isnan(r2_score.item()):
        print("[❌] NaNs found in metrics")

    return mse, mae, r2_score.item()

for epoch in range(epochs):
    model.train()
    train_loss, train_mse, train_mae, train_r2 = 0.0, 0.0, 0.0, 0.0

    for step, (inputs, targets, masks) in enumerate(train_loader):
        inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)

        if torch.isnan(outputs).any():
            print(f"[❌] NaNs in model output at step {step}")

        loss = F.mse_loss(outputs * masks, targets * masks, reduction='sum') / (masks.sum() + 1e-8)
        if torch.isnan(loss):
            print(f"[❌] Loss is NaN at step {step}, skipping...")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        mse, mae, r2 = compute_metrics(outputs, targets, masks)
        train_loss += loss.item()
        train_mse += mse
        train_mae += mae
        train_r2 += r2

    model.eval()
    val_loss, val_mse, val_mae, val_r2 = 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for step, (inputs, targets, masks) in enumerate(val_loader):
            inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
            outputs = model(inputs)
            loss = F.mse_loss(outputs * masks, targets * masks, reduction='sum') / (masks.sum() + 1e-8)

            if torch.isnan(loss):
                print(f"[❌] Val Loss is NaN at step {step}, skipping...")
                continue

            mse, mae, r2 = compute_metrics(outputs, targets, masks)
            val_loss += loss.item()
            val_mse += mse
            val_mae += mae
            val_r2 += r2

    print(f"Epoch [{epoch+1}/{epochs}] | "
          f"Train Loss: {train_loss/len(train_loader):.4f}, "
          f"MSE: {train_mse/len(train_loader):.4f}, "
          f"MAE: {train_mae/len(train_loader):.4f}, "
          f"R²: {train_r2/len(train_loader):.4f} || "
          f"Val Loss: {val_loss/len(val_loader):.4f}, "
          f"MSE: {val_mse/len(val_loader):.4f}, "
          f"MAE: {val_mae/len(val_loader):.4f}, "
          f"R²: {val_r2/len(val_loader):.4f}")

    scheduler.step(val_loss)

torch.save(model.state_dict(), "uhi_model.pth")
print("✅ Model saved successfully!")




# import torch
# import torch.nn as nn
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from dataset import UHIDataset
# from model import ResNetUNet
# import torch.nn.functional as F

# # Define paths
# train_dir = "data/train_cl"
# val_dir = "data/val_cl"
# batch_size = 8
# epochs = 30
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Load datasets
# train_dataset = UHIDataset(train_dir)
# val_dataset = UHIDataset(val_dir)
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# # Initialize model, loss, and optimizer
# model = ResNetUNet().to(device)
# criterion = nn.MSELoss()
# optimizer = optim.Adam(model.parameters(), lr=1e-5)
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5, verbose=True)
# target_size = (112, 135)

# # Function to compute additional metrics
# def compute_metrics(outputs, targets):
#     mse = torch.mean((outputs - targets) ** 2).item()
#     mae = torch.mean(torch.abs(outputs - targets)).item()
    
#     # R² Score Calculation
#     target_mean = torch.mean(targets)
#     ss_total = torch.sum((targets - target_mean) ** 2)
#     ss_residual = torch.sum((targets - outputs) ** 2)
#     r2_score = max(1 - (ss_residual / ss_total).item(), 0.0)


#     return mse, mae, r2_score

# # Training loop
# for epoch in range(epochs):
#     model.train()
#     train_loss, train_mse, train_mae, train_r2 = 0.0, 0.0, 0.0, 0.0

#     for inputs, targets in train_loader:
#         inputs, targets = inputs.to(device), targets.to(device)

#         # Replace NaN values if they exist
#         inputs = torch.nan_to_num(inputs, nan=0.0, posinf=1.0, neginf=-1.0)
#         targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=-1.0)

#         optimizer.zero_grad()
#         outputs = model(inputs)

#         # Clamp outputs to avoid extreme values
#         outputs = torch.clamp(outputs, min=-50, max=50)

#         loss = criterion(outputs, targets)
#         loss.backward()

#         # Apply gradient clipping
#         torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

#         optimizer.step()

#         # Compute additional metrics
#         mse, mae, r2 = compute_metrics(outputs, targets)
#         train_loss += loss.item()
#         train_mse += mse
#         train_mae += mae
#         #train_r2 += r2
#         print(f"Epoch [{epoch+1}/{epochs}], Loss: {train_loss/len(train_loader):.4f}, "
#           f"MSE: {train_mse/len(train_loader):.4f}, MAE: {train_mae/len(train_loader):.4f}, "
#           )

#     # Validation step
#     model.eval()
#     val_loss, val_mse, val_mae, val_r2 = 0.0, 0.0, 0.0, 0.0

#     with torch.no_grad():
#         for inputs, targets in val_loader:
#             inputs, targets = inputs.to(device), targets.to(device)
#             # Replace NaN values if they exist in inputs or targets
#             inputs = torch.nan_to_num(inputs, nan=0.0, posinf=1.0, neginf=-1.0)
#             targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=-1.0)
#             optimizer.zero_grad()

#             outputs = model(inputs)
#             # Replace NaN values in outputs
#             outputs = torch.nan_to_num(outputs, nan=0.0, posinf=1.0, neginf=-1.0)

#         # Clamp outputs to avoid extreme values
#             outputs = torch.clamp(outputs, min=-50, max=50)
#             #outputs = inverse_transform(outputs)
#             loss = criterion(outputs, targets)

#             # Compute additional metrics
#             mse, mae, r2 = compute_metrics(outputs, targets)
#             val_loss += loss.item()
#             val_mse += mse
#             val_mae += mae
#             #val_r2 += r2
#             print(f"Epoch [{epoch+1}/{epochs}], Loss: {val_loss/len(val_loader):.4f}, "
#             f"MSE: {val_mse/len(val_loader):.4f}, MAE: {val_mae/len(val_loader):.4f}, "
#             )
#     # Print metrics per epoch
#     print(f"Epoch [{epoch+1}/{epochs}] - "
#           f"Train Loss: {train_loss/len(train_loader):.4f}, "
#           f"Train MSE: {train_mse/len(train_loader):.4f}, "
#           f"Train MAE: {train_mae/len(train_loader):.4f}, "
#             "|"
#           f"Val Loss: {val_loss/len(val_loader):.4f}, "
#           f"Val MSE: {val_mse/len(val_loader):.4f}, "
#           f"Val MAE: {val_mae/len(val_loader):.4f}, "
#           )
    
#     scheduler.step(val_loss)

# # Save trained model
# torch.save(model.state_dict(), "uhi_model.pth")
# print("Model saved successfully!")
