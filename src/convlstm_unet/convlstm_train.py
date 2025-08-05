import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from convlstm_unet.dataset_convlstm import UHITemporalDataset
from convlstm_unet.model_convlstm_unet import ConvLSTMUNet
import math

train_dir = "data/train_processed_d"
val_dir = "data/val_processed_d"
batch_size = 8
epochs = 30
sequence_length = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = UHITemporalDataset(train_dir, sequence_length)
val_dataset = UHITemporalDataset(val_dir, sequence_length)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

model = ConvLSTMUNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, verbose=True)

def compute_metrics(outputs, targets, mask):
    valid = mask > 0
    outputs, targets = outputs[valid], targets[valid]
    mse = F.mse_loss(outputs, targets).item()
    mae = F.l1_loss(outputs, targets).item()
    r2 = 1 - torch.sum((outputs - targets)**2) / (torch.sum((targets - targets.mean())**2) + 1e-8)
    return mse, mae, r2.item()

for epoch in range(epochs):
    model.train()
    for step, (inputs, targets, masks) in enumerate(train_loader):
        inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = F.mse_loss(outputs * masks, targets * masks, reduction='sum') / (masks.sum() + 1e-8)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, targets, masks in val_loader:
            inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
            outputs = model(inputs)
            loss = F.mse_loss(outputs * masks, targets * masks, reduction='sum') / (masks.sum() + 1e-8)
            val_loss += loss.item()

    print(f"Epoch {epoch+1}: Val Loss: {val_loss / len(val_loader):.4f}")
    scheduler.step(val_loss)

torch.save(model.state_dict(), "uhi_convlstm_model.pth")
print("✅ ConvLSTM U-Net model saved successfully.")
