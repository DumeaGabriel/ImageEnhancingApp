import os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, damaged_paths, target_paths, transform=None):
        self.damaged_paths = damaged_paths
        self.target_paths = target_paths
        self.transform = transform

    def __len__(self):
        return len(self.damaged_paths)

    def __getitem__(self, idx):
        damaged_image = Image.open(self.damaged_paths[idx]).convert('RGB')
        target_image = Image.open(self.target_paths[idx]).convert('RGB')

        if self.transform:
            damaged_image = self.transform(damaged_image)
            target_image = self.transform(target_image)

        return damaged_image, target_image

damaged_image_dir = r'D:\Licenta\ProiectLicenta\damaged_images'
target_image_dir = r'D:\Licenta\ProiectLicenta\input_dataset\set1\0001000'

damaged_image_paths = [os.path.join(damaged_image_dir, f) for f in os.listdir(damaged_image_dir) if f.endswith('.png')]
target_image_paths = [os.path.join(target_image_dir, f) for f in os.listdir(target_image_dir) if f.endswith('.png')]

if len(damaged_image_paths) == 0 or len(target_image_paths) == 0:
    raise ValueError("No damaged iamge loaded.")

if len(damaged_image_paths) != len(target_image_paths):
    raise ValueError("The number of damaged images and target images must be the same.")

# Split the dataset into training and validation sets
train_damaged_paths, val_damaged_paths, train_target_paths, val_target_paths = train_test_split(
    damaged_image_paths, target_image_paths, test_size=0.2, random_state=42
)

# Define transforms
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_dataset = ImageDataset(train_damaged_paths, train_target_paths, transform=transform)
val_dataset = ImageDataset(val_damaged_paths, val_target_paths, transform=transform)

print(f'Number of images in the training dataset: {len(train_dataset)}')
print(f'Number of images in the validation dataset: {len(val_dataset)}')

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# Define the model
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

model = SimpleCNN()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
num_epochs = 50
for epoch in range(num_epochs):
    print(f"Started training epoch number {epoch+1}")
    model.train()
    train_loss = 0
    for images, targets in train_loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        loss = criterion(outputs, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    val_loss = 0
    model.eval()
    with torch.no_grad():
        for images, targets in val_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            val_loss += loss.item()

    print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}')

torch.save(model.state_dict(), 'simple_cnn_model.pth')
print("Model saved.")

# Calculate the overall accuracy (using MSE and PSNR)
def calculate_psnr(mse, max_pixel_value=1.0):
    if mse == 0:
        return float('inf')
    return 20 * np.log10(max_pixel_value) - 10 * np.log10(mse)

# Calculate validation MSE and PSNR
model.eval()
val_mse = 0
with torch.no_grad():
    for images, targets in val_loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        mse = criterion(outputs, targets).item()
        val_mse += mse

val_mse /= len(val_loader)
val_psnr = calculate_psnr(val_mse)

print(f'Overall Validation MSE: {val_mse:.4f}')
print(f'Overall Validation PSNR: {val_psnr:.2f} dB')
