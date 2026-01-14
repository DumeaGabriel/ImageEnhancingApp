import os
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms


# Define the CNN model architecture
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


def restore_image(model_path, image_path):
    model = SimpleCNN()
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(model_path))
    else:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

    image = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    image_tensor = transform(image).unsqueeze(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        restored_image_tensor = model(image_tensor)
    restored_image = transforms.ToPILImage()(restored_image_tensor.squeeze(0).cpu())
    restored_image.save('debug_restored_image.png')
    return restored_image


def enhance_image(model_path, image_path):
    restored_image = restore_image(model_path, image_path)
    restored_image_np = np.array(restored_image)
    print(f"Restored image shape: {restored_image_np.shape}")
    print(f"Restored image range: {restored_image_np.min()} - {restored_image_np.max()}")

    if restored_image_np.max() <= 1.0:
        restored_image_np = (restored_image_np * 255).astype(np.uint8)
    restored_image_pil = Image.fromarray(restored_image_np)
    image_dir, image_filename = os.path.split(image_path)
    save_path = os.path.join("./", "temp_image.jpg")
    restored_image_pil.save(save_path)

    return save_path
