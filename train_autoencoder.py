import os
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# =========================
# DATASET
# =========================
class BillDataset(Dataset):
    def __init__(self, folder):
        self.folder = folder

        # ✅ FIX: support all image formats including TIFF
        self.files = [
            f for f in os.listdir(folder)
            if f.lower().endswith(
                ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
            )
        ]

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

        print("\n================================")
        print(f"Folder: {folder}")
        print(f"Found {len(self.files)} images")
        print("================================\n")

        if len(self.files) == 0:
            raise ValueError(
                "No images found! Check folder path or file extensions."
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder, self.files[idx])

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Skipping corrupted file: {img_path}")
            return self.__getitem__((idx + 1) % len(self.files))

        img = self.transform(img)
        return img


# =========================
# AUTOENCODER MODEL
# =========================
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 2, stride=2),
            nn.ReLU(),

            nn.ConvTranspose2d(16, 3, 2, stride=2),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


# =========================
# PATH
# =========================
DATASET_PATH = r"C:\Users\Lenovo\Desktop\Vedanta_Billsdata"

dataset = BillDataset(DATASET_PATH)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)


# =========================
# TRAINING SETUP
# =========================
model = AutoEncoder()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 20

print("\nTraining Started...\n")


# =========================
# TRAIN LOOP
# =========================
for epoch in range(EPOCHS):

    running_loss = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for imgs in pbar:

        outputs = model(imgs)

        loss = criterion(outputs, imgs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        pbar.set_postfix(loss=f"{loss.item():.5f}")

    avg_loss = running_loss / len(loader)

    print(f"\nEpoch {epoch+1} Completed | Avg Loss = {avg_loss:.5f}\n")


# =========================
# SAVE MODEL
# =========================
torch.save(model.state_dict(), "bill_encoder.pth")

print("\n================================")
print("Training Complete")
print("Model Saved: bill_encoder.pth")
print("================================\n")