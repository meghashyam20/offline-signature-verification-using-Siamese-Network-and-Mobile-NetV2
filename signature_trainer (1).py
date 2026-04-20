import os
import glob
import random
from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import numpy as np

# -------------------------
# 1. Dataset Generation
# -------------------------
def create_signature_pairs(root_dir, num_pairs=2000):
    """
    Scrapes the dataset directory to create a list of (img1_path, img2_path, label)
    Label: 1.0 = Genuine Pair, 0.0 = Forged Pair
    """
    all_dirs = os.listdir(root_dir)
    genuine_dirs = [d for d in all_dirs if not d.endswith('_forg') and os.path.isdir(os.path.join(root_dir, d))]
    
    pairs = []
    half = num_pairs // 2
    
    # 1. Genuine pairs
    for _ in range(half):
        person = random.choice(genuine_dirs)
        genuine_path = os.path.join(root_dir, person)
        images = glob.glob(os.path.join(genuine_path, "*.jpg"))
        if len(images) >= 2:
            img1, img2 = random.sample(images, 2)
            pairs.append((img1, img2, 1.0))

    # 2. Forged pairs
    for _ in range(num_pairs - half):
        person = random.choice(genuine_dirs)
        genuine_path = os.path.join(root_dir, person)
        forged_path = os.path.join(root_dir, f"{person}_forg")
        
        gen_images = glob.glob(os.path.join(genuine_path, "*.jpg"))
        forg_images = glob.glob(os.path.join(forged_path, "*.jpg"))
        
        if gen_images and forg_images:
            img1 = random.choice(gen_images)
            img2 = random.choice(forg_images)
            pairs.append((img1, img2, 0.0))
            
    random.shuffle(pairs)
    return pairs

class SignatureDataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)
        
    def __getitem__(self, idx):
        img1_path, img2_path, label = self.pairs[idx]
        
        img1 = Image.open(img1_path).convert('L')
        img2 = Image.open(img2_path).convert('L')
        
        img1 = ImageOps.invert(img1)
        img2 = ImageOps.invert(img2)
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
        return img1, img2, torch.tensor([label], dtype=torch.float32)

# -------------------------
# 2. Model Architecture
# -------------------------
class SiameseNetwork(nn.Module):
    def __init__(self, embedding_dim=256):
        super(SiameseNetwork, self).__init__()
        # CHANGED TO MOBILENET V2 FOR MAXIMUM CPU/LAPTOP SPEED
        self.mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Modify the first conv layer to accept 1-channel grayscale
        original_conv = self.mobilenet.features[0][0]
        self.mobilenet.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.mobilenet.features[0][0].weight.data = original_conv.weight.data.mean(dim=1, keepdim=True)
        
        # Grab the in_features of the final classifier layer
        num_ftrs = self.mobilenet.classifier[1].in_features
        # Replace the entire classifier with an Identity
        self.mobilenet.classifier = nn.Identity()
        
        self.fc_embed = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim)
        )
        
    def forward_once(self, x):
        features = self.mobilenet(x)
        embedding = self.fc_embed(features)
        return embedding

    def forward(self, input1, input2):
        output1 = self.forward_once(input1)
        output2 = self.forward_once(input2)
        return output1, output2

# -------------------------
# 3. Loss Function
# -------------------------
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = nn.functional.pairwise_distance(output1, output2, keepdim=True)
        loss_contrastive = torch.mean((label) * torch.pow(euclidean_distance, 2) +
                                      (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        return loss_contrastive, euclidean_distance

# -------------------------
# 4. Training and Evaluation
# -------------------------
def main():
    print("--- Starting Fast Signature Verification Pipeline ---")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Hardware selected: {device}")
    
    # HYPERPARAMETERS
    BATCH_SIZE = 32 # Increased to process more images in parallel!
    EPOCHS = 10
    LR = 0.001
    DATASET_PATH = r"C:\Users\sowmy\Downloads\signature dataset\extract"
    NUM_PAIRS = 2000
    THRESHOLD = 1.0 # If Siamese Euclidean distance < 1.0, predict Genuine!
    
    img_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    print("[*] Scraping dataset and generating pairs...")
    all_pairs = create_signature_pairs(DATASET_PATH, num_pairs=NUM_PAIRS)
    
    # SPLIT: 80% Train, 20% Validation
    split_idx = int(0.8 * len(all_pairs))
    train_pairs, val_pairs = all_pairs[:split_idx], all_pairs[split_idx:]
    print(f"[*] Training Pairs:   {len(train_pairs)}")
    print(f"[*] Validation Pairs: {len(val_pairs)}")
    
    train_dataset = SignatureDataset(train_pairs, transform=img_transforms)
    val_dataset = SignatureDataset(val_pairs, transform=img_transforms)
    
    # SPEED OPTIMIZATION: num_workers=4 tells PyTorch to load images in parallel CPU threads!
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    print("[*] Initializing Ultra-Fast MobileNet V2 Siamese Model...")
    model = SiameseNetwork(embedding_dim=256).to(device)
    
    criterion = ContrastiveLoss(margin=2.0)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    # Tracking metrics for graphs
    history_train_loss = []
    history_val_acc = []
    
    print("\n================== BEGIN TRAINING ==================")
    for epoch in range(EPOCHS):
        # 1. TRAIN PHASE
        model.train()
        total_train_loss = 0.0
        
        for batch_idx, (img1, img2, label) in enumerate(train_loader):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            
            optimizer.zero_grad()
            output1, output2 = model(img1, img2)
            loss, _ = criterion(output1, output2, label)
            
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        history_train_loss.append(avg_train_loss)
        
        # 2. VALIDATION PHASE (Metrics Calculation)
        model.eval()
        total_val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for img1, img2, label in val_loader:
                img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                
                output1, output2 = model(img1, img2)
                loss, distances = criterion(output1, output2, label)
                total_val_loss += loss.item()
                
                # Accuracy mapping: distance < THRESHOLD -> Genuine (1), else Forged (0)
                preds = (distances < THRESHOLD).float()
                
                all_preds.extend(preds.cpu().numpy().flatten())
                all_labels.extend(label.cpu().numpy().flatten())
                
        avg_val_loss = total_val_loss / len(val_loader)
        val_acc = accuracy_score(all_labels, all_preds) * 100.0
        history_val_acc.append(val_acc)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")
        scheduler.step()
        
    print("================== TRAINING COMPLETE ==================\n")
    
    print("[*] Generating Graphical Analysis...")
    
    # A. Plotting Loss & Accuracy History
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(range(1, EPOCHS+1), history_train_loss, marker='o', color='purple', label='Train Loss')
    plt.title('Training Loss Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Contrastive Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.subplot(1, 2, 2)
    plt.plot(range(1, EPOCHS+1), history_val_acc, marker='o', color='teal', label='Val Accuracy')
    plt.title('Validation Accuracy Over Time')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    loss_path = "training_history.png"
    plt.savefig(loss_path, dpi=300)
    plt.close()
    print(f"  --> Saved: '{loss_path}'")
    
    # B. Plotting Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Forged (0)', 'Genuine (1)'])
    
    fig, ax = plt.subplots(figsize=(6,6))
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    plt.title(f"Final Validation Confusion Matrix\nAccuracy: {history_val_acc[-1]:.2f}%")
    
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"  --> Saved: '{cm_path}'")
    
    # Save Model Weights
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/siamese_mobilenet_v2.pth')
    print("[*] Model weights securely saved to checkpoints folder.")
    print("\n[+] DONE! You can now view your accuracy metrics in 'training_history.png' and 'confusion_matrix.png'.")

if __name__ == '__main__':
    main()
