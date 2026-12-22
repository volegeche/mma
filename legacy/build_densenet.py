import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import models

import albumentations as A
from albumentations.pytorch import ToTensorV2

import kagglehub

class CombinedDataset(torch.utils.data.Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label

    def __len__(self):
        return len(self.samples)
if __name__ == "__main__":
    # 下载数据集
    mma_path = kagglehub.dataset_download("mahmoudima/mma-facial-expression")
    fer_path = kagglehub.dataset_download("msambare/fer2013")

    mma_train_dir = os.path.join(mma_path, "MMAFEDB/train")
    mma_test_dir = os.path.join(mma_path, "MMAFEDB/test")
    fer_train_dir = os.path.join(fer_path, "train")
    fer_test_dir = os.path.join(fer_path, "test")

    num_epochs = 20
    batch_size = 32
    patience = 8
    lr = 1e-4
    img_size = 224
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print('Device:', device)

    # 数据增强
    train_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
        ToTensorV2()
    ])

    base_classes = sorted(os.listdir(mma_train_dir))
    label2id = {label: idx for idx, label in enumerate(base_classes)}
    id2label = {v: k for k, v in label2id.items()}

    # 获取样本
    def get_samples(root_dir):
        samples = []
        for label in os.listdir(root_dir):
            if label.startswith(".") or label not in label2id:
                continue
            label_path = os.path.join(root_dir, label)
            for fname in os.listdir(label_path):
                if fname.lower().endswith((".jpg", ".png")):
                    img_path = os.path.join(label_path, fname)
                    samples.append((img_path, label2id[label]))
        return samples

    # 数据平衡处理
    def balance_samples(samples, target_num=1000):
        label_to_samples = defaultdict(list)
        for path, label in samples:
            label_to_samples[label].append(path)

        balanced_samples = []
        for label, paths in label_to_samples.items():
            if len(paths) >= target_num:
                paths = random.sample(paths, target_num)
            else:
                paths = paths * (target_num // len(paths)) + random.sample(paths, target_num % len(paths))
            balanced_samples.extend([(path, label) for path in paths])

        random.shuffle(balanced_samples)

        # 打印每类样本数量
        counts = Counter([label for _, label in balanced_samples])
        print("\n📊 平衡后的训练集类别分布：")
        for label_id in sorted(counts):
            print(f"{id2label[label_id]:>10}: {counts[label_id]}")

        return balanced_samples

    # 训练集样本处理
    all_train_samples = balance_samples(get_samples(mma_train_dir) + get_samples(fer_train_dir), 1000)

    train_dataset = CombinedDataset(all_train_samples, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    # 验证集不需要平衡
    all_val_samples = get_samples(mma_test_dir) + get_samples(fer_test_dir)
    val_dataset = CombinedDataset(all_val_samples, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    num_classes = len(label2id)
    class_names = [label for label, _ in sorted(label2id.items(), key=lambda x: x[1])]

    # 模型定义（DenseNet121）
    model = models.densenet121(pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch} - Training"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        scheduler.step()

        model.eval()
        val_loss, correct = 0, 0
        preds, truths = [], []
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch} - Validation"):
                images, labels = images.to(device), labels.to(device)
                output = model(images)
                val_loss += criterion(output, labels).item() * images.size(0)
                pred_labels = output.argmax(dim=1)
                correct += (pred_labels == labels).sum().item()
                preds += pred_labels.cpu().tolist()
                truths += labels.cpu().tolist()

        val_loss /= len(val_dataset)
        val_acc = correct / len(val_dataset)
        print(f"✅ Epoch {epoch} completed | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_densenet_model.pth")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve == patience:
                break

    print(classification_report(truths, preds, target_names=class_names))

    cm = confusion_matrix(truths, preds)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()