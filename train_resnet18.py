import os
import argparse
import time
from PIL import Image
import numpy as np
from tqdm import tqdm
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models

from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
from sklearn.metrics import precision_recall_curve, average_precision_score
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI 없이 저장만
import seaborn as sns
sns.set_style("whitegrid")

# ----------------------------------------------------
# Dataset
# ----------------------------------------------------
class AppleDataset(Dataset):
    """
    folder/train, valid, test 아래에 bad/, good/ 이 존재해야 함
    이미지가 가로로 5개 패널로 붙어있는 경우 width % 5 == 0이면 왼쪽 1번 패널 자동 추출
    """
    def __init__(self, folder, transform=None, split_quadrant=True):
        self.transform = transform
        self.split_quadrant = split_quadrant
        self.samples = []
        class_map = {'bad': 0, 'good': 1}

        for cls in ['bad', 'good']:
            cls_folder = os.path.join(folder, cls)
            if not os.path.isdir(cls_folder):
                continue
            for fn in os.listdir(cls_folder):
                if fn.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(cls_folder, fn), class_map[cls]))

    def __len__(self):
        return len(self.samples)

    def _maybe_split(self, img):
        if not self.split_quadrant:
            return img

        w, h = img.size
        if w % 5 == 0:
            pw = w // 5
            return img.crop((0, 0, pw, h))
        return img

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self._maybe_split(img)
        if self.transform:
            img = self.transform(img)
        return img, label


# ----------------------------------------------------
# Train & Validate
# ----------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    preds, trues = [], []
    start_time = time.time()

    for x, y in tqdm(loader, desc="train"):
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        prob = torch.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
        pred = (prob >= 0.5).astype(int)

        preds.extend(pred.tolist())
        trues.extend(y.cpu().numpy().tolist())

    elapsed_time = time.time() - start_time
    loss_avg = total_loss / len(loader.dataset)
    p = precision_score(trues, preds, zero_division=0)
    r = recall_score(trues, preds, zero_division=0)
    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, zero_division=0)

    return loss_avg, p, r, acc, f1, elapsed_time


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    preds, trues, probs_all = [], [], []
    start_time = time.time()

    with torch.no_grad():
        for x, y in tqdm(loader, desc="valid"):
            x, y = x.to(device), y.to(device)

            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * x.size(0)

            prob = torch.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
            pred = (prob >= 0.5).astype(int)

            probs_all.extend(prob.tolist())
            preds.extend(pred.tolist())
            trues.extend(y.cpu().numpy().tolist())

    elapsed_time = time.time() - start_time
    loss_avg = total_loss / len(loader.dataset)
    p = precision_score(trues, preds, zero_division=0)
    r = recall_score(trues, preds, zero_division=0)
    acc = accuracy_score(trues, preds)
    f1 = f1_score(trues, preds, zero_division=0)

    precision, recall, _ = precision_recall_curve(trues, probs_all)
    ap = average_precision_score(trues, probs_all)

    return loss_avg, p, r, acc, f1, precision, recall, ap, trues, probs_all, elapsed_time


# ----------------------------------------------------
# Model
# ----------------------------------------------------
def make_model(num_classes=2, pretrained=True):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    return model


# ----------------------------------------------------
# Visualization
# ----------------------------------------------------
def plot_metrics_history(history, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history['train_acc']) + 1)
    
    # 1. 메트릭 시간 그래프 (정밀도, 재현율, 정확도, F1)
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Training Metrics Over Time', fontsize=16, fontweight='bold')
    
    # Accuracy
    axes[0, 0].plot(epochs, history['train_acc'], 'o-', label='Train', color='#2E86AB', linewidth=2, markersize=6)
    axes[0, 0].plot(epochs, history['val_acc'], 's-', label='Validation', color='#A23B72', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Accuracy', fontsize=12)
    axes[0, 0].set_title('Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # Precision
    axes[0, 1].plot(epochs, history['train_precision'], 'o-', label='Train', color='#F18F01', linewidth=2, markersize=6)
    axes[0, 1].plot(epochs, history['val_precision'], 's-', label='Validation', color='#C73E1D', linewidth=2, markersize=6)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Precision', fontsize=12)
    axes[0, 1].set_title('Precision Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 1)
    
    # Recall
    axes[1, 0].plot(epochs, history['train_recall'], 'o-', label='Train', color='#6A994E', linewidth=2, markersize=6)
    axes[1, 0].plot(epochs, history['val_recall'], 's-', label='Validation', color='#BC4749', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Recall', fontsize=12)
    axes[1, 0].set_title('Recall Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim(0, 1)
    
    # F1 Score
    axes[1, 1].plot(epochs, history['train_f1'], 'o-', label='Train', color='#9B59B6', linewidth=2, markersize=6)
    axes[1, 1].plot(epochs, history['val_f1'], 's-', label='Validation', color='#E74C3C', linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('F1 Score', fontsize=12)
    axes[1, 1].set_title('F1 Score Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'metrics_over_time.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Loss 그래프
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#3498DB', linewidth=2, markersize=6)
    ax.plot(epochs, history['val_loss'], 's-', label='Validation Loss', color='#E67E22', linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Loss Over Time', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_over_time.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Average Precision 그래프
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history['val_ap'], 'o-', label='Average Precision', color='#16A085', linewidth=2, markersize=8)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Average Precision', fontsize=12)
    ax.set_title('Average Precision Over Time', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ap_over_time.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. 종합 메트릭 비교 바 차트
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(epochs))
    width = 0.35
    
    metrics_train = [history['train_acc'], history['train_precision'], 
                     history['train_recall'], history['train_f1']]
    metrics_val = [history['val_acc'], history['val_precision'], 
                   history['val_recall'], history['val_f1']]
    
    # 마지막 epoch의 값들
    final_train = [m[-1] for m in metrics_train]
    final_val = [m[-1] for m in metrics_val]
    
    labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    x_pos = np.arange(len(labels))
    
    bars1 = ax.bar(x_pos - width/2, final_train, width, label='Train', color='#3498DB', alpha=0.8)
    bars2 = ax.bar(x_pos + width/2, final_val, width, label='Validation', color='#E74C3C', alpha=0.8)
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Final Metrics Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # 값 표시
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'final_metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_pr_curves(pr_curves, save_dir="results"):
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(pr_curves)))
    
    for idx, (epoch, precision, recall, ap) in enumerate(pr_curves):
        ax.plot(recall, precision, label=f'Epoch {epoch} (AP={ap:.4f})', 
               linewidth=2, color=colors[idx], alpha=0.7)
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves Over Epochs', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'pr_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()


# ----------------------------------------------------
# Main
# ----------------------------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"PyTorch Version: {torch.__version__}")

    train_tf = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_ds = AppleDataset(os.path.join(args.data_dir, "train"), train_tf, args.split_quadrant)
    val_ds = AppleDataset(os.path.join(args.data_dir, "valid"), val_tf, args.split_quadrant)
    test_ds = AppleDataset(os.path.join(args.data_dir, "test"), val_tf, args.split_quadrant)

    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = make_model(pretrained=args.pretrained).to(device)

    labels = [lab for _, lab in train_ds.samples]
    ct = np.bincount(labels, minlength=2).astype(np.float32)
    class_w = torch.tensor((1.0 / (ct + 1e-6)), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # 학습 히스토리 저장
    history = {
        'train_loss': [], 'train_acc': [], 'train_precision': [], 'train_recall': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_precision': [], 'val_recall': [], 'val_f1': [], 'val_ap': [],
        'train_time': [], 'val_time': []
    }
    pr_curves = []

    best_f1 = 0.0
    os.makedirs("results", exist_ok=True)

    print("\n" + "="*60)
    print("Training Started")
    print("="*60)

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        tr_loss, tr_p, tr_r, tr_acc, tr_f1, tr_time = train_one_epoch(
            model, train_loader, criterion, optimizer, device)
        v_loss, v_p, v_r, v_acc, v_f1, v_prec, v_rec, v_ap, _, _, v_time = validate(
            model, val_loader, criterion, device)

        # 히스토리 저장
        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['train_precision'].append(tr_p)
        history['train_recall'].append(tr_r)
        history['train_f1'].append(tr_f1)
        history['train_time'].append(tr_time)
        
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)
        history['val_precision'].append(v_p)
        history['val_recall'].append(v_r)
        history['val_f1'].append(v_f1)
        history['val_ap'].append(v_ap)
        history['val_time'].append(v_time)
        
        pr_curves.append((epoch, v_prec, v_rec, v_ap))

        print(f"\nTrain - Loss: {tr_loss:.4f} | P:{tr_p:.4f} R:{tr_r:.4f} Acc:{tr_acc:.4f} F1:{tr_f1:.4f} | Time: {tr_time:.2f}s")
        print(f"Val   - Loss: {v_loss:.4f} | P:{v_p:.4f} R:{v_r:.4f} Acc:{v_acc:.4f} F1:{v_f1:.4f} AP:{v_ap:.4f} | Time: {v_time:.2f}s")

        scheduler.step(v_loss)

        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save(model.state_dict(), args.checkpoint)
            print(f"[OK] Best model saved (F1: {best_f1:.4f})")

    # ---------------- Test ----------------
    print(f"\n{'='*60}")
    print("Testing on Test Set")
    print(f"{'='*60}")
    model.load_state_dict(torch.load(args.checkpoint))
    _, tp, tr, ta, tf1, tprec, trec, tap, _, _, _ = validate(model, test_loader, criterion, device)
    print(f"Test - P:{tp:.4f} R:{tr:.4f} Acc:{ta:.4f} F1:{tf1:.4f} AP:{tap:.4f}")

    # ---------------- 시각화 ----------------
    print(f"\n{'='*60}")
    print("Generating Visualizations")
    print(f"{'='*60}")
    plot_metrics_history(history, save_dir="results")
    plot_pr_curves(pr_curves, save_dir="results")
    
    # 히스토리 JSON 저장
    with open("results/training_history.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.items()}, f, indent=2)
    
    print("[OK] All visualizations saved to 'results/' directory")
    print(f"[OK] Training history saved to 'results/training_history.json'")


# ----------------------------------------------------
# Argument Parser
# ----------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ResNet-18 Apple Quality Classification")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--checkpoint", type=str, default="resnet18_apple_best.pth", help="Checkpoint path")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained weights")
    parser.add_argument("--split_quadrant", action="store_true", help="Split quadrant images")
    args = parser.parse_args()
    
    main(args)


