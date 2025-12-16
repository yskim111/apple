import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"

# 데이터 경로 설정
data_path = "C:/Users/user/Desktop/applee/data"

# 이미지 변환
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# good/bad 자동 라벨링
dataset = datasets.ImageFolder(data_path, transform=transform)
dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

# CNN 모델 정의
class AppleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 32 * 32, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 모델, 손실함수, 최적화
model = AppleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# 학습
epochs = 8
for epoch in range(epochs):
    total_loss = 0
    correct = 0
    
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()

    acc = correct / len(dataset)
    print(f"[Epoch {epoch+1}] Loss: {total_loss:.4f}, Acc: {acc:.4f}")

# 학습 완료 후 모델 저장
torch.save(model.state_dict(), "apple_cnn.pth")
print("✔ CNN 학습 완료! → apple_cnn.pth 저장됨")

# ===============================
# 학습 후 성능 지표 계산 + 그래프
# ===============================

# 평가 모드
model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        preds = outputs.argmax(1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# 지표 계산
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='binary')
rec = recall_score(y_true, y_pred, average='binary')
f1 = f1_score(y_true, y_pred, average='binary')

print("\n==== CNN 모델 평가 결과 ====")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")

# 그래프 시각화
metrics = [acc, prec, rec, f1]
names = ["Accuracy", "Precision", "Recall", "F1-score"]

plt.figure(figsize=(8,5))
plt.bar(names, metrics, color=['skyblue', 'orange', 'green', 'red'])
plt.ylim(0, 1)
for i, v in enumerate(metrics):
    plt.text(i, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
plt.title("CNN Model Evaluation Metrics")
plt.show()
