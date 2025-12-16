import cv2
import torch
from torchvision import transforms
from PIL import Image
import torch.nn as nn


# CNN 모델 (학습한 것과 동일)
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


device = "cuda" if torch.cuda.is_available() else "cpu"

# 모델 로드
model = AppleCNN().to(device)
model.load_state_dict(torch.load("apple_cnn.pth", map_location=device))
model.eval()

# 이미지 변환
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

labels = ["Good Apple", "Bad Apple"]

# 테스트 영상 경로
video_path = "C:/Users/user/Desktop/applee/data/test_video.mp4"
cap = cv2.VideoCapture(video_path)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # OpenCV → PIL 변환
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img).unsqueeze(0).to(device)

    # CNN 예측
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(1).item()

    text = labels[pred]
    color = (0, 255, 0) if pred == 0 else (0, 0, 255)

    # 화면 표시
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.imshow("CNN Apple Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
