"""
사과 품질 분류 GUI 애플리케이션
이미지 및 동영상 실시간 분류 지원
"""
import sys
import os
import cv2
import numpy as np
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from datetime import datetime
import json

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:
    print("tkinter가 설치되지 않았습니다. GUI를 사용할 수 없습니다.")
    sys.exit(1)


class AppleQualityClassifier:
    """사과 품질 분류 모델 클래스"""
    
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(model_path)
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.class_names = ['Bad (불량)', 'Good (양품)']
        
    def _load_model(self, model_path):
        """모델 로드"""
        model = models.resnet18(weights=None)
        in_f = model.fc.in_features
        model.fc = nn.Linear(in_f, 2)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        model = model.to(self.device)
        return model
    
    def predict(self, image):
        """
        이미지 분류
        
        Args:
            image: PIL Image 또는 numpy array
            
        Returns:
            dict: {'class': str, 'confidence': float, 'probabilities': list}
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # 전처리
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 추론
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            predicted_class = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_class])
        
        return {
            'class': self.class_names[predicted_class],
            'class_idx': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities.tolist()
        }


class AppleQualityGUI:
    """사과 품질 분류 GUI 애플리케이션"""
    
    def __init__(self, root, model_path):
        self.root = root
        self.root.title("🍎 사과 품질 분류 시스템")
        self.root.geometry("1200x800")
        self.root.configure(bg='#F5F5F5')
        
        # 모델 로드
        try:
            self.classifier = AppleQualityClassifier(model_path)
            self.model_loaded = True
        except Exception as e:
            messagebox.showerror("오류", f"모델 로드 실패:\n{str(e)}")
            self.model_loaded = False
            return
        
        # 변수 초기화
        self.current_image = None
        self.current_video = None
        self.video_capture = None
        self.is_video_playing = False
        self.results_history = []
        
        # UI 구성
        self._create_widgets()
        
        # 결과 저장 디렉토리
        self.results_dir = "classification_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def _create_widgets(self):
        """UI 위젯 생성"""
        # 상단 헤더
        header_frame = tk.Frame(self.root, bg='#2C3E50', height=80)
        header_frame.pack(fill=tk.X, padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame,
            text="🍎 사과 품질 분류 시스템",
            font=('맑은 고딕', 24, 'bold'),
            bg='#2C3E50',
            fg='white'
        )
        title_label.pack(pady=20)
        
        # 메인 컨테이너
        main_container = tk.Frame(self.root, bg='#F5F5F5')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 왼쪽 패널 (이미지/동영상 표시)
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        # 이미지 표시 영역
        image_frame = tk.Frame(left_panel, bg='white')
        image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.image_label = tk.Label(
            image_frame,
            text="이미지 또는 동영상을 선택하세요",
            bg='white',
            font=('맑은 고딕', 12),
            fg='gray'
        )
        self.image_label.pack(expand=True)
        
        # 버튼 프레임
        button_frame = tk.Frame(left_panel, bg='white')
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        btn_style = {'font': ('맑은 고딕', 10), 'height': 2, 'cursor': 'hand2'}
        
        tk.Button(
            button_frame,
            text="📷 이미지 선택",
            command=self._load_image,
            bg='#3498DB',
            fg='white',
            **btn_style
        ).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        tk.Button(
            button_frame,
            text="🎥 동영상 선택",
            command=self._load_video,
            bg='#9B59B6',
            fg='white',
            **btn_style
        ).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        tk.Button(
            button_frame,
            text="📹 웹캠 시작",
            command=self._start_webcam,
            bg='#E74C3C',
            fg='white',
            **btn_style
        ).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        tk.Button(
            button_frame,
            text="⏹ 중지",
            command=self._stop_video,
            bg='#95A5A6',
            fg='white',
            **btn_style
        ).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # 오른쪽 패널 (결과 표시)
        right_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, bd=2, width=350)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        right_panel.pack_propagate(False)
        
        # 결과 제목
        result_title = tk.Label(
            right_panel,
            text="분류 결과",
            font=('맑은 고딕', 16, 'bold'),
            bg='white',
            fg='#2C3E50'
        )
        result_title.pack(pady=15)
        
        # 결과 표시 영역
        result_frame = tk.Frame(right_panel, bg='white')
        result_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        self.result_text = tk.Text(
            result_frame,
            wrap=tk.WORD,
            font=('맑은 고딕', 11),
            bg='#ECF0F1',
            relief=tk.FLAT,
            padx=10,
            pady=10
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # 결과 저장 버튼
        save_frame = tk.Frame(right_panel, bg='white')
        save_frame.pack(fill=tk.X, padx=15, pady=10)
        
        tk.Button(
            save_frame,
            text="💾 결과 저장",
            command=self._save_result,
            bg='#27AE60',
            fg='white',
            font=('맑은 고딕', 10),
            height=2,
            cursor='hand2'
        ).pack(fill=tk.X)
        
        tk.Button(
            save_frame,
            text="📊 결과 히스토리",
            command=self._show_history,
            bg='#16A085',
            fg='white',
            font=('맑은 고딕', 10),
            height=2,
            cursor='hand2'
        ).pack(fill=tk.X, pady=(5, 0))
    
    def _load_image(self):
        """이미지 파일 선택"""
        self._stop_video()
        file_path = filedialog.askopenfilename(
            title="이미지 선택",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if file_path:
            try:
                image = Image.open(file_path)
                self._display_image(image)
                self._classify_image(image, file_path)
            except Exception as e:
                messagebox.showerror("오류", f"이미지 로드 실패:\n{str(e)}")
    
    def _load_video(self):
        """동영상 파일 선택"""
        self._stop_video()
        file_path = filedialog.askopenfilename(
            title="동영상 선택",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if file_path:
            self.current_video = file_path
            self._play_video(file_path)
    
    def _start_webcam(self):
        """웹캠 시작"""
        self._stop_video()
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("오류", "웹캠을 열 수 없습니다.")
            return
        self.is_video_playing = True
        self._update_webcam()
    
    def _stop_video(self):
        """비디오/웹캠 중지"""
        self.is_video_playing = False
        if self.video_capture:
            self.video_capture.release()
            self.video_capture = None
    
    def _play_video(self, video_path):
        """동영상 재생 및 실시간 분류"""
        self.video_capture = cv2.VideoCapture(video_path)
        if not self.video_capture.isOpened():
            messagebox.showerror("오류", "동영상을 열 수 없습니다.")
            return
        
        self.is_video_playing = True
        self._update_video()
    
    def _update_video(self):
        """동영상 프레임 업데이트"""
        if not self.is_video_playing or not self.video_capture:
            return
        
        ret, frame = self.video_capture.read()
        if not ret:
            self._stop_video()
            return
        
        # 프레임 분류 (매 5프레임마다)
        if not hasattr(self, 'frame_count'):
            self.frame_count = 0
        self.frame_count += 1
        
        if self.frame_count % 5 == 0:  # 5프레임마다 분류
            result = self.classifier.predict(frame)
            self._display_result(result, frame)
        
        # 이미지 표시
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        self._display_image(image)
        
        # 다음 프레임
        self.root.after(33, self._update_video)  # ~30 FPS
    
    def _update_webcam(self):
        """웹캠 프레임 업데이트"""
        if not self.is_video_playing or not self.video_capture:
            return
        
        ret, frame = self.video_capture.read()
        if not ret:
            self._stop_video()
            return
        
        # 실시간 분류 (매 10프레임마다)
        if not hasattr(self, 'frame_count'):
            self.frame_count = 0
        self.frame_count += 1
        
        if self.frame_count % 10 == 0:  # 10프레임마다 분류
            result = self.classifier.predict(frame)
            self._display_result(result, frame)
        
        # 이미지 표시
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame_rgb)
        self._display_image(image)
        
        # 다음 프레임
        self.root.after(33, self._update_webcam)  # ~30 FPS
    
    def _display_image(self, image):
        """이미지 표시"""
        # 크기 조정
        display_width = 700
        display_height = 500
        
        image.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)
        
        # PhotoImage로 변환
        photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=photo, text="")
        self.image_label.image = photo  # 참조 유지
        self.current_image = image
    
    def _classify_image(self, image, file_path=None):
        """이미지 분류"""
        if not self.model_loaded:
            return
        
        result = self.classifier.predict(image)
        self._display_result(result, image, file_path)
    
    def _display_result(self, result, image=None, file_path=None):
        """결과 표시"""
        self.result_text.delete(1.0, tk.END)
        
        # 결과 텍스트 생성
        result_str = f"{'='*40}\n"
        result_str += f"🍎 사과 품질 분류 결과\n"
        result_str += f"{'='*40}\n\n"
        result_str += f"분류: {result['class']}\n"
        result_str += f"신뢰도: {result['confidence']*100:.2f}%\n\n"
        result_str += f"확률 분포:\n"
        result_str += f"  • 불량 (Bad): {result['probabilities'][0]*100:.2f}%\n"
        result_str += f"  • 양품 (Good): {result['probabilities'][1]*100:.2f}%\n\n"
        result_str += f"시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        if file_path:
            result_str += f"파일: {os.path.basename(file_path)}\n"
        
        self.result_text.insert(1.0, result_str)
        
        # 히스토리에 저장
        self.results_history.append({
            'timestamp': datetime.now().isoformat(),
            'result': result,
            'file_path': file_path
        })
    
    def _save_result(self):
        """결과 저장"""
        if not self.results_history:
            messagebox.showinfo("알림", "저장할 결과가 없습니다.")
            return
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        result_file = os.path.join(self.results_dir, f"result_{timestamp}.json")
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(self.results_history[-1], f, ensure_ascii=False, indent=2)
        
        messagebox.showinfo("저장 완료", f"결과가 저장되었습니다:\n{result_file}")
    
    def _show_history(self):
        """결과 히스토리 창"""
        if not self.results_history:
            messagebox.showinfo("알림", "히스토리가 없습니다.")
            return
        
        history_window = tk.Toplevel(self.root)
        history_window.title("결과 히스토리")
        history_window.geometry("600x400")
        
        text_widget = tk.Text(history_window, wrap=tk.WORD, font=('맑은 고딕', 10))
        text_widget.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        for idx, hist in enumerate(self.results_history[-10:], 1):  # 최근 10개
            text_widget.insert(tk.END, f"{idx}. {hist['timestamp']}\n")
            text_widget.insert(tk.END, f"   분류: {hist['result']['class']}\n")
            text_widget.insert(tk.END, f"   신뢰도: {hist['result']['confidence']*100:.2f}%\n\n")


def main():
    """메인 함수"""
    # 모델 경로 확인
    model_path = "resnet18_apple_best.pth"
    if not os.path.exists(model_path):
        # 다른 가능한 경로 확인
        alt_paths = ["apple_cnn.pth", "best_model.pth", "data/train.py"]
        found = False
        for path in alt_paths:
            if os.path.exists(path):
                model_path = path
                found = True
                break
        
        if not found:
            print(f"오류: 모델 파일을 찾을 수 없습니다.")
            print(f"다음 경로 중 하나에 모델 파일이 있어야 합니다:")
            print(f"  - {model_path}")
            print(f"  - apple_cnn.pth")
            print(f"  - best_model.pth")
            print(f"\n먼저 train_resnet18.py를 실행하여 모델을 학습하세요.")
            return
    
    root = tk.Tk()
    app = AppleQualityGUI(root, model_path)
    root.mainloop()


if __name__ == "__main__":
    main()



