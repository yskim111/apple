"""
TorchScript 모델 내보내기 스크립트
C++에서 사용할 수 있도록 모델을 변환합니다.
"""
import torch
import torchvision.transforms as T
import torchvision.models as models
import torch.nn as nn
import argparse
from PIL import Image
import os


def make_model(num_classes=2, pretrained=False):
    """ResNet-18 모델 생성"""
    model = models.resnet18(weights=None if not pretrained else models.ResNet18_Weights.DEFAULT)
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    return model


def export_model(checkpoint_path, output_path, device='cpu'):
    """
    PyTorch 모델을 TorchScript로 변환
    
    Args:
        checkpoint_path: 학습된 모델 체크포인트 경로
        output_path: 저장할 TorchScript 모델 경로
        device: 변환할 디바이스 ('cpu' 또는 'cuda')
    """
    print(f"Loading model from {checkpoint_path}...")
    
    # 모델 생성 및 가중치 로드
    model = make_model(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    model = model.to(device)
    
    print(f"Model loaded successfully. Exporting to TorchScript...")
    
    # 예제 입력 생성 (배치 크기 1, RGB 3채널, 224x224)
    example_input = torch.randn(1, 3, 224, 224).to(device)
    
    # TorchScript로 변환 (Trace 방식)
    try:
        traced_model = torch.jit.trace(model, example_input)
        traced_model.save(output_path)
        print(f"✓ TorchScript model saved to {output_path}")
        
        # 검증: 변환된 모델 테스트
        print("Testing exported model...")
        with torch.no_grad():
            output = traced_model(example_input)
            print(f"✓ Model test successful. Output shape: {output.shape}")
            print(f"  Output: {output}")
        
        return True
    except Exception as e:
        print(f"✗ Error during export: {e}")
        return False


def export_model_script(checkpoint_path, output_path, device='cpu'):
    """
    Script 방식으로 변환 (더 유연하지만 모든 경우에 작동하지 않을 수 있음)
    """
    print(f"Loading model from {checkpoint_path}...")
    
    model = make_model(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    model = model.to(device)
    
    print(f"Exporting using Script mode...")
    
    try:
        scripted_model = torch.jit.script(model)
        scripted_model.save(output_path)
        print(f"✓ TorchScript (Script) model saved to {output_path}")
        return True
    except Exception as e:
        print(f"✗ Error during script export: {e}")
        print("  Note: Script mode may not work for all models. Try trace mode instead.")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export PyTorch model to TorchScript for C++")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--output", type=str, default="resnet18_apple.pt", help="Output TorchScript model path")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], 
                       help="Device to use for export")
    parser.add_argument("--mode", type=str, default="trace", choices=["trace", "script"],
                       help="Export mode: trace or script")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"✗ Error: Checkpoint file not found: {args.checkpoint}")
        exit(1)
    
    if args.mode == "trace":
        success = export_model(args.checkpoint, args.output, args.device)
    else:
        success = export_model_script(args.checkpoint, args.output, args.device)
    
    if success:
        print(f"\n{'='*60}")
        print("Export completed successfully!")
        print(f"{'='*60}")
        print(f"\nTo use in C++ with LibTorch:")
        print(f"  1. Download LibTorch from: https://pytorch.org/get-started/locally/")
        print(f"  2. Load the model: torch::jit::load(\"{args.output}\")")
        print(f"  3. Input shape: [1, 3, 224, 224] (batch, channels, height, width)")
        print(f"  4. Output shape: [1, 2] (batch, num_classes)")
    else:
        print("\n✗ Export failed. Please check the error messages above.")
        exit(1)



