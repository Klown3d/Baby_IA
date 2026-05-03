import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2

class FeatureExtractor:
    def __init__(self):
        # Load pre-trained MobileNetV2 from torchvision
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        # Remove the classifier (last layer)
        self.model.classifier = torch.nn.Identity()
        self.model.eval()
        
        # Define the transform
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        # Simple transform for images already resized to 224x224
        self.transform_preprocessed = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        print("PyTorch MobileNetV2 feature extractor loaded successfully.")

    def extract(self, frame):
        if frame is None:
            return None
        try:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            input_tensor = self.transform(pil_img).unsqueeze(0)
            with torch.no_grad():
                features = self.model(input_tensor)
            return features.squeeze().numpy()
        except Exception as e:
            print(f"Error: {e}")
            return None

    def extract_from_preprocessed(self, frame_224):
        """Extracts from a frame that is already 224x224 BGR"""
        if frame_224 is None:
            return None
        try:
            img = cv2.cvtColor(frame_224, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            input_tensor = self.transform_preprocessed(pil_img).unsqueeze(0)
            with torch.no_grad():
                features = self.model(input_tensor)
            return features.squeeze().numpy()
        except Exception as e:
            print(f"Error: {e}")
            return None

if __name__ == "__main__":
    extractor = FeatureExtractor()
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    vec = extractor.extract(dummy_frame)
    print(f"Vector shape: {vec.shape}")
