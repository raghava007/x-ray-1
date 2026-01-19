"""
Inference pipeline for spine metastases detection
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pydicom
import nibabel as nib
from scipy import ndimage
import warnings

warnings.filterwarnings('ignore')


class SpineMetastasesInference:
    """
    Inference engine for detecting spine metastases in CT images
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.model = None
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """Load pre-trained model"""
        from model import SliceBasedDetector
        self.model = SliceBasedDetector(num_classes=2, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded from {model_path}")
    
    def load_dicom(self, dicom_path: str) -> np.ndarray:
        """Load DICOM file and return as numpy array"""
        ds = pydicom.dcmread(dicom_path)
        image = ds.pixel_array.astype(np.float32)
        
        # Apply windowing if available
        if hasattr(ds, 'WindowCenter') and hasattr(ds, 'WindowWidth'):
            center = ds.WindowCenter if isinstance(ds.WindowCenter, (int, float)) else ds.WindowCenter[0]
            width = ds.WindowWidth if isinstance(ds.WindowWidth, (int, float)) else ds.WindowWidth[0]
            image = self._apply_window(image, center, width)
        
        return image
    
    def load_nifti(self, nifti_path: str) -> np.ndarray:
        """Load NIfTI file and return as numpy array"""
        img = nib.load(nifti_path)
        return np.asarray(img.dataobj).astype(np.float32)
    
    def _apply_window(self, image: np.ndarray, center: float, width: float) -> np.ndarray:
        """Apply DICOM windowing"""
        lower = center - width / 2
        upper = center + width / 2
        image = np.clip(image, lower, upper)
        image = (image - lower) / (upper - lower) * 255
        return image
    
    def preprocess_slice(self, slice_image: np.ndarray, target_size: Tuple[int, int] = (512, 512)) -> np.ndarray:
        """
        Preprocess a single CT slice
        """
        # Normalize to 0-1
        if slice_image.max() > 1:
            slice_image = slice_image / 255.0
        
        # Resize if needed
        if slice_image.shape != target_size:
            slice_image = cv2.resize(slice_image, target_size, interpolation=cv2.INTER_LINEAR)
        
        # Normalize: standardize intensity
        mean = np.mean(slice_image)
        std = np.std(slice_image)
        if std > 0:
            slice_image = (slice_image - mean) / std
        
        return slice_image
    
    def detect_spine_region(self, image: np.ndarray) -> np.ndarray:
        """
        Detect spine region in CT image using thresholding and morphology
        Returns binary mask of potential spine regions
        """
        # Use Hounsfield unit range for bone (typically 200-3000 HU)
        bone_threshold = 200
        binary = (image > bone_threshold).astype(np.uint8)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return binary
    
    def predict_slice(self, slice_image: np.ndarray) -> Dict:
        """
        Predict whether a slice contains metastases
        
        Returns:
            Dict with keys: 'has_metastases', 'confidence', 'normal_prob', 'metastases_prob'
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Preprocess
        processed = self.preprocess_slice(slice_image)
        
        # Convert to tensor
        tensor = torch.from_numpy(processed).unsqueeze(0).unsqueeze(0).float().to(self.device)
        
        # Forward pass
        with torch.no_grad():
            logits, probs = self.model(tensor)
        
        probs_np = probs.cpu().numpy()[0]
        
        return {
            'has_metastases': bool(np.argmax(probs_np) == 1),
            'confidence': float(np.max(probs_np)),
            'normal_prob': float(probs_np[0]),
            'metastases_prob': float(probs_np[1])
        }
    
    def analyze_ct_volume(self, image_3d: np.ndarray, stride: int = 1) -> Dict:
        """
        Analyze 3D CT volume slice by slice
        
        Args:
            image_3d: 3D numpy array (depth, height, width)
            stride: process every nth slice for speed
        
        Returns:
            Dict with analysis results for each slice
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        results = {
            'total_slices': image_3d.shape[0],
            'positive_slices': [],
            'detections': [],
            'summary': {
                'total_detections': 0,
                'confidence_mean': 0.0,
                'confidence_max': 0.0
            }
        }
        
        confidences = []
        
        for i in range(0, image_3d.shape[0], stride):
            slice_img = image_3d[i]
            
            # Detect spine region
            spine_mask = self.detect_spine_region(slice_img)
            
            # Predict
            pred = self.predict_slice(slice_img)
            
            if pred['has_metastases']:
                results['positive_slices'].append(i)
                results['detections'].append({
                    'slice_index': int(i),
                    'confidence': pred['metastases_prob'],
                    'normal_prob': pred['normal_prob'],
                    'spine_region_present': bool(np.sum(spine_mask) > 0)
                })
                confidences.append(pred['metastases_prob'])
        
        results['summary']['total_detections'] = len(results['detections'])
        if confidences:
            results['summary']['confidence_mean'] = float(np.mean(confidences))
            results['summary']['confidence_max'] = float(np.max(confidences))
        
        return results
    
    def predict_file(self, file_path: str) -> Dict:
        """
        Predict from DICOM or NIfTI file
        
        Args:
            file_path: Path to DICOM (.dcm) or NIfTI (.nii, .nii.gz) file
        
        Returns:
            Dict with predictions
        """
        file_path = str(file_path)
        
        if file_path.endswith('.dcm'):
            image = self.load_dicom(file_path)
        elif file_path.endswith(('.nii', '.nii.gz')):
            image = self.load_nifti(file_path)
        else:
            raise ValueError("Unsupported file format. Use .dcm, .nii, or .nii.gz")
        
        if image.ndim == 3:
            return self.analyze_ct_volume(image)
        elif image.ndim == 2:
            return self.predict_slice(image)
        else:
            raise ValueError(f"Unsupported image dimensions: {image.ndim}")
