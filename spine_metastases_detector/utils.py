"""
Utility functions for spine metastases detection
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class ImageUtils:
    """Image processing utilities"""
    
    @staticmethod
    def normalize_hu(image: np.ndarray, window_center: int = 40, window_width: int = 400) -> np.ndarray:
        """
        Apply Hounsfield Unit (HU) windowing
        Default: soft tissue window (40, 400)
        Bone window: (300, 1500)
        Lung window: (-400, 1500)
        """
        lower_bound = window_center - window_width / 2
        upper_bound = window_center + window_width / 2
        
        windowed = np.clip(image, lower_bound, upper_bound)
        windowed = (windowed - lower_bound) / (upper_bound - lower_bound) * 255
        
        return windowed.astype(np.uint8)
    
    @staticmethod
    def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply((image * 255).astype(np.uint8))
        return enhanced.astype(np.float32) / 255.0
    
    @staticmethod
    def detect_vertebrae_candidates(image: np.ndarray) -> np.ndarray:
        """Detect potential vertebrae locations using morphological operations"""
        # Threshold for bone
        _, binary = cv2.threshold(image, image.mean() + image.std(), 255, cv2.THRESH_BINARY)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        candidates = np.zeros_like(binary)
        
        # Filter contours by size (vertebrae have specific size ranges)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 100 < area < 50000:  # Vertebrae area range
                cv2.drawContours(candidates, [contour], 0, 255, -1)
        
        return candidates
    
    @staticmethod
    def crop_spine_region(image: np.ndarray, crop_width: int = 300) -> np.ndarray:
        """Crop to potential spine region (center of image)"""
        h, w = image.shape[:2]
        
        left = max(0, (w - crop_width) // 2)
        right = min(w, left + crop_width)
        
        return image[:, left:right]


class Visualization:
    """Visualization utilities"""
    
    @staticmethod
    def plot_detection_results(image: np.ndarray, 
                               detections: Dict,
                               save_path: str = None,
                               figsize: Tuple[int, int] = (12, 8)):
        """
        Visualize detection results
        
        Args:
            image: CT image
            detections: Dictionary from inference
            save_path: Path to save figure (optional)
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Original image
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original CT Slice')
        axes[0].axis('off')
        
        # Detection results
        axes[1].imshow(image, cmap='gray')
        axes[1].set_title(f"Detection Results\nMetastases Probability: {detections['metastases_prob']:.2%}")
        axes[1].axis('off')
        
        # Add text with results
        result_text = f"""
        Normal Probability: {detections['normal_prob']:.2%}
        Metastases Probability: {detections['metastases_prob']:.2%}
        Detected: {"Yes" if detections['has_metastases'] else "No"}
        """
        axes[1].text(0.05, 0.95, result_text, transform=axes[1].transAxes,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                    fontsize=10, family='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def plot_volume_analysis(analysis_results: Dict, save_path: str = None):
        """
        Visualize 3D volume analysis results
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Slice with detections
        if analysis_results['detections']:
            slice_indices = [d['slice_index'] for d in analysis_results['detections']]
            confidences = [d['confidence'] for d in analysis_results['detections']]
            
            axes[0, 0].bar(slice_indices, confidences, color='red', alpha=0.7)
            axes[0, 0].set_xlabel('Slice Index')
            axes[0, 0].set_ylabel('Metastases Probability')
            axes[0, 0].set_title('Detection Confidence by Slice')
            axes[0, 0].grid(True, alpha=0.3)
        
        # Summary statistics
        summary = analysis_results['summary']
        stats_text = f"""
        Total Slices: {analysis_results['total_slices']}
        Positive Slices: {len(analysis_results['positive_slices'])}
        Total Detections: {summary['total_detections']}
        Mean Confidence: {summary['confidence_mean']:.2%}
        Max Confidence: {summary['confidence_max']:.2%}
        """
        axes[0, 1].text(0.1, 0.5, stats_text, transform=axes[0, 1].transAxes,
                       fontsize=11, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[0, 1].axis('off')
        
        # Positive slices distribution
        if analysis_results['positive_slices']:
            axes[1, 0].plot(analysis_results['positive_slices'], 'ro-')
            axes[1, 0].set_xlabel('Slice Index')
            axes[1, 0].set_ylabel('Positive Slices')
            axes[1, 0].set_title('Positive Slice Distribution')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Detection count by slice (histogram)
        if analysis_results['detections']:
            slice_indices = [d['slice_index'] for d in analysis_results['detections']]
            axes[1, 1].hist(slice_indices, bins=20, color='coral', edgecolor='black')
            axes[1, 1].set_xlabel('Slice Index')
            axes[1, 1].set_ylabel('Detection Count')
            axes[1, 1].set_title('Detection Distribution Along Volume')
            axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    @staticmethod
    def create_comparison_grid(normal_slice: np.ndarray, 
                              metastases_slice: np.ndarray,
                              save_path: str = None):
        """Create side-by-side comparison of normal vs metastases slices"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].imshow(normal_slice, cmap='gray')
        axes[0].set_title('Normal Spine CT')
        axes[0].axis('off')
        
        axes[1].imshow(metastases_slice, cmap='gray')
        axes[1].set_title('Spine with Metastases')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


class MetricsCalculator:
    """Calculate detection metrics"""
    
    @staticmethod
    def calculate_metrics(predictions: List[int], 
                         ground_truth: List[int]) -> Dict:
        """Calculate accuracy, precision, recall, F1"""
        tp = sum((p == 1 and g == 1) for p, g in zip(predictions, ground_truth))
        tn = sum((p == 0 and g == 0) for p, g in zip(predictions, ground_truth))
        fp = sum((p == 1 and g == 0) for p, g in zip(predictions, ground_truth))
        fn = sum((p == 0 and g == 1) for p, g in zip(predictions, ground_truth))
        
        accuracy = (tp + tn) / len(predictions) if len(predictions) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn
        }
