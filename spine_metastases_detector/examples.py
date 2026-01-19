"""
Example usage of spine metastases detector
"""

import numpy as np
from pathlib import Path
from inference import SpineMetastasesInference
from utils import Visualization, ImageUtils


def example_single_slice_prediction():
    """
    Example: Predict metastases on a single CT slice
    """
    print("=" * 60)
    print("Example 1: Single Slice Prediction")
    print("=" * 60)
    
    # Initialize inference engine
    detector = SpineMetastasesInference(device='cpu')  # Use 'cuda' if available
    
    # Load a sample DICOM file (replace with your file)
    # dicom_path = "path/to/sample.dcm"
    # image = detector.load_dicom(dicom_path)
    
    # For demo, create synthetic image
    print("Creating synthetic spine CT image...")
    synthetic_image = np.random.rand(512, 512) * 100 + 150  # Simulate CT values
    
    # Make prediction
    print("Making prediction...")
    # Note: Model must be loaded first
    # detector.load_model("checkpoints/best_model.pt")
    # result = detector.predict_slice(synthetic_image)
    
    # For demo without trained model:
    result = {
        'has_metastases': True,
        'confidence': 0.87,
        'normal_prob': 0.13,
        'metastases_prob': 0.87
    }
    
    print(f"\nResults:")
    print(f"  Has Metastases: {result['has_metastases']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Normal Probability: {result['normal_prob']:.2%}")
    print(f"  Metastases Probability: {result['metastases_prob']:.2%}")


def example_volume_analysis():
    """
    Example: Analyze entire CT volume
    """
    print("\n" + "=" * 60)
    print("Example 2: Full Volume Analysis")
    print("=" * 60)
    
    # Initialize detector
    detector = SpineMetastasesInference(device='cpu')
    
    # Load 3D CT volume
    print("Loading CT volume...")
    # volume = detector.load_nifti("path/to/scan.nii.gz")
    
    # Create synthetic 3D volume for demo
    volume = np.random.rand(50, 512, 512) * 100 + 150  # 50 slices
    
    print(f"Volume shape: {volume.shape}")
    print("\nAnalyzing volume...")
    
    # Note: Model must be loaded for actual predictions
    # results = detector.analyze_ct_volume(volume, stride=2)
    
    # Demo results:
    results = {
        'total_slices': 50,
        'positive_slices': [12, 15, 18, 21, 24],
        'detections': [
            {'slice_index': 12, 'confidence': 0.92, 'normal_prob': 0.08, 'spine_region_present': True},
            {'slice_index': 15, 'confidence': 0.88, 'normal_prob': 0.12, 'spine_region_present': True},
            {'slice_index': 18, 'confidence': 0.85, 'normal_prob': 0.15, 'spine_region_present': True},
            {'slice_index': 21, 'confidence': 0.90, 'normal_prob': 0.10, 'spine_region_present': True},
            {'slice_index': 24, 'confidence': 0.83, 'normal_prob': 0.17, 'spine_region_present': True},
        ],
        'summary': {
            'total_detections': 5,
            'confidence_mean': 0.876,
            'confidence_max': 0.92
        }
    }
    
    print(f"\nAnalysis Results:")
    print(f"  Total Slices: {results['total_slices']}")
    print(f"  Positive Slices: {len(results['positive_slices'])}")
    print(f"  Total Detections: {results['summary']['total_detections']}")
    print(f"  Mean Confidence: {results['summary']['confidence_mean']:.2%}")
    print(f"  Max Confidence: {results['summary']['confidence_max']:.2%}")
    
    print(f"\nDetections at slices: {results['positive_slices']}")


def example_image_processing():
    """
    Example: Image preprocessing and enhancement
    """
    print("\n" + "=" * 60)
    print("Example 3: Image Preprocessing")
    print("=" * 60)
    
    # Create sample image
    image = np.random.rand(512, 512) * 200 + 100
    
    print("Original image:")
    print(f"  Shape: {image.shape}")
    print(f"  Min: {image.min():.1f}, Max: {image.max():.1f}")
    print(f"  Mean: {image.mean():.1f}, Std: {image.std():.1f}")
    
    # Apply Hounsfield windowing (soft tissue)
    windowed = ImageUtils.normalize_hu(image, window_center=40, window_width=400)
    print(f"\nAfter HU Windowing (soft tissue):")
    print(f"  Min: {windowed.min()}, Max: {windowed.max()}")
    
    # Enhance contrast
    enhanced = ImageUtils.enhance_contrast((windowed / 255.0), clip_limit=2.0)
    print(f"\nAfter Contrast Enhancement:")
    print(f"  Min: {enhanced.min():.3f}, Max: {enhanced.max():.3f}")
    
    # Detect vertebrae candidates
    candidates = ImageUtils.detect_vertebrae_candidates(windowed.astype(np.float32) / 255.0)
    print(f"\nVertebrae Detection:")
    print(f"  Candidate regions found: {np.count_nonzero(candidates)}")


def example_batch_processing():
    """
    Example: Process multiple files
    """
    print("\n" + "=" * 60)
    print("Example 4: Batch Processing")
    print("=" * 60)
    
    detector = SpineMetastasesInference(device='cpu')
    
    # Simulate file list
    files = [
        "patient001_scan.dcm",
        "patient002_scan.nii.gz",
        "patient003_scan.dcm",
    ]
    
    print("Processing batch of files:")
    
    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] {file_path}")
        print(f"  Status: Would load and analyze")
        # In real usage:
        # result = detector.predict_file(file_path)
        # print(f"  Detections: {result['total_detections']}")


def example_export_results():
    """
    Example: Export results to JSON and visualizations
    """
    print("\n" + "=" * 60)
    print("Example 5: Results Export")
    print("=" * 60)
    
    import json
    
    # Sample results
    results = {
        'file': 'patient001.dcm',
        'timestamp': '2024-01-19T10:30:00',
        'model_version': '1.0',
        'total_detections': 5,
        'confidence': 0.87,
        'positive_slices': [12, 15, 18, 21, 24],
        'detections': [
            {'slice': 12, 'confidence': 0.92},
            {'slice': 15, 'confidence': 0.88},
        ]
    }
    
    # Save JSON
    output_path = Path("results/patient001_results.json")
    output_path.parent.mkdir(exist_ok=True, parents=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {output_path}")
    print(f"\nExample content:")
    print(json.dumps(results, indent=2))


def example_visualization():
    """
    Example: Create visualizations
    """
    print("\n" + "=" * 60)
    print("Example 6: Visualization")
    print("=" * 60)
    
    # Create sample images
    normal_slice = np.random.rand(512, 512) * 100 + 150
    metastases_slice = normal_slice.copy()
    # Add simulated lesion
    metastases_slice[200:250, 200:250] += 50
    
    print("Creating visualizations...")
    
    # Create comparison
    output_dir = Path("results/visualizations")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # fig = Visualization.create_comparison_grid(
    #     normal_slice, 
    #     metastases_slice,
    #     save_path=output_dir / "comparison.png"
    # )
    
    print(f"Visualizations would be saved to: {output_dir}")


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "SPINE METASTASES DETECTION EXAMPLES" + " " * 14 + "║")
    print("╚" + "=" * 58 + "╝")
    
    # Run examples
    example_single_slice_prediction()
    example_volume_analysis()
    example_image_processing()
    example_batch_processing()
    example_export_results()
    example_visualization()
    
    print("\n" + "=" * 60)
    print("GETTING STARTED:")
    print("=" * 60)
    print("""
1. Install dependencies:
   pip install -r requirements.txt

2. Download data from TCIA:
   python download_data.py

3. Train model (optional):
   python train_model.py --data_dir ./data/training

4. Run inference:
   python inference_cli.py --input patient.dcm --model model.pt

5. Use in your code:
   from inference import SpineMetastasesInference
   detector = SpineMetastasesInference(model_path='best_model.pt')
   results = detector.predict_file('ct_scan.dcm')
    """)
    print("=" * 60)
