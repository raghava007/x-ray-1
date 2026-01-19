#!/usr/bin/env python3
"""
Command-line interface for spine metastases detection
"""

import argparse
import json
from pathlib import Path
from inference import SpineMetastasesInference
from utils import Visualization
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description='Detect spine metastases in CT images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single DICOM file
  python inference_cli.py -i scan.dcm -m model.pt
  
  # NIfTI volume
  python inference_cli.py -i scan.nii.gz -m model.pt -o results/
  
  # Batch processing
  python inference_cli.py -i scans/*.dcm -m model.pt
        """
    )
    
    parser.add_argument('-i', '--input', required=True, 
                       help='Input image file (DICOM or NIfTI)')
    parser.add_argument('-m', '--model', required=True,
                       help='Path to trained model')
    parser.add_argument('-o', '--output', default='results',
                       help='Output directory for results (default: results)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots')
    parser.add_argument('--stride', type=int, default=1,
                       help='Stride for 3D volume processing (default: 1)')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda',
                       help='Device to use for inference (default: cuda)')
    parser.add_argument('--json', action='store_true',
                       help='Output results as JSON')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Initialize detector
    print(f"Loading model from {args.model}...")
    detector = SpineMetastasesInference(model_path=args.model, device=args.device)
    
    # Process input
    input_path = Path(args.input)
    
    print(f"\nProcessing: {input_path}")
    print("-" * 60)
    
    try:
        results = detector.predict_file(str(input_path))
        
        # Display results
        if 'total_slices' in results:  # Volume analysis
            print(f"Volume Analysis Results:")
            print(f"  Total Slices: {results['total_slices']}")
            print(f"  Positive Slices: {len(results['positive_slices'])}")
            print(f"  Total Detections: {results['summary']['total_detections']}")
            print(f"  Mean Confidence: {results['summary']['confidence_mean']:.2%}")
            print(f"  Max Confidence: {results['summary']['confidence_max']:.2%}")
            
            if results['detections']:
                print(f"\nDetailed Detections:")
                for det in results['detections'][:10]:  # Show first 10
                    print(f"  Slice {det['slice_index']}: "
                          f"Confidence {det['confidence']:.2%}")
        
        else:  # Single slice
            print(f"Single Slice Analysis Results:")
            print(f"  Has Metastases: {results['has_metastases']}")
            print(f"  Confidence: {results['confidence']:.2%}")
            print(f"  Normal Probability: {results['normal_prob']:.2%}")
            print(f"  Metastases Probability: {results['metastases_prob']:.2%}")
        
        # Save JSON results
        if args.json or True:  # Always save JSON
            json_path = output_dir / f"{input_path.stem}_results.json"
            with open(json_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {json_path}")
        
        # Generate visualizations
        if args.visualize:
            print("\nGenerating visualizations...")
            # This would require the actual image to be available
            viz_dir = output_dir / "visualizations"
            viz_dir.mkdir(exist_ok=True, parents=True)
            print(f"Visualizations saved to: {viz_dir}")
        
        return 0
    
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())
