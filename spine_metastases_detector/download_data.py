"""
Download and prepare data from Cancer Imaging Archive (TCIA)
Spine-Mets-CT-Seg dataset
"""

import os
import requests
from pathlib import Path
from typing import List
import json


class TCIADownloader:
    """Download data from Cancer Imaging Archive"""
    
    BASE_URL = "https://www.cancerimagingarchive.net/api/v1"
    COLLECTION_NAME = "Spine-Mets-CT-Seg"
    
    def __init__(self, output_dir: str = "./data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
    
    def list_patients(self) -> List[str]:
        """
        List all patients in the collection
        Note: Requires TCIA API key for authentication
        """
        print("Spine-Mets-CT-Seg Collection Information:")
        print("-" * 50)
        print(f"Collection: {self.COLLECTION_NAME}")
        print(f"URL: https://www.cancerimagingarchive.net/collection/{self.COLLECTION_NAME.lower()}/")
        print("\nDataset Details:")
        print("- Anatomical Focus: Spine")
        print("- Image Type: CT")
        print("- Pathology: Bone Metastases")
        print("- Segmentation: Available")
        print("\nTo download data:")
        print("1. Visit the collection page")
        print("2. Register/Login to TCIA")
        print("3. Use NBIA Data Retriever or API with authentication key")
        print("\nAlternatively, use the manifest-based download method:")
        print("wget -O manifest.csv 'https://www.cancerimagingarchive.net/...'")
        print("nbia-download -m manifest.csv -d ./data")
        
        return []
    
    def prepare_training_data(self, source_dir: str, output_dir: str = None):
        """
        Convert DICOM files to training format
        Creates directory structure for positive/negative samples
        """
        if output_dir is None:
            output_dir = self.output_dir / "training"
        
        output_dir = Path(output_dir)
        pos_dir = output_dir / "positive"  # Metastases present
        neg_dir = output_dir / "negative"  # Normal spine
        
        pos_dir.mkdir(exist_ok=True, parents=True)
        neg_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"Created training directories:")
        print(f"  Positive: {pos_dir}")
        print(f"  Negative: {neg_dir}")
        print("\nPlace your DICOM files in these directories before training")
    
    @staticmethod
    def generate_sample_metadata() -> dict:
        """Generate sample metadata for understanding the dataset"""
        return {
            "dataset": "Spine-Mets-CT-Seg",
            "source": "Cancer Imaging Archive (TCIA)",
            "url": "https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/",
            "description": "CT imaging data with annotations of spine metastases",
            "modality": "CT",
            "anatomical_region": "Spine",
            "pathology": ["Bone Metastases", "Spinal Lesions"],
            "access": {
                "type": "Restricted",
                "registration_required": True,
                "download_tool": "NBIA Data Retriever",
                "api_available": True
            },
            "classes": {
                "0": "Normal - No metastases",
                "1": "Metastases present"
            }
        }


def print_tcia_guide():
    """Print guide for accessing TCIA data"""
    guide = """
    ╔════════════════════════════════════════════════════════════╗
    ║         ACCESSING SPINE-METS-CT-SEG DATASET                ║
    ╚════════════════════════════════════════════════════════════╝
    
    1. REGISTER WITH TCIA:
       - Visit: https://www.cancerimagingarchive.net
       - Create a free account
       - Request data access
    
    2. DOWNLOAD OPTIONS:
    
       Option A: NBIA Data Retriever (GUI)
       - Download tool: https://wiki.cancerimagingarchive.net/display/NBIA
       - Search for collection: "Spine-Mets-CT-Seg"
       - Select files and download
    
       Option B: Command Line (requires API key)
       - Get API key from your TCIA profile
       - Use curl or wget with authentication
       - Example:
         curl -H "Authorization: Bearer YOUR_API_KEY" \\
              "https://www.cancerimagingarchive.net/api/v2/..."
    
       Option C: Python API
       - Install: pip install tcia-utils
       - See: https://github.com/TCIA-Community/TCIA-API-Python
    
    3. DATA STRUCTURE:
       After downloading, organize as:
       data/
       ├── training/
       │   ├── positive/  (with metastases)
       │   └── negative/  (normal spine)
       └── test/
           ├── positive/
           └── negative/
    
    4. DATASET INFORMATION:
       - Imaging: Axial CT slices of spine
       - Segmentations: Tumor segmentation masks
       - Metadata: Patient info, acquisition parameters
       - License: Creative Commons Attribution 4.0
    """
    print(guide)


if __name__ == "__main__":
    # Create downloader
    downloader = TCIADownloader(output_dir="./data/spine_metastases")
    
    # Print guide
    print_tcia_guide()
    
    # Prepare directory structure
    downloader.prepare_training_data("./downloaded_dicom")
    
    # Show metadata format
    metadata = downloader.generate_sample_metadata()
    print("\nDataset Metadata:")
    print(json.dumps(metadata, indent=2))
