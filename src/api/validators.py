"""
NIfTI file validation for uploads.

Validates that uploaded files are valid NIfTI images with appropriate
dimensions for functional connectivity analysis.
"""

from pathlib import Path
import nibabel as nib
import os


# Validation constants
MIN_VOLUMES = 20
MIN_VOXEL_SIZE = 1.0
MAX_VOXEL_SIZE = 8.0
MAX_FILE_SIZE_MB = 500


def validate_nifti_upload(file_path: Path) -> None:
    """
    Validate a NIfTI file for functional connectivity analysis.
    
    Args:
        file_path: Path to the NIfTI file
        
    Raises:
        ValueError: If validation fails with human-readable message
    """
    # Check file size
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File too large: {file_size_mb:.1f}MB exceeds maximum of {MAX_FILE_SIZE_MB}MB. "
            "This prevents resource exhaustion. Please upload a smaller file."
        )
    
    # Try to open with nibabel
    try:
        img = nib.load(str(file_path))
    except Exception as e:
        raise ValueError(
            f"Cannot open file as NIfTI image: {str(e)}. "
            "Please ensure the file is a valid NIfTI (.nii or .nii.gz) format."
        )
    
    # Check dimensionality
    data = img.get_fdata()
    n_dims = data.ndim
    
    if n_dims != 4:
        raise ValueError(
            f"Invalid image dimensions: expected 4D (x, y, z, time), got {n_dims}D. "
            "Functional connectivity analysis requires 4D fMRI data."
        )
    
    # Check number of volumes
    n_volumes = data.shape[3]
    if n_volumes < MIN_VOLUMES:
        raise ValueError(
            f"Insufficient time points: {n_volumes} volumes found, minimum {MIN_VOLUMES} required. "
            "Not enough data for reliable functional connectivity analysis."
        )
    
    # Check voxel size
    header = img.header
    pixdim = header.get_zooms()  # (x, y, z, t) or similar
    
    if len(pixdim) >= 3:
        voxel_sizes = pixdim[:3]
        for i, (size, axis) in enumerate(voxel_sizes, 1):
            if not (MIN_VOXEL_SIZE <= size <= MAX_VOXEL_SIZE):
                axis_name = {1: 'x', 2: 'y', 3: 'z'}.get(i, f'dim{i}')
                raise ValueError(
                    f"Invalid voxel size: {axis_name}={size:.2f}mm (must be between "
                    f"{MIN_VOXEL_SIZE}mm and {MAX_VOXEL_SIZE}mm). "
                    "This suggests the image is not in a standard space or is corrupted."
                )
    
    # All checks passed
    return None