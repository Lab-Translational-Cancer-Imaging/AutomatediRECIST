"""
Generates a small synthetic patient (3 timepoints) matching the folder layout
irecist_pipeline.ipynb / segment_body.ipynb expect:

sample_data/
  images/PAT001_0.nii.gz         PAT001_1.nii.gz         PAT001_2.nii.gz
  segmentations/PAT001_0.nii.gz  PAT001_1.nii.gz         PAT001_2.nii.gz
  body_masks/PAT001_0.nii.gz     PAT001_1.nii.gz         PAT001_2.nii.gz

All volumes are synthetic (random noise + a few painted spheres) — no real
patient data. Purely to demonstrate expected inputs/outputs and let the
notebooks be smoke-tested end to end.
"""
import os
import numpy as np
import nibabel as nib

OUT_DIR = os.path.join(os.path.dirname(__file__), "sample_data")
SHAPE = (64, 64, 64)
SPACING = (1.5, 1.5, 1.5)
AFFINE = np.diag(list(SPACING) + [1.0])
PATIENT = "PAT001"

rng = np.random.default_rng(0)


def sphere_mask(shape, center, radius):
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return dist2 <= radius**2


def make_image(lesion_centers_radii):
    # Background HU noise typical of a CT-ish volume
    image = rng.normal(loc=-50, scale=40, size=SHAPE).astype(np.float32)
    # Paint lesions a bit brighter so they're visually distinct too
    for center, radius in lesion_centers_radii:
        image[sphere_mask(SHAPE, center, radius)] += 120
    return image


def make_segmentation(lesion_centers_radii):
    seg = np.zeros(SHAPE, dtype=np.uint16)
    for label, (center, radius) in enumerate(lesion_centers_radii, start=1):
        seg[sphere_mask(SHAPE, center, radius)] = label
    return seg


def make_body_mask():
    # A big sphere covering most of the volume, simulating a body outline
    center = (SHAPE[0] // 2, SHAPE[1] // 2, SHAPE[2] // 2)
    radius = min(SHAPE) // 2 - 2
    return sphere_mask(SHAPE, center, radius).astype(np.uint8)


def save_nifti(array, path):
    img = nib.Nifti1Image(array.astype(np.float32), AFFINE)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(img, path)


# --- Define 3 lesions at baseline, evolving over 2 follow-ups ---
# Baseline (t0): three lesions
baseline_lesions = [
    ((16, 20, 20), 5),   # lesion A: shrinks then disappears
    ((40, 30, 30), 6),   # lesion B: shrinks (response)
    ((30, 45, 15), 4),   # lesion C: stable
]

# FU1 (t1): lesion A shrunk, lesion B shrunk, lesion C stable, + 1 new lesion
fu1_lesions = [
    ((16, 20, 20), 2),   # lesion A: smaller
    ((40, 30, 30), 4),   # lesion B: smaller
    ((30, 45, 15), 4),   # lesion C: stable
    ((10, 45, 45), 3),   # lesion D: new
]

# FU2 (t2): lesion A disappeared, lesion B stable, lesion C grown (progression), lesion D stable
fu2_lesions = [
    ((40, 30, 30), 4),   # lesion B: stable
    ((30, 45, 15), 8),   # lesion C: grown
    ((10, 45, 45), 3),   # lesion D: stable
]

timepoints = [baseline_lesions, fu1_lesions, fu2_lesions]

for t, lesions in enumerate(timepoints):
    image = make_image(lesions)
    seg = make_segmentation(lesions)
    body = make_body_mask()

    save_nifti(image, os.path.join(OUT_DIR, "images", f"{PATIENT}_{t}.nii.gz"))
    save_nifti(seg, os.path.join(OUT_DIR, "segmentations", f"{PATIENT}_{t}.nii.gz"))
    save_nifti(body, os.path.join(OUT_DIR, "body_masks", f"{PATIENT}_{t}.nii.gz"))

print("Sample data written to:", OUT_DIR)
for root, _, files in os.walk(OUT_DIR):
    for f in sorted(files):
        print(" ", os.path.relpath(os.path.join(root, f), OUT_DIR))
