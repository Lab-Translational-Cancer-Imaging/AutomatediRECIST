# Automated iRECIST

Code accompanying the published paper on automated iRECIST response assessment: lesion
segmentation, longitudinal lesion matching via graph matching, and iRECIST scoring.

## Contents

```
submission/
├── segment_body.ipynb      # body segmentation step
├── irecist_pipeline.ipynb  # MAIN: end-to-end lesion matching + iRECIST scoring
├── config.yaml              
├── helpers/                 
│   ├── pipeline.py            
│   ├── recist_utils.py        
│   ├── utils.py                
│   ├── visualization.py        
│   ├── model.py                
│   └── VGG.py                   
├── trained_network/
│   ├── threshold.json                 # F1-optimal decision threshold
│   ├── bin_centers_adjusted.pt        # calibration tensor - needed for distance affinity
│   ├── P_M_given_d_adjusted.pt        # calibration tensor - needed for distance affinity
│   └── model.pth                      # trained lesion-matching model — NOT included, download from Zenodo (see below)
├── make_sample_data.py     # generates the synthetic sample_data for github purposes
├── sample_data/            # synthetic demo case (1 patient, 3 timepoints)
│   ├── images/PAT001_0.nii.gz  PAT001_1.nii.gz  PAT001_2.nii.gz
│   ├── segmentations/PAT001_0.nii.gz  PAT001_1.nii.gz  PAT001_2.nii.gz
│   └── body_masks/PAT001_0.nii.gz  PAT001_1.nii.gz  PAT001_2.nii.gz
│
├── example_output.png      # output example from a real, anonymised case
├── data/                    
└── requirements.txt
```

## Notebooks

### `segment_body.ipynb`

Produces body masks from the CT scans, using
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator). Body masks are used later to
filter out lesion candidates outside the body (e.g. skin/table artefacts). Run this before `irecist_pipeline.ipynb`.

### `irecist_pipeline.ipynb`

The main notebook with end-to-end longitudinal lesion matching and iRECIST scoring, given
already-computed lesion segmentations, the source CT scans, and (optionally) body masks.

1. **Lesion detection and longitudinal matching.**: For each patient/timepoint pair: finds each
   lesion's connected component in the segmentation mask, computes its centroid, RECIST
   diameter, and volume, builds a graph over the lesion coordinates for each timepoint, and
   runs the pretrained matching model to predict which lesions correspond to which across
   timepoints.
2. **iRECIST scoring.**: Tracks lesions across timepoints, detects new/disappeared
   lesions, and computes the iRECIST response score.
3. **Visualize**: renders the figures in `example_output.png` for one patient.


Two things it needs that aren't included here:
- **[ThinkMatch](https://github.com/Thinklab-SJTU/ThinkMatch)** — `helpers/model.py` imports
  several modules from it. Clone or install it and make it importable.
- **`trained_network/model.pth`Download it from
  Zenodo: **[DOI/link TBD]**, and place it at `trained_network/model.pth`.

## Installation

```bash
pip install -r requirements.txt
```

## Citation

Kraaijveld R, Ma B, Suelmann B, Automated volumetric iRECIST-inspired CT assessment of treatment response to dual immune checkpoint inhibition in metastatic renal cell carcinoma: A feasibility study, European Journal of Radiology, 2026; 203
