import os
import json
import colorsys
import torch
import numpy as np
import nibabel as nib
from monai.transforms import SpatialPadd, SpatialCropd


def generate_random_coordinates(image_dims, n, existing_coords=None):
    """Generates n random coordinates (mainly to generate false positive during training, or having 2 lesions per graph)"""
    width, height, depth = image_dims
    img_max = 6
    boundary = [
        [width / img_max, width - (width / img_max)],
        [height / img_max, height - (height / img_max)],
        [depth / img_max, depth - (depth / img_max)],
    ]

    def is_far_enough(new_coord, coords):
        return coords is None or all(np.linalg.norm(np.array(new_coord) - np.array(c)) > 80 for c in coords)

    generated_coords = []
    attempts = 0
    max_attempts = 1000
    while len(generated_coords) < n and attempts < max_attempts:
        new_coord = [np.random.uniform(lo, hi) for lo, hi in boundary]
        if is_far_enough(new_coord, existing_coords):
            generated_coords.append(new_coord)
            existing_coords = (existing_coords or []) + [new_coord]
        attempts += 1
        if attempts >= max_attempts:
            print(f"Warning: Maximum attempts ({max_attempts}) reached. Not all coordinates may be generated.")

    return generated_coords


def convert_to_coordinates(tensor):
    """[3, n] tensor of x/y/z rows -> list of n [x, y, z] coordinates."""
    tensor = torch.tensor(tensor, dtype=torch.float64)
    x_coords, y_coords, z_coords = tensor[0], tensor[1], tensor[2]
    return [[x_coords[i].item(), y_coords[i].item(), z_coords[i].item()] for i in range(len(x_coords))]


def extract_coords_and_resize(P, old_image_size, new_image_size):
    """Rescales lesion coordinates P (in old_image_size's voxel grid) into new_image_size"""
    all_coord = [[(centroid[i] / old_image_size[i]) * new_image_size[i] for centroid in P] for i in range(3)]
    return torch.from_numpy(np.array(all_coord))


def resize_image_and_keypoints(image=None, lesion_coords=None, resize_transform=None):
    original_image_size = image.shape
    transformed = resize_transform({"image": image.unsqueeze(0)})
    image = torch.tensor(transformed["image"], dtype=torch.float32).squeeze(0)
    kpts = extract_coords_and_resize(lesion_coords, original_image_size, image.shape)
    return image, kpts


def crop_and_adjust_matching_matrix(
    image0, lesion0_coords, image1, lesion1_coords,
    A_matching_matrix=None, crop_size=(256, 128, 128),
    return_indices=False,
):

    def pad_image_and_coords(image, coords_list, crop_size):
        D, H, W = image.shape
        pad_transform = SpatialPadd(keys=["image"], spatial_size=crop_size, mode="replicate")
        padded = pad_transform({"image": image.unsqueeze(0)})["image"].squeeze(0)
        offset = [(padded.shape[i] - (D, H, W)[i]) // 2 for i in range(3)]
        adjusted_coords = [[z + offset[0], y + offset[1], x + offset[2]] for z, y, x in coords_list]
        return padded, adjusted_coords

    if image0 is not None and image1 is not None:
        image0, lesion0_coords = pad_image_and_coords(image0, lesion0_coords, crop_size)
        image1, lesion1_coords = pad_image_and_coords(image1, lesion1_coords, crop_size)

        D, H, W = image0.shape
        crop_center = [D // 2, H // 2, W // 2]
        cropper = SpatialCropd(keys=["image0", "image1"], roi_center=crop_center, roi_size=crop_size)
        cropped_data = cropper({"image0": image0.unsqueeze(0), "image1": image1.unsqueeze(0)})
        cropped_image0 = cropped_data["image0"].squeeze(0)
        cropped_image1 = cropped_data["image1"].squeeze(0)
    else:
        cropped_image0 = cropped_image1 = None

    def filter_and_adjust_coords(coords, crop_center, crop_size, margin=10):
        crop_start = np.array(crop_center) - np.array(crop_size) // 2
        crop_end = crop_start + np.array(crop_size)
        filtered_coords, valid_indices = [], []
        for i, coord in enumerate(coords):
            if np.all((coord >= crop_start) & (coord < crop_end)):
                adjusted = coord - crop_start
                if np.all((adjusted >= margin) & (adjusted < (np.array(crop_size) - margin))):
                    filtered_coords.append(adjusted.tolist())
                    valid_indices.append(i)
        return filtered_coords, valid_indices

    cropped_lesion0_coords, valid_lesion0_indices = filter_and_adjust_coords(lesion0_coords, crop_center, crop_size)
    cropped_lesion1_coords, valid_lesion1_indices = filter_and_adjust_coords(lesion1_coords, crop_center, crop_size)

    if A_matching_matrix is not None:
        A = A_matching_matrix.numpy() if isinstance(A_matching_matrix, torch.Tensor) else A_matching_matrix
        new_A_matching_matrix = np.zeros((len(valid_lesion0_indices), len(valid_lesion1_indices)), dtype=A.dtype)
        for i, old_i in enumerate(valid_lesion0_indices):
            for j, old_j in enumerate(valid_lesion1_indices):
                new_A_matching_matrix[i, j] = A[old_i, old_j]
        new_A_matching_matrix = torch.tensor(new_A_matching_matrix)
    else:
        new_A_matching_matrix = None

    result = (cropped_image0, cropped_lesion0_coords, cropped_image1, cropped_lesion1_coords, new_A_matching_matrix)
    if return_indices:
        return result + (valid_lesion0_indices, valid_lesion1_indices)
    return result


def convert_tensors(obj):
    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    elif isinstance(obj, list):
        return [convert_tensors(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: convert_tensors(value) for key, value in obj.items()}
    return obj


def calculate_score(SOM, new_lesions, use_new_lesions=True, boundary_min=-30, boundary_max=20):
    """iRECIST sum-of-measures scoring"""
    SOM_baseline = SOM[0]
    SOM_differences = [np.nan]
    irecist_scores = [np.nan]

    for follow_up in range(1, len(SOM)):
        SOM_follow_up = SOM[follow_up]
        SOM_nadir = min(SOM[:follow_up])
        new_lesions_follow_up = new_lesions[follow_up] if use_new_lesions else 0

        SOM_diff_baseline = (SOM_follow_up - SOM_baseline) / SOM_baseline * 100
        SOM_diff_nadir = (SOM_follow_up - SOM_nadir) / SOM_nadir * 100

        if new_lesions_follow_up == 0:
            if SOM_follow_up == 0:
                irecist_score, SOM_difference = "iCR", SOM_diff_baseline
            elif SOM_diff_baseline <= boundary_min:
                irecist_score, SOM_difference = "iPR", SOM_diff_baseline
            elif boundary_min < SOM_diff_baseline < boundary_max:
                irecist_score, SOM_difference = "iSD", SOM_diff_baseline
            elif SOM_diff_nadir > boundary_max:
                # A second consecutive iUPD confirms progression.
                irecist_score = "iCPD" if irecist_scores[follow_up - 1] == "iUPD" else "iUPD"
                SOM_difference = SOM_diff_nadir
            else:
                irecist_score, SOM_difference = "Unknown", np.nan
        else:
            # New lesions present -- always iUPD, confirmed as iCPD if the prior timepoint
            irecist_score = "iCPD" if irecist_scores[follow_up - 1] == "iUPD" else "iUPD"
            SOM_difference = SOM_diff_nadir

        irecist_scores.append(irecist_score)
        SOM_differences.append(SOM_difference)

    return irecist_scores, SOM_differences


def make_predicted_images(cc0, cc1, recist0, recist1, predicted_matching_matrix, longitudinal_lesions=None, new_lesion_confidence_model=True):
    matched_cc0 = np.zeros_like(cc0.numpy(), dtype=np.uint16)
    matched_cc1 = np.zeros_like(cc0.numpy(), dtype=np.uint16)
    out_cc0 = np.zeros_like(cc0.numpy(), dtype=np.uint16)
    out_cc1 = np.zeros_like(cc0.numpy(), dtype=np.uint16)

    matched_pairs = np.argwhere(predicted_matching_matrix.numpy() == 1)
    matched_labels_0 = {int(recist0[i]["label"]) for i, j in matched_pairs}
    matched_labels_1 = {int(recist1[j]["label"]) for i, j in matched_pairs}

    unmatched_idxs_0 = np.where(predicted_matching_matrix.sum(axis=1) == 0)[0]
    unmatched_idxs_1 = np.where(predicted_matching_matrix.sum(axis=0) == 0)[0]
    if longitudinal_lesions is not None:
        unmatched_idxs_1 = torch.tensor(unmatched_idxs_1)
        unmatched_idxs_1 = unmatched_idxs_1[~torch.isin(unmatched_idxs_1, longitudinal_lesions)].numpy()
        matched_labels_1.update(int(x) for x in longitudinal_lesions)

    if new_lesion_confidence_model:
        unmatched_idxs_1 = [int(idx) for idx in unmatched_idxs_1 if recist1[int(idx)]["vote"] == 3]

    unmatched_labels_0 = {int(recist0[i]["label"]) for i in unmatched_idxs_0}
    unmatched_labels_1 = {int(recist1[j]["label"]) for j in unmatched_idxs_1}

    for label_info in recist0.values():
        label = int(torch.tensor(label_info["label"], dtype=cc0.dtype))
        mask = cc0 == label
        if label in matched_labels_0:
            matched_cc0[mask] = 1  # matched
            out_cc0[mask] = label
        elif label in unmatched_labels_0:
            matched_cc0[mask] = 2  # unmatched in cc0
            out_cc0[mask] = label

    for label_info in recist1.values():
        label = int(torch.tensor(label_info["label"], dtype=cc1.dtype))
        mask = cc1 == label
        if label in matched_labels_1:
            matched_cc1[mask] = 1  # matched
            out_cc1[mask] = label
        elif label in unmatched_labels_1:
            matched_cc1[mask] = 3  # unmatched in cc1
            out_cc1[mask] = label

    recist0 = {k: v for k, v in recist0.items() if int(v["label"]) in matched_labels_0 or int(v["label"]) in unmatched_labels_0}
    recist1 = {k: v for k, v in recist1.items() if int(v["label"]) in matched_labels_1 or int(v["label"]) in unmatched_labels_1}
    return matched_cc0, matched_cc1, out_cc0, out_cc1, recist0, recist1


def check_longitudinal_matching(folder):
    """For a 3-timepoint patient, checks tracking through the matrices"""
    perm_t1 = torch.load(os.path.join(folder, "prediction_1.pt"), weights_only=True)
    perm_100 = torch.load(os.path.join(folder, "prediction_100.pt"), weights_only=True)  # baseline vs. FU2

    no_match_in_fu1 = perm_t1.sum(dim=1) == 0
    match_in_fu2 = perm_100.sum(dim=1) == 1
    disappear_and_return = no_match_in_fu1 & match_in_fu2

    if torch.nonzero(disappear_and_return).numel() == 0:
        return torch.tensor([], dtype=torch.long)

    return perm_100[disappear_and_return].argmax(dim=1)


def filter_lesions_within_body(lesion_mask: np.ndarray, body_mask_path: str) -> np.ndarray:
    """Keep only lesion voxels that are within the body mask.
    """
    body_mask = nib.load(body_mask_path).get_fdata()
    if body_mask.shape != lesion_mask.shape:
        raise ValueError(f"Shape mismatch: lesion_mask.shape = {lesion_mask.shape}, body_mask.shape = {body_mask.shape}")

    filtered_lesions = np.zeros_like(lesion_mask)
    inside_body = (lesion_mask > 0) & (body_mask > 0)
    filtered_lesions[inside_body] = lesion_mask[inside_body]
    return filtered_lesions


def generate_distinct_colors(n):
    """Generate n distinct RGB colors (0-255), evenly spaced around the hue wheel."""
    hues = np.linspace(0, 1, n, endpoint=False)
    return [tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h, 0.85, 1.0)) for h in hues]


def make_tracking_masks(patient_dir):
    """Builds one NIfTI per timepoint where each voxel is labeled by its track number (from
    tracking_dict.json), plus a 3D Slicer label file naming/coloring each track"""
    tracking_json = json.load(open(os.path.join(patient_dir, "tracking_dict.json")))
    patient = os.path.basename(patient_dir)

    timepoints = ['baseline', 'FU1', 'FU2'] if os.path.exists(os.path.join(patient_dir, f"{patient}_2.nii.gz")) else ['baseline', 'FU1']

    cc_files = sorted(f for f in os.listdir(patient_dir) if "pred_cc.nii.gz" in f)
    cc_niis = [nib.load(os.path.join(patient_dir, f)) for f in cc_files]
    cc_masks = [nii.get_fdata().astype(int) for nii in cc_niis]
    combined_masks = [np.zeros_like(mask, dtype=np.int16) for mask in cc_masks]

    track_start = 1
    track_keys = sorted(k for k in tracking_json if k.startswith('track_'))
    for track_idx, track_key in enumerate(track_keys):
        track_label = track_start + track_idx
        for tp_idx, tp in enumerate(timepoints):
            label = tracking_json[track_key].get(tp)
            if label is not None:
                combined_masks[tp_idx][cc_masks[tp_idx] == label] = track_label

    for idx, mask in enumerate(combined_masks):
        nifti_img = nib.Nifti1Image(mask, cc_niis[idx].affine, cc_niis[idx].header)
        nib.save(nifti_img, os.path.join(patient_dir, f"{patient}_{idx}_tracked.nii.gz"))

    save_slicer_label_file(
        combined_masks, tracking_json,
        save_path=os.path.join(patient_dir, f"{patient}_label_file.txt"),
        track_start=track_start,
    )


def save_slicer_label_file(combined_masks, tracking_json, save_path, track_start=1):
    """Writes a 3D Slicer color/label table for make_tracking_masks's output."""
    track_keys = sorted(k for k in tracking_json if k.startswith("track_"))
    track_colors = generate_distinct_colors(len(track_keys))
    label_names_colors = {}
    timepoint_names = {0: "baseline", 1: "FU1", 2: "FU2"}

    for idx, track_key in enumerate(track_keys):
        track_label = track_start + idx
        track_data = tracking_json[track_key]  # e.g. {'baseline': 12, 'FU1': 12, 'FU2': None}
        track_values = [track_data.get(timepoint_names[i]) for i in range(len(timepoint_names))]

        first_valid_idx = next((i for i, v in enumerate(track_values) if v is not None), None)
        is_new = first_valid_idx is not None and first_valid_idx > 0

        is_disappear = False
        seen_valid = False
        for v in track_values:
            if v is not None:
                seen_valid = True
            elif seen_valid:
                is_disappear = True
                break

        name = f"Track_{track_label}"
        if is_new:
            name += "_NEW"
        if is_disappear:
            name += "_DISAPPEAR"

        color = track_colors[idx]
        label_names_colors[track_label] = (name, (*color, 255))

    with open(save_path, "w") as f:
        f.write("# Label file for all segmentations\n")
        f.write(f"# {len(label_names_colors)} values\n")
        for label_val in sorted(label_names_colors.keys()):
            name, (r, g, b, a) = label_names_colors[label_val]
            f.write(f"{label_val} {name} {r} {g} {b} {a}\n")
