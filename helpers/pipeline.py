"""
Core iRECIST pipeline: Step 1 (lesion detection & graph matching) and Step 2 (iRECIST scoring).
"""
import os
import json
import random
import shutil
import numpy as np
import torch
import nibabel as nib
import cc3d
from tqdm import tqdm
from scipy.stats import mode
from scipy.spatial.distance import pdist
from monai.transforms import Compose, Resized

from recist_utils import *
from utils import *


class TRIPPDatasetInferenceAllScans(torch.utils.data.Dataset):
    """
    For each (patient, timepoint) pair, loads the two lesion segmentation masks (baseline and
    follow-up), finds connected components (individual lesions) in each, measures them
    (centroid, RECIST diameter, volume), and builds the fully-connected lesion graphs the
    matching model expects.
    """
    def __init__(self, inference_info, config, specific_patient=None, image_size=None, crop_size=None, print_stuff=False):
        self.config = config
        self.image_folder = inference_info["image_folder"]
        self.mask_folder = inference_info["predicted_masks_folder"]
        self.body_mask_dir = inference_info["body_mask_folder"]
        self.specific_patient = specific_patient
        self.print_stuff = print_stuff

        self.dataset_graph_files = self.get_all_files()
        self.dataset_graph_files = dict(sorted(self.dataset_graph_files.items(), key=lambda x: x[1]['patient']))

        self.image_size = image_size or self.config["image_size"]
        self.crop_size = crop_size or self.config["image_crop_size"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.image_transform = Compose([Resized(keys=["image"], spatial_size=self.image_size, mode=self.config["resize_mode"])])

    def get_all_files(self):
        files = os.listdir(self.image_folder)

        if self.specific_patient:
            unique_patients = [self.specific_patient]
        else:
            unique_patients = sorted(set(f.split(".nii.gz")[0][:-2] for f in files))

        all_files = {}
        count = 0
        for patient in unique_patients:
            patient_files = sorted(f for f in files if patient + "_" in f)
            all_exist = all(
                os.path.exists(os.path.join(self.image_folder, f)) and os.path.exists(os.path.join(self.mask_folder, f))
                for f in patient_files
            )
            if not all_exist:
                continue

            if len(patient_files) == 3:
                all_files[count] = {
                    'patient': patient, 'timepoint': 100,
                    "image0_path": os.path.join(self.image_folder, patient_files[0]),
                    "image1_path": os.path.join(self.image_folder, patient_files[2]),
                    "mask0_path": os.path.join(self.mask_folder, patient_files[0]),
                    "mask1_path": os.path.join(self.mask_folder, patient_files[2]),
                }
                count += 1

            for idx in range(1, len(patient_files)):
                all_files[count] = {
                    'patient': patient, 'timepoint': idx,
                    "image0_path": os.path.join(self.image_folder, patient_files[idx - 1]),
                    "image1_path": os.path.join(self.image_folder, patient_files[idx]),
                    "mask0_path": os.path.join(self.mask_folder, patient_files[idx - 1]),
                    "mask1_path": os.path.join(self.mask_folder, patient_files[idx]),
                }
                count += 1

        return all_files

    def get_coordinates(self, cc, mask, spacing=None):
        """
        Get centroid, maximum diameter and volume for each connected component (lesion)
        """
        spacing = spacing or tuple(self.config["voxel_spacing"])
        pixel_volume = spacing[0] * spacing[1] * spacing[2]

        recist = {}
        centroids = []
        count = 0

        labels = np.unique(cc)
        labels = labels[labels != 0]  # exclude background

        for label in sorted(labels):
            label_mask = (cc == label)
            coordinates = np.argwhere(label_mask)
            centroid = np.mean(coordinates, axis=0).astype(int).tolist()

            # RECIST diameter: the largest pairwise distance within the 2D cross-section that
            # has the most lesion area.
            slice_areas = [np.sum(label_mask[i, :, :]) for i in range(label_mask.shape[0])]
            largest_slice = label_mask[np.argmax(slice_areas), :, :]
            coords_2d = np.column_stack(np.where(largest_slice > 0))
            if len(coords_2d) > 1:
                physical_coords = coords_2d * np.array([spacing[1], spacing[2]])
                max_diameter = pdist(physical_coords).max()
            else:
                max_diameter = 0.0

            volume = label_mask.sum() * pixel_volume

            modal_value = int(mode(mask[label_mask], keepdims=False).mode)
            if modal_value == 1:
                modal_value = 3

            if volume > 10:
                recist[count] = {"centroid": centroid, "recist": float(max_diameter), "volume": volume, "label": int(label), "vote": modal_value}
                centroids.append(centroid)
                count += 1

        return centroids, recist, cc

    def add_synthetic_lesions(self, lesion0_coords, lesion1_coords, image_shape):
        """The matching model needs at least 2 lesions per timepoint to build a graph. These are removed during iRECIST scoring"""
        n_syn_0 = 2 - len(lesion0_coords)
        n_syn_1 = 2 - len(lesion1_coords)
        if n_syn_0 > 0:
            lesion0_coords.extend(generate_random_coordinates(image_shape, n_syn_0, lesion0_coords))
        if n_syn_1 > 0:
            lesion1_coords.extend(generate_random_coordinates(image_shape, n_syn_1, lesion1_coords))
        return lesion0_coords, lesion1_coords

    def __len__(self):
        return len(self.dataset_graph_files)

    def __getitem__(self, i):
        sample = self.dataset_graph_files[i]
        patient_ID = sample["patient"]
        timepoint = sample["timepoint"]

        mask0_nifti = nib.load(sample["mask0_path"])
        mask0_affine = mask0_nifti.affine
        mask0_np = mask0_nifti.get_fdata()
        if self.body_mask_dir:
            mask0_np = filter_lesions_within_body(mask0_np, sample["mask0_path"].replace(self.mask_folder, self.body_mask_dir))

        mask1_nifti = nib.load(sample["mask1_path"])
        mask1_affine = mask1_nifti.affine
        mask1_np = mask1_nifti.get_fdata()
        if self.body_mask_dir:
            mask1_np = filter_lesions_within_body(mask1_np, sample["mask1_path"].replace(self.mask_folder, self.body_mask_dir))

        mask0_threshold = (mask0_np != 0).astype(np.uint8)
        mask1_threshold = (mask1_np != 0).astype(np.uint8)
        cc0 = cc3d.connected_components(mask0_threshold, connectivity=26)
        cc1 = cc3d.connected_components(mask1_threshold, connectivity=26)
        del mask0_threshold, mask1_threshold

        lesion0_coords, recist0, _ = self.get_coordinates(cc0, mask0_np)
        lesion1_coords, recist1, _ = self.get_coordinates(cc1, mask1_np)
        del mask0_nifti, mask1_nifti, mask0_np, mask1_np

        image0 = torch.tensor(nib.load(sample["image0_path"]).get_fdata(), dtype=torch.float32).to(self.device)
        image1 = torch.tensor(nib.load(sample["image1_path"]).get_fdata(), dtype=torch.float32).to(self.device)

        image0, lesion0_coords, image1, lesion1_coords, _, indices0, indices1 = crop_and_adjust_matching_matrix(
            image0, lesion0_coords, image1, lesion1_coords,
            A_matching_matrix=None, crop_size=self.crop_size, return_indices=True,
        )
        recist0 = {new_i: recist0[old_i] for new_i, old_i in enumerate(indices0)}
        recist1 = {new_i: recist1[old_i] for new_i, old_i in enumerate(indices1)}

        org_lesion0_coords = lesion0_coords.copy()
        org_lesion1_coords = lesion1_coords.copy()

        no_lesions = len(lesion0_coords) == 0 and len(lesion1_coords) == 0
        if len(lesion0_coords) < 2 or len(lesion1_coords) < 2:
            lesion0_coords, lesion1_coords = self.add_synthetic_lesions(lesion0_coords, lesion1_coords, image0.shape)

        image0, kpts0 = resize_image_and_keypoints(image0, lesion0_coords, self.image_transform)
        image1, kpts1 = resize_image_and_keypoints(image1, lesion1_coords, self.image_transform)
        n0, n1 = len(lesion0_coords), len(lesion1_coords)

        P0 = np.array(convert_to_coordinates(kpts0))
        P1 = np.array(convert_to_coordinates(kpts1))
        A0, G0, H0, e0 = build_graphs(P0, n0, stg='fc', sym=True)
        A1, G1, H1, e1 = build_graphs(P1, n1, stg='fc', sym=True)

        return {
            'patient_ID': patient_ID,
            'graph_ID': timepoint,
            'timepoint': timepoint,
            'no_lesions': no_lesions,
            'Ps': [torch.Tensor(x).to(self.device) for x in [P0, P1]],
            'kpts': [kpts0, kpts1],
            'ns': [torch.tensor(x).to(self.device) for x in [n0, n1]],
            'images': [image0.unsqueeze(0), image1.unsqueeze(0)],
            'recist': [recist0, recist1],
            'labeled_masks': [cc0.astype(np.int32), cc1.astype(np.int32)],
            'image_paths': [sample["image0_path"], sample["image1_path"]],
            'mask_paths': [sample["mask0_path"], sample["mask1_path"]],
            'mask_affine': [mask0_affine, mask1_affine],
            'org_lesion0_coords': org_lesion0_coords,
            'org_lesion1_coords': org_lesion1_coords,
            'es': [torch.tensor(x).to(self.device) for x in [e0, e1]],
            'Gs': [torch.Tensor(x).to(self.device) for x in [G0, G1]],
            'Hs': [torch.Tensor(x).to(self.device) for x in [H0, H1]],
            'As': [torch.Tensor(x).to(self.device) for x in [A0, A1]],
        }


_LOADED_MODEL_PATH = None  # avoids reloading the ~612MB checkpoint on every call/patient


def get_patient_SOM(dataloader,
                     model_path,
                     model,
                     save_images=False,
                     device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                     save_path=None,
                     new_lesion_confidence_model=True, threshold_file=None, save_cc=False):
    """
    Runs inference on the patient by running the graph matching model, as well as getting the SOM between lesions
    """
    os.makedirs(save_path, exist_ok=True)
    global _LOADED_MODEL_PATH
    if _LOADED_MODEL_PATH != model_path:
        model.load_state_dict(torch.load(model_path, map_location=device)["model_state_dict"])
        _LOADED_MODEL_PATH = model_path
    model.threshold = json.load(open(threshold_file))["threshold"]
    model.eval()

    for batch in tqdm(dataloader, desc="Inference", leave=False):
        with torch.no_grad():
            patient = batch["patient_ID"][0]
            timepoint = batch["timepoint"]
            org_lesion0_coords = batch['org_lesion0_coords']
            org_lesion1_coords = batch['org_lesion1_coords']
            os.makedirs(os.path.join(save_path, patient), exist_ok=True)

            follow_up = batch["timepoint"][0].item()
            recist0, recist1 = batch["recist"]
            with open(os.path.join(save_path, patient, f"recist_{follow_up - 1}.json"), "w") as file:
                json.dump(convert_tensors(recist0), file, indent=4)
            with open(os.path.join(save_path, patient, f"recist_{follow_up}.json"), "w") as file:
                json.dump(convert_tensors(recist1), file, indent=4)

            outputs = model(batch)
            predicted_matching_matrix = outputs["perm_mat"].squeeze(0).detach().cpu()
            probability_matching_matrix = outputs["ds_mat"].squeeze(0).detach().cpu()
            predicted_matching_matrix = predicted_matching_matrix[:len(org_lesion0_coords), :len(org_lesion1_coords)]
            probability_matching_matrix = probability_matching_matrix[:len(org_lesion0_coords), :len(org_lesion1_coords)]

            torch.save(predicted_matching_matrix, os.path.join(save_path, patient, f"prediction_{follow_up}.pt"))
            torch.save(probability_matching_matrix, os.path.join(save_path, patient, f"probability_{follow_up}.pt"))

            if save_images and follow_up != 100:
                image0_path, image1_path = batch["image_paths"]
                shutil.copy(image0_path[0], os.path.join(save_path, patient, f"{patient}_{follow_up - 1}.nii.gz"))
                shutil.copy(image1_path[0], os.path.join(save_path, patient, f"{patient}_{follow_up}.nii.gz"))

                cc0, cc1 = batch["labeled_masks"]
                mask0_affine, mask1_affine = batch["mask_affine"]

                if follow_up == 2 and os.path.exists(os.path.join(save_path, patient, "prediction_100.pt")):
                    longitudinal_lesions = check_longitudinal_matching(os.path.join(save_path, patient))
                else:
                    longitudinal_lesions = None
                predicted_mask0, predicted_mask1, out_cc0, out_cc1, recist0, recist1 = make_predicted_images(
                    cc0.squeeze(0), cc1.squeeze(0), recist0, recist1, predicted_matching_matrix,
                    longitudinal_lesions, new_lesion_confidence_model,
                )
                new_mask0_img = nib.Nifti1Image(predicted_mask0, mask0_affine.squeeze(0).numpy())
                new_mask1_img = nib.Nifti1Image(predicted_mask1, mask1_affine.squeeze(0).numpy())
                if save_cc:
                    cc0_img = nib.Nifti1Image(out_cc0, mask0_affine.squeeze(0).numpy())
                    cc1_img = nib.Nifti1Image(out_cc1, mask1_affine.squeeze(0).numpy())

                if timepoint == 1:
                    nib.save(new_mask0_img, os.path.join(save_path, patient, f"{patient}_{follow_up - 1}_pred_mask.nii.gz"))
                nib.save(new_mask1_img, os.path.join(save_path, patient, f"{patient}_{follow_up}_pred_mask.nii.gz"))
                if save_cc:
                    if timepoint == 1:
                        nib.save(cc0_img, os.path.join(save_path, patient, f"{patient}_{follow_up - 1}_pred_cc.nii.gz"))
                    nib.save(cc1_img, os.path.join(save_path, patient, f"{patient}_{follow_up}_pred_cc.nii.gz"))

            del batch, outputs
            torch.cuda.empty_cache()


def get_irecist_score(patient_dir, use_new_lesions=True, use_all_lesions=True, new_lesion_confidence_model=True,
                       volume_boundary_min=-65, volume_boundary_max=73,
                       recist_boundary_min=-30, recist_boundary_max=20):
    """
    Gets the iRECIST score from the results from get_patient_SOM. 
    """
    patient = os.path.basename(patient_dir)
    predictions = sorted(
        f for f in os.listdir(patient_dir)
        if f.endswith(".pt") and f.startswith("prediction") and "100" not in f
    )

    baseline_recist = json.load(open(os.path.join(patient_dir, "recist_0.json")))
    # Target lesions must measure > 1mm.
    baseline_recist = {key: value for key, value in baseline_recist.items() if value['recist'] > 1}

    if use_all_lesions or len(baseline_recist) < 5:
        target_lesions = baseline_recist
    else:
        random_keys = random.sample(list(baseline_recist.keys()), 5)
        target_lesions = {key: baseline_recist[key] for key in random_keys}

    SOM_baseline_volume = np.sum([v["volume"] for v in target_lesions.values()])
    SOM_baseline_recist = np.sum([v["recist"] for v in target_lesions.values()])
    SOM_volume = [SOM_baseline_volume]
    SOM_recist = [SOM_baseline_recist]
    seg_lesions = [len(baseline_recist)]
    new_lesions = [np.nan]
    target_lesions_idx = [int(key) for key in target_lesions]

    recist_dicts = [baseline_recist]  # per-timepoint recist dicts, in order
    match_matrices = []  # per-followup predicted match matrix, in order

    for follow_up in predictions:
        n = int(follow_up.split(".pt")[0].split("_")[-1])
        follow_up_matches = torch.load(os.path.join(patient_dir, follow_up), weights_only=True)
        follow_up_recist = json.load(open(os.path.join(patient_dir, f"recist_{n}.json")))
        match_matrices.append(follow_up_matches)
        recist_dicts.append(follow_up_recist)

        # Follow each current target lesion forward to whichever follow-up lesion it matched.
        follow_up_target_lesion = []
        for row in target_lesions_idx:
            matching_cols = torch.where(follow_up_matches[row] == 1)[0]
            if matching_cols.numel() > 0:
                follow_up_target_lesion.append(int(matching_cols[0]))

        som_follow_up_volume = [v["volume"] for k, v in follow_up_recist.items() if int(k) in follow_up_target_lesion]
        SOM_volume.append(np.sum(som_follow_up_volume))
        som_follow_up_recist = [v["recist"] for k, v in follow_up_recist.items() if int(k) in follow_up_target_lesion]
        SOM_recist.append(np.sum(som_follow_up_recist))
        seg_lesions.append(len(follow_up_recist))

        # New lesions: follow-up lesions with no baseline match at all, optionally filtered to
        # only the confident ones (vote == 3), and (for the second follow-up) excluding lesions
        # that already appeared-and-matched earlier in the baseline-vs-final comparison.
        new_lesions_idx = torch.where(torch.sum(follow_up_matches, axis=0) == 0)[0]
        if new_lesion_confidence_model:
            new_lesions_idx = torch.tensor([
                idx for idx in new_lesions_idx
                if follow_up_recist[str(int(idx))]["vote"] == 3
            ])
        if n == 2:
            long_lesions = check_longitudinal_matching(patient_dir)
            new_lesions_idx = new_lesions_idx[~torch.isin(new_lesions_idx, long_lesions)]
        new_lesions.append(len(new_lesions_idx))

        target_lesions_idx = follow_up_target_lesion

    irecist_scores_volume, SOM_difference_volume = calculate_score(
        SOM_volume, new_lesions, use_new_lesions=use_new_lesions,
        boundary_min=volume_boundary_min, boundary_max=volume_boundary_max,
    )
    irecist_scores_recist, SOM_difference_recist = calculate_score(
        SOM_recist, new_lesions, use_new_lesions=use_new_lesions,
        boundary_min=recist_boundary_min, boundary_max=recist_boundary_max,
    )

    tracking_dict = _build_tracking_dict(baseline_recist, recist_dicts, match_matrices)

    return tracking_dict, irecist_scores_volume, irecist_scores_recist, SOM_difference_volume, SOM_difference_recist, new_lesions, seg_lesions


def _build_tracking_dict(baseline_recist, recist_dicts, match_matrices):
    """Builds a dictionary that indicates which lesions are tracked over time"""
    tracking_dict = {}
    track_counter = 0
    timepoints = ["baseline"] + [f"FU{i}" for i in range(1, len(recist_dicts))]
    n_tp = len(timepoints)
    used = [set() for _ in range(n_tp)] 

    def follow_forward(prev_idx, from_t):
        track = {}
        for t_idx in range(from_t, len(match_matrices)):
            matches = torch.where(match_matrices[t_idx][prev_idx] == 1)[0]
            if matches.numel() == 0:
                break
            curr_idx = int(matches[0])
            curr_recist = recist_dicts[t_idx + 1]
            track[timepoints[t_idx + 1]] = curr_recist[str(curr_idx)]["label"]
            used[t_idx + 1].add(curr_idx)
            prev_idx = curr_idx
        return track

    # Tracks starting at baseline.
    for lesion_id in baseline_recist:
        idx = int(lesion_id)
        used[0].add(idx)
        track = {tp: None for tp in timepoints}
        track["baseline"] = baseline_recist[lesion_id]["label"]
        track.update(follow_forward(idx, 0))
        tracking_dict[f"track_{track_counter}"] = track
        track_counter += 1

    # Tracks for lesions that first appear at a later timepoint ("new lesions").
    for t in range(1, n_tp):
        recist = recist_dicts[t]
        for lesion_id in recist:
            idx = int(lesion_id)
            if idx in used[t]:
                continue
            used[t].add(idx)
            track = {tp: None for tp in timepoints}
            track[timepoints[t]] = recist[lesion_id]["label"]
            track.update(follow_forward(idx, t))
            tracking_dict[f"track_{track_counter}"] = track
            track_counter += 1

    return tracking_dict


def get_recist_results(patient_dir, use_new_lesions=True, use_all_lesions=True,
                        new_lesion_confidence_model=True, save_tracking_masks=False,
                        volume_boundary_min=-65, volume_boundary_max=73,
                        recist_boundary_min=-30, recist_boundary_max=20):
    """
    Runs iRECIST scoring
    """
    patient = os.path.basename(patient_dir)

    tracking_dict, predicted_scores_volume, predicted_scores_recist, SOMs_volume, SOMs_recist, new_lesions, segmented_lesions = get_irecist_score(
        patient_dir,
        use_all_lesions=use_all_lesions,
        use_new_lesions=use_new_lesions,
        new_lesion_confidence_model=new_lesion_confidence_model,
        volume_boundary_min=volume_boundary_min, volume_boundary_max=volume_boundary_max,
        recist_boundary_min=recist_boundary_min, recist_boundary_max=recist_boundary_max,
    )

    with open(os.path.join(patient_dir, "tracking_dict.json"), "w") as file:
        json.dump(tracking_dict, file, indent=4)

    if save_tracking_masks:
        make_tracking_masks(patient_dir)

    all_results = {
        f"{patient}_1": {
            "Network_volume": predicted_scores_volume[1],
            "Network_recist": predicted_scores_recist[1],
            "New Lesions": new_lesions[1],
            "Volume_percentage_change": SOMs_volume[1],
            "RECIST_percentage_change": SOMs_recist[1],
            "Segmented_image0": segmented_lesions[0],
            "Segmented_image1": segmented_lesions[1],
        }
    }
    if len(predicted_scores_volume) == 3:
        all_results[f"{patient}_2"] = {
            "Network_volume": predicted_scores_volume[2],
            "Network_recist": predicted_scores_recist[2],
            "New Lesions": new_lesions[2],
            "Volume_percentage_change": SOMs_volume[2],
            "RECIST_percentage_change": SOMs_recist[2],
            "Segmented_image0": segmented_lesions[1],
            "Segmented_image1": segmented_lesions[2],
        }

    with open(os.path.join(patient_dir, "recist_results.json"), "w") as file:
        json.dump(all_results, file, indent=4)

    return all_results
