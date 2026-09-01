import os
import json
import colorsys
from collections import Counter

import numpy as np
import torch
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.patches import ConnectionPatch

GRAY = (0.6, 0.6, 0.6, 1.0)
GOLDEN_ANGLE = 0.6180339887498949  


def orient_slice(img2d):
    return img2d.T


def orient_point(row, col):
    """The coordinate transpose."""
    return col, row


def get_rc(centroids, idx):
    _, row, col = centroids[idx]
    return orient_point(row, col)


def representative_slice(centroids, fallback_shape):
    if not centroids:
        return fallback_shape // 2
    slice_counts = Counter(c[0] for c in centroids.values())
    return slice_counts.most_common(1)[0][0]


def blank_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def plot_components(ax, image, cc, centroids, labels, slc, title):
    """Figure: connected components, one color per lesion, centroid dot in the same color."""
    ax.imshow(orient_slice(image[slc, :, :]), cmap="gray")
    cc_slice = orient_slice(cc[slc, :, :])
    present_labels = sorted(int(l) for l in np.unique(cc_slice) if l != 0)
    comp_cmap = cm.get_cmap("tab20", max(len(present_labels), 1))
    label_to_color = {l: comp_cmap(i) for i, l in enumerate(present_labels)}
    overlay = np.zeros((*cc_slice.shape, 4))
    for l, color in label_to_color.items():
        overlay[cc_slice == l] = color
    ax.imshow(overlay, alpha=0.5)
    for idx, lab in labels.items():
        row, col = get_rc(centroids, idx)
        color = label_to_color.get(int(lab), GRAY)
        ax.scatter([col], [row], c=[color], edgecolors="k", linewidth=0.5, s=80, zorder=3)
    ax.set_title(title)
    blank_axes(ax)


def plot_lesion_graph(ax, image, centroids, slc, node_color, title):
    """Figure: the fully-connected per-timepoint graph (build_graphs(..., stg='fc')) fed
    into the matching model, drawn over the scan."""
    ax.imshow(orient_slice(image[slc, :, :]), cmap="gray")
    idxs = list(centroids.keys())
    pts = {i: get_rc(centroids, i) for i in idxs}
    for a in range(len(idxs)):
        for b in range(a + 1, len(idxs)):
            r0, c0 = pts[idxs[a]]
            r1, c1 = pts[idxs[b]]
            ax.plot([c0, c1], [r0, r1], color="white", linewidth=0.5, alpha=0.5, zorder=1)
    rows = [p[0] for p in pts.values()]
    cols = [p[1] for p in pts.values()]
    ax.scatter(cols, rows, c=node_color, edgecolors="k", linewidth=0.5, s=80, zorder=2)
    ax.set_title(title)
    blank_axes(ax)
    return pts


def plot_tracked(ax, image, cc, label_color, slc, title):
    """Figure: final tracked segmentation, colored by tracking_dict so the same
    physical lesion gets the same color in both panels."""
    ax.imshow(orient_slice(image[slc, :, :]), cmap="gray")
    cc_slice = orient_slice(cc[slc, :, :])
    overlay = np.zeros((*cc_slice.shape, 4))
    for lab, color in label_color.items():
        overlay[cc_slice == lab] = color
    ax.imshow(overlay, alpha=0.6)
    ax.set_title(title)
    blank_axes(ax)


def visualize_patient(results_folder, patient, viz_slice=None, display_name=None,
                       new_lesion_confidence_model=None):
    """
    Six figures for one patient:

      1. Scans
      2. Segmentation (overlay)
      3. Connected components
      4. Graph matching (the fully-connected per-timepoint graph plus a line for
         every lesion pair the model matched)
      5. Match probabilities
      6. Tracked lesions
    """
    label = display_name or patient
    patient_dir = os.path.join(results_folder, patient)

    recist0 = json.load(open(os.path.join(patient_dir, "recist_0.json")))
    recist1 = json.load(open(os.path.join(patient_dir, "recist_1.json")))
    prediction = torch.load(os.path.join(patient_dir, "prediction_1.pt"), weights_only=True)
    probability = torch.load(os.path.join(patient_dir, "probability_1.pt"), weights_only=True)
    tracking_dict = json.load(open(os.path.join(patient_dir, "tracking_dict.json")))
    recist_results = json.load(open(os.path.join(patient_dir, "recist_results.json")))

    image0 = nib.load(os.path.join(patient_dir, patient + "_0.nii.gz")).get_fdata()
    image1 = nib.load(os.path.join(patient_dir, patient + "_1.nii.gz")).get_fdata()


    cc0 = nib.load(os.path.join(patient_dir, patient + "_0_pred_cc.nii.gz")).get_fdata()
    cc1 = nib.load(os.path.join(patient_dir, patient + "_1_pred_cc.nii.gz")).get_fdata()

    centroids0 = {int(k): v["centroid"] for k, v in recist0.items()}  # [slice, row, col]
    centroids1 = {int(k): v["centroid"] for k, v in recist1.items()}
    label0 = {int(k): v["label"] for k, v in recist0.items()}
    label1 = {int(k): v["label"] for k, v in recist1.items()}

    slice0 = viz_slice if viz_slice is not None else representative_slice(centroids0, image0.shape[0])
    slice1 = viz_slice if viz_slice is not None else representative_slice(centroids1, image1.shape[0])

    track_ids = [k for k in tracking_dict if k.startswith("track_")]
    track_colors = {
        tid: colorsys.hsv_to_rgb((i * GOLDEN_ANGLE) % 1.0, 0.85, 0.95) + (1.0,)
        for i, tid in enumerate(track_ids)
    }
    label_color0, label_color1 = {}, {}
    for tid in track_ids:
        track = tracking_dict[tid]
        color = track_colors[tid]
        if track.get("baseline") is not None:
            label_color0[track["baseline"]] = color
        if track.get("FU1") is not None:
            label_color1[track["FU1"]] = color

    # --- Figure 1: raw scans ---
    fig1, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig1.suptitle(f"{label} — 1. Scans")
    ax.imshow(orient_slice(image0[slice0, :, :]), cmap="gray")
    ax.set_title("Baseline")
    blank_axes(ax)
    ax2.imshow(orient_slice(image1[slice1, :, :]), cmap="gray")
    ax2.set_title("Follow-up 1")
    blank_axes(ax2)
    plt.tight_layout()
    plt.show()

    # --- Figure 2: segmentation overlaid on the scan, semi-transparent ---
    fig2, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig2.suptitle(f"{label} — 2. Segmentation (overlay)")
    for ax_, image, cc, slc, title in [(ax, image0, cc0, slice0, "Baseline"), (ax2, image1, cc1, slice1, "Follow-up 1")]:
        ax_.imshow(orient_slice(image[slc, :, :]), cmap="gray")
        mask = orient_slice(cc[slc, :, :] != 0)
        overlay = np.zeros((*mask.shape, 4))
        overlay[mask] = (1.0, 0.0, 0.0, 0.4)  # red, semi-transparent
        ax_.imshow(overlay)
        ax_.set_title(title)
        blank_axes(ax_)
    plt.tight_layout()
    plt.show()

    # --- Figure 3: connected components ---
    fig3, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig3.suptitle(f"{label} — 3. Connected components (centroids from all slices projected onto this view)")
    plot_components(ax, image0, cc0, centroids0, label0, slice0, "Baseline")
    plot_components(ax2, image1, cc1, centroids1, label1, slice1, "Follow-up 1")
    plt.tight_layout()
    plt.show()

    # --- Figure 4: graph matching ---
    fig4, (ax4a, ax4b) = plt.subplots(1, 2, figsize=(12, 6))
    fig4.suptitle(f"{label} — 4. Graph matching")
    pts0 = plot_lesion_graph(ax4a, image0, centroids0, slice0, "tab:blue", "Baseline")
    pts1 = plot_lesion_graph(ax4b, image1, centroids1, slice1, "tab:red", "Follow-up 1")

    matches = torch.nonzero(prediction == 1, as_tuple=False).tolist()
    match_cmap = cm.get_cmap("tab20", max(len(matches), 1))
    n_matches = 0
    for k, (i0, i1) in enumerate(matches):
        if i0 in pts0 and i1 in pts1:
            r0, c0 = pts0[i0]
            r1, c1 = pts1[i1]
            con = ConnectionPatch(
                xyA=(c0, r0), xyB=(c1, r1), coordsA="data", coordsB="data",
                axesA=ax4a, axesB=ax4b, color=match_cmap(k), linewidth=2,
            )
            fig4.add_artist(con)
            n_matches += 1
    plt.tight_layout()
    plt.show()

 
    unmatched_col_sums = torch.sum(prediction, axis=0)
    raw_new_lesion_idx = [i for i in torch.where(unmatched_col_sums == 0)[0].tolist() if i in centroids1]
    discouraged_new_lesion_idx = [i for i in raw_new_lesion_idx if recist1[str(i)]["vote"] != 3]
    n_new_candidates = len(raw_new_lesion_idx)
    n_discouraged = len(discouraged_new_lesion_idx)
    n_confident_new = n_new_candidates - n_discouraged

    # --- Figure 5: match probabilities (probability_1.pt)
    fig5, ax5 = plt.subplots(figsize=(0.35 * probability.shape[1] + 3, 0.35 * probability.shape[0] + 2))
    fig5.suptitle(f"{label} — 5. Match probabilities")
    im = ax5.imshow(probability.numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    fig5.colorbar(im, ax=ax5, label="predicted match probability")
    predicted_rc = torch.nonzero(prediction == 1, as_tuple=False).tolist()
    for r, c in predicted_rc:
        ax5.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="red", linewidth=1.5))
    ax5.set_xlabel("Follow-up 1 lesion index")
    ax5.set_ylabel("Baseline lesion index")
    ax5.set_title("Rows = baseline, columns = follow-up; red boxes = predicted matches")
    plt.tight_layout()
    plt.show()

    # --- Figure 6: final tracked segmentation ---
    fig6, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig6.suptitle(f"{label} — 6. Tracked lesions (same color = same longitudinal lesion)")
    plot_tracked(ax, image0, cc0, label_color0, slice0, "Baseline")
    plot_tracked(ax2, image1, cc1, label_color1, slice1, "Follow-up 1")
    plt.tight_layout()
    plt.show()

    result = recist_results.get(patient + "_1", {})
    print(
        f"Segmented lesions: baseline={result.get('Segmented_image0')}, follow-up={result.get('Segmented_image1')}   "
        f"Matched pairs: {n_matches}"
    )
    print(
        f"New lesion candidates (unmatched in follow-up): {n_new_candidates}   "
        f"confidence-model would keep: {n_confident_new} (vote==3)   "
        f"discouraged/filtered out: {n_discouraged} (vote!=3)   "
        f"reported 'New Lesions' for this run (new_lesion_confidence_model={new_lesion_confidence_model}): {result.get('New Lesions')}"
    )
    print(
        f"iRECIST (volume): {result.get('Network_volume')}  "
        f"({result.get('Volume_percentage_change'):+.1f}% volume change)"
    )
    print(
        f"iRECIST (RECIST): {result.get('Network_recist')}  "
        f"({result.get('RECIST_percentage_change'):+.1f}% sum-of-diameters change)"
    )
