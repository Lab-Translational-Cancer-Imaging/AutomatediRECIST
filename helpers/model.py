import os
import torch.nn as nn
from torch import Tensor
from VGG import *

import ThinkMatch
from ThinkMatch.src.lap_solvers.sinkhorn import Sinkhorn
from ThinkMatch.src.gconv import Siamese_Gconv
from ThinkMatch.models.PCA.affinity_layer import Affinity
from ThinkMatch.src.lap_solvers.hungarian import hungarian
from ThinkMatch.src.loss_func import *

# Model inspired by: PCA-GM graph-matching model, inspired by Wang. et al
# R. Wang, J. Yan, and X. Yang, ‘Combinatorial Learning of Robust Deep Graph Matching: An Embedding Based Approach’, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 6, pp. 6984–7000, Jun. 2023, doi: 10.1109/TPAMI.2020.3005590.


# --- Bayesian match-probability ---
CALIBRATION_DIR = os.environ.get(
    "GM_CALIBRATION_DIR",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..",
        "trained_network",
    ),
)

class BayesianMatchProbabilityTorch:
    def __init__(self, device='cuda'):
        """
        Bayesian matching probability model 
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # Load the .pt files onto GPU (for fast access)
        self.bin_centers = torch.load(os.path.join(CALIBRATION_DIR, "bin_centers_adjusted.pt")).to(self.device)
        self.P_M_given_d = torch.load(os.path.join(CALIBRATION_DIR, "P_M_given_d_adjusted.pt")).to(self.device)

    def forward(self, kpts3, kpts4):
        """
        Compute Bayesian probability P(M | d) 
        """
        kpts3 = kpts3.T.to(self.device, dtype=torch.float64)
        kpts4 = kpts4.T.to(self.device, dtype=torch.float64)
        distances = torch.cdist(kpts3, kpts4, p=2)
        probabilities = torch_interp(distances, self.bin_centers, self.P_M_given_d)

        return (probabilities).to(dtype=torch.float32)

    def __call__(self, kpts3, kpts4):
        return self.forward(kpts3, kpts4)

def torch_interp(x, xp, fp):
    inds = torch.searchsorted(xp, x, right=True)
    below = inds == 0
    above = inds == xp.shape[0]
    
    inds = torch.clamp(inds, 1, xp.shape[0] - 1)

    x0 = xp[inds - 1]
    x1 = xp[inds]
    y0 = fp[inds - 1]
    y1 = fp[inds]

    slope = (y1 - y0) / (x1 - x0 + 1e-8)
    out = y0 + slope * (x - x0)

    out[below] = 0.0
    out[above] = 0.0

    return out


class PCA(nn.Module):
    """
    PCA-GM graph-matching model, inspired by Wang. et al: R. Wang, J. Yan, and X. Yang, ‘Combinatorial Learning of Robust Deep Graph Matching: An Embedding Based Approach’, IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 45, no. 6, pp. 6984–7000, Jun. 2023, doi: 10.1109/TPAMI.2020.3005590.
    """

    def __init__(self, image_size = (256,128,128), pos_weight = 2):
        super(PCA, self).__init__()
        self.network = VGG16_base()

        self.image_size = image_size
        self.features = 1024
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.l2norm = nn.LocalResponseNorm(self.features, alpha=self.features, beta=0.5, k=0)
        self.bce_function = nn.BCEWithLogitsLoss(pos_weight = torch.tensor([pos_weight]).to(self.device))
        self.threshold = None
        self.distance_affinity = BayesianMatchProbabilityTorch()

        self.gnn_layer = 2
        self.sinkhorn = Sinkhorn(max_iter=20, epsilon=1.0e-10, tau=0.005)

        for i in range(self.gnn_layer):
            gnn_layer = Siamese_Gconv(self.features, self.features)
            self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            self.add_module('affinity_{}'.format(i), Affinity(self.features))
            if i == self.gnn_layer - 1:  # only second last layer will have cross-graph module
                self.add_module('cross_graph_{}'.format(i), nn.Linear(self.features * 2, self.features))

    def forward(self, batch):
        src, tgt = batch['images'][0].to(self.device), batch['images'][1].to(self.device)
        A0, A1 = batch['As'][0].squeeze(0).to(self.device), batch['As'][1].squeeze(0).to(self.device)

        kpts1, kpts2 = batch['kpts'][0].squeeze(0).to(self.device), batch['kpts'][1].squeeze(0).to(self.device)
        P0, P1 = batch["Ps"][0].to(self.device), batch["Ps"][1].to(self.device)
        n0, n1 = batch["ns"]
        n0 = n0.to(self.device)
        n1 = n1.to(self.device)
        n_points = [n0, n1]

        src_node = self.network.node_layers(src)
        src_edge = self.network.edge_layers(src_node)
        tgt_node = self.network.node_layers(tgt)
        tgt_edge = self.network.edge_layers(tgt_node)

        src_node = self.l2norm(src_node)
        src_edge = self.l2norm(src_edge)
        tgt_node = self.l2norm(tgt_node)
        tgt_edge = self.l2norm(tgt_edge)

        U_src = feature_align(src_node, P0, n0, self.image_size)
        F_src = feature_align(src_edge, P0, n0, self.image_size)
        U_tgt = feature_align(tgt_node, P1, n1, self.image_size)
        F_tgt = feature_align(tgt_edge, P1, n1, self.image_size)
        emb1, emb2 = torch.cat((U_src, F_src), dim=1).transpose(1, 2), torch.cat((U_tgt, F_tgt), dim=1).transpose(1, 2)

        d = self.distance_affinity(kpts1, kpts2)
        for i in range(self.gnn_layer):
            gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
            emb1, emb2 = gnn_layer([A0.unsqueeze(0), emb1], [A1.unsqueeze(0), emb2])
            affinity = getattr(self, 'affinity_{}'.format(i))

            s_feature = affinity(emb1, emb2)
            s_sinkhorn = self.sinkhorn(s_feature, n_points[0], n_points[1])
            s = s_sinkhorn * d

            if i == self.gnn_layer - 1:
                cross_graph = getattr(self, 'cross_graph_{}'.format(i))
                new_emb1 = cross_graph(torch.cat((emb1, torch.bmm(s_sinkhorn, emb2)), dim=-1))
                new_emb2 = cross_graph(torch.cat((emb2, torch.bmm(s_sinkhorn.transpose(1, 2), emb1)), dim=-1))
                emb1 = new_emb1
                emb2 = new_emb2

        perm_mat = hungarian(s, n_points[0], n_points[1]) * s
        predicted_perm = (perm_mat > self.threshold).int()
        return {
            'ds_mat': s,
            'perm_mat': predicted_perm,
            'distance_affinity': d,
            'combined_affinity': s,
        }


def feature_align(raw_feature: Tensor,
                       P: Tensor, 
                       ns_t: Tensor, 
                       ori_size: tuple, 
                       device=None) -> Tensor:
    r"""
    Perform feature alignment on a 3D feature volume.
    """
    if device is None:
        device = raw_feature.device

    batch_num = raw_feature.shape[0]
    channel_num = raw_feature.shape[1]
    n_max = P.shape[1]

    # Convert original size to tensor (order: width, height, depth)
    ori_size_tensor = torch.tensor(ori_size, dtype=torch.float32, device=device)
    
    # Prepare output tensor
    F = torch.zeros(batch_num, channel_num, n_max, dtype=torch.float32, device=device)
    
    for idx, feature in enumerate(raw_feature):
        n = ns_t[idx]
        # feature has shape (C, D, H, W). 
        feat_size = torch.as_tensor([feature.shape[1], feature.shape[2], feature.shape[3]], 
                                    dtype=torch.float32, device=device)
        _P = P[idx, 0:n]  # (n x 3) points for this instance
        interp_3d(feature, _P, ori_size_tensor, feat_size, out=F[idx, :, 0:n], device=device)
        
    return F

def interp_3d(z: Tensor, 
              P: Tensor, 
              ori_size: Tensor, 
              feat_size: Tensor, 
              out=None, 
              device=None) -> Tensor:
    r"""
    Interpolate within a 3D grid space.
    """
    if device is None:
        device = z.device

    # Compute the step size (how much one feature pixel represents in the original image)
    step = ori_size / feat_size
    if out is None:
        out = torch.zeros(z.shape[0], P.shape[0], dtype=torch.float32, device=device)

    # For each point in P, convert its coordinate from the original image scale to the feature map scale
    for i, p in enumerate(P):
        # p is (x, y, z); apply the transformation analogous to the 2D case
        p_transformed = (p - step / 2) / ori_size * feat_size
        # p_transformed is now in feature coordinate space (x corresponds to W, y to H, z to D)
        out[:, i] = trilinear_interpolate(z, p_transformed[0], p_transformed[1], p_transformed[2], device=device)
    
    return out

def trilinear_interpolate(im: Tensor, x: Tensor, y: Tensor, z: Tensor, device=None) -> Tensor:
    r"""
    Perform trilinear interpolation on a 3D feature volume at a given (x, y, z) coordinate.
    
    """
    if device is None:
        device = im.device

    # Ensure coordinates are float tensors on the correct device
    x = x.to(torch.float32).to(device)
    y = y.to(torch.float32).to(device)
    z = z.to(torch.float32).to(device)

    # Compute the floor and ceil indices for each coordinate
    x0 = torch.floor(x)
    x1 = x0 + 1
    y0 = torch.floor(y)
    y1 = y0 + 1
    z0 = torch.floor(z)
    z1 = z0 + 1

    x0 = torch.clamp(x0, 0, im.shape[1] - 1)
    x1 = torch.clamp(x1, 0, im.shape[1] - 1)
    y0 = torch.clamp(y0, 0, im.shape[2] - 1)
    y1 = torch.clamp(y1, 0, im.shape[2] - 1)
    z0 = torch.clamp(z0, 0, im.shape[3] - 1)
    z1 = torch.clamp(z1, 0, im.shape[3] - 1)

    # Convert indices to integers.
    x0_i = x0.to(torch.int64)
    x1_i = x1.to(torch.int64)
    y0_i = y0.to(torch.int64)
    y1_i = y1.to(torch.int64)
    z0_i = z0.to(torch.int64)
    z1_i = z1.to(torch.int64)

    # Gather the values from the 8 neighboring corners.
    I000 = im[:, x0_i, y0_i, z0_i]  # corner at (x0, y0, z0)
    I001 = im[:, x0_i, y0_i, z1_i]  # (x0, y0, z1)
    I010 = im[:, x0_i, y1_i, z0_i]  # (x0, y1, z0)
    I011 = im[:, x0_i, y1_i, z1_i]  # (x0, y1, z1)
    I100 = im[:, x1_i, y0_i, z0_i]  # (x1, y0, z0)
    I101 = im[:, x1_i, y0_i, z1_i]  # (x1, y0, z1)
    I110 = im[:, x1_i, y1_i, z0_i]  # (x1, y1, z0)
    I111 = im[:, x1_i, y1_i, z1_i]  # (x1, y1, z1)

    # Handle the case where floor and ceil indices are identical.
    if x0 == x1:
        x0 = x0 - 1 if x0 > 0 else x0
        x1 = x1 + 1 if x1 < im.shape[1] - 1 else x1
    if y0 == y1:
        y0 = y0 - 1 if y0 > 0 else y0
        y1 = y1 + 1 if y1 < im.shape[2] - 1 else y1
    if z0 == z1:
        z0 = z0 - 1 if z0 > 0 else z0
        z1 = z1 + 1 if z1 < im.shape[3] - 1 else z1

    # Recompute the fractional differences after adjustments.
    dx = x - x0
    dy = y - y0
    dz = z - z0

    # Compute interpolation weights for each corner.
    w000 = (1 - dx) * (1 - dy) * (1 - dz)
    w001 = (1 - dx) * (1 - dy) * dz
    w010 = (1 - dx) * dy * (1 - dz)
    w011 = (1 - dx) * dy * dz
    w100 = dx * (1 - dy) * (1 - dz)
    w101 = dx * (1 - dy) * dz
    w110 = dx * dy * (1 - dz)
    w111 = dx * dy * dz

    # Combine the corner values weighted by their corresponding weights.
    out = (I000 * w000 + I001 * w001 + I010 * w010 + I011 * w011 +
           I100 * w100 + I101 * w101 + I110 * w110 + I111 * w111)
    return out
