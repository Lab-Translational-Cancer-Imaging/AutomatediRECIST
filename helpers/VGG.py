import torch
import torch.nn as nn

# Adjusted from Wang et al.
class Conv3DBlockNodeRF8(nn.Module):
    def __init__(self, in_channels, out_channels, use_pool=True):
        super().__init__()
        self.use_pool = use_pool
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        if use_pool:
            self.maxpool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        if self.use_pool:
            x = self.maxpool(x)
        return x

class node_layers_RF8(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.layer1 = Conv3DBlockNodeRF8(1, 64, use_pool=True)
        self.layer2 = Conv3DBlockNodeRF8(64, 128, use_pool=True)
        self.layer3 = Conv3DBlockNodeRF8(128, 256, use_pool=False)
        self.layer4 = nn.Sequential(
            nn.Conv3d(256, embedding_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

class Conv3DBlockEdgeRF32(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.maxpool2 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.maxpool3 = nn.MaxPool3d(kernel_size=2, stride=2)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.bn(x)
        x = self.relu(x)
        x = self.maxpool1(x)
        x = self.maxpool2(x)
        x = self.maxpool3(x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class edge_layers_RF32(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.layer1 = Conv3DBlockEdgeRF32(embedding_dim, embedding_dim)
        self.layer2 = nn.Sequential(
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x

# FinalLayers unchanged but embedding_dim parameterized
class FinalLayers(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(embedding_dim),
            nn.ReLU(inplace=True)
        )
        self.final_layers_max = nn.AdaptiveMaxPool3d((1, 1, 1))
        self.final_layers_avg = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.layers(x)
        out_max = self.final_layers_max(x)
        out_avg = self.final_layers_avg(x)
        return out_max, out_avg

class VGG16_base(nn.Module):
    def __init__(self, embedding_dim=512, GCAN=False, NGM=False):
        super().__init__()
        self.GCAN = GCAN
        self.NGM = NGM
        self.embedding_dim = embedding_dim
        self.node_layers = node_layers_RF8(embedding_dim=embedding_dim)
        self.edge_layers = edge_layers_RF32(embedding_dim=embedding_dim)
        if self.GCAN:
            final_layers = FinalLayers(embedding_dim=embedding_dim)
            self.final_layers_max = final_layers.final_layers_max
            self.final_layers_avg = final_layers.final_layers_avg
        if self.NGM:
            self.final_layers = FinalLayers(embedding_dim=embedding_dim).layers

    def forward(self, x):
        node_out = self.node_layers(x)
        edge_out = self.edge_layers(node_out)
        if self.GCAN:
            final_out_max = self.final_layers_max(edge_out)
            final_out_avg = self.final_layers_avg(edge_out)
            return node_out, edge_out, final_out_max, final_out_avg
        elif self.NGM:
            final_out = self.final_layers(edge_out)
            return node_out, edge_out, final_out
        else:
            return node_out, edge_out
