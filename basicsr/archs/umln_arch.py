import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import ops
from basicsr.utils.registry import ARCH_REGISTRY
import math
import numpy as np
import cv2


class GDFN(nn.Module):
    r'''
    gated-dconv feed-forward network
    '''

    def __init__(self, dim):
        super().__init__()
        mid_dim = dim
        self.first = nn.Conv2d(dim, 2 * mid_dim, 1)
        self.high_DW = nn.Conv2d(mid_dim, mid_dim, 3, 1, 1, groups=mid_dim)
        self.low_DW = nn.Conv2d(mid_dim, mid_dim, 3, 1, 1, groups=mid_dim)
        self.act = nn.GELU()
        self.last = nn.Conv2d(mid_dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        x = self.first(x)
        high = self.high_DW(x[:, :c, :, :])
        high = self.act(high)
        low = self.low_DW(x[:, c:, :, :])
        x = self.last(high * low)
        return x


class MPA(nn.Module):
    r'''
    multi-scale pattern attention
    '''

    def __init__(self,
                 dim,):
        super().__init__()
        self.dim = dim

        self.pool1 = nn.MaxPool2d(4, 2, 1)
        self.pool2 = nn.MaxPool2d(8, 4, 2)
        self.pool3 = nn.MaxPool2d(16, 8, 4)
        self.pool4 = nn.MaxPool2d(16, 16)

        self.p1 = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.p2 = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.p3 = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.p4 = nn.Parameter(torch.zeros((1, dim, 1, 1)))
        self.pv = nn.Parameter(torch.zeros((1, dim, 1, 1)))


        self.CGDConv = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        )

        self.mCGDConv = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        )

        self.CGDConv0 = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        )

    def forward(self, x):

        _, _, h, w = x.shape
        x0 = self.CGDConv0(x)

        ###########  unified multi-scale feature extraction and weighted aggregation (UMFEWA)  #############

        x1 = self.pool1(x)
        x2 = self.pool2(x)
        x3 = self.pool3(x)
        x4 = self.pool4(x)
        xv = torch.var(x, dim=(-2, -1), keepdim=True)

        x4 = self.p4 * self.mCGDConv(x4) + self.pv * xv
        x3 = self.p3 * self.mCGDConv(x3) + F.interpolate(x4, size=(h//8, w//8), mode='nearest')
        x2 = self.p2 * self.mCGDConv(x2) + F.interpolate(x3, size=(h//4, w//4), mode='nearest')
        x1 = self.p1 * self.mCGDConv(x1) + F.interpolate(x2, size=(h//2, w//2), mode='nearest')
        xw = x + F.interpolate(x1, size=(h, w), mode='nearest')

        #####################################################################################################

        x = x * self.CGDConv(xw)
        x = self.conva(x + x0)

        return x


class HIE(nn.Module):
    r'''
    high-frequency information enhancement
    '''

    def __init__(self,
                 dim,):
        super().__init__()
        hidden_dim = int(dim * 1)
        self.conv_0 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 3, 1, 1, groups=dim),
        )

    def forward(self, x):
        x = self.conv_0(x)
        return x

class DFEB(nn.Module):
    r'''
    deep feature extraction block
    '''

    def __init__(self,
                 dim,
                 idx,):
        super().__init__()
        self.dim = dim
        self.idx = idx % 2

        self.mpa = MPA(dim=dim)
        self.hie = HIE(dim=dim)
        self.sp_conv = nn.Conv2d(dim,2*dim,1)
        self.conv = nn.Conv2d(dim,dim,1)
        self.gdfn = GDFN(dim)

    def forward(self, x):
        b, c, _, _ = x.shape
        ###########  hybrid feature aggregation (HFA)  #############################
        in_x = x
        x = F.normalize(x)
        x1, x2 = self.sp_conv(x).chunk(2, dim=1)
        x1 = self.mpa(x1)
        x2 = self.hie(x2)
        x = self.conv(x1 + x2)
        x = in_x + x
        ############################################################################
        x = x + self.gdfn(F.normalize(x))
        return x


class UpsampleOneStep(nn.Sequential):
    """UpsampleOneStep module (the difference with Upsample is that it always only has 1conv + 1pixelshuffle)
       Used in lightweight SR to save parameters.
    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.

    """
    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        self.scale = scale
        m = []
        m.append(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1))
        m.append(nn.PixelShuffle(scale))
        super(UpsampleOneStep, self).__init__(*m)


@ARCH_REGISTRY.register()
class UMLN(nn.Module):
    def __init__(self,
                 in_chans=3, embed_dim=36, num_block=412, upscale=4,):
        super().__init__()
        num_in_ch = in_chans
        num_out_ch = in_chans
        self.num_block = num_block
        self.upscale = upscale
        self.dim = embed_dim
        if in_chans == 3:
            rgb_mean = (0.4488, 0.4371, 0.4040)
            self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        else:
            self.mean = torch.zeros(1, 1, 1, 1)
        self.img_range = 1.
        # ------------------------- 1, shallow feature extraction ------------------------- #
        self.first_part = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        # ------------------------- 2, deep feature extraction ------------------------- #
        self.layers = nn.ModuleList()
        for i_layer in range(num_block):
            layer = DFEB(
                dim=embed_dim,
                idx=i_layer,)
            self.layers.append(layer)

        # ------------------------- 3, high quality image reconstruction ------------------------- #
        self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch)

    def forward_features(self, x):
        for i in range(self.num_block):
            x = self.layers[i](x)
        return x

    def forward(self, x):
        self.h, self.w = x.shape[2:]
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        x = self.first_part(x)
        x = self.forward_features(x) + x
        x = self.upsample(x)

        x = x / self.img_range + self.mean
        return x


if __name__ == '__main__':
    import torch

    upscale = 4
    window_size = 16
    height = 1280
    width = 720
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UMLN(
        in_chans=3, embed_dim=36, num_block=10, count_N=64, patch_size=64, count_k=32, upscale=4,
    ).cuda()

    model = model.to(device)

    input = torch.randn(1, 3, 64, 64)
    input = input.to(device)


