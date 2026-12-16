# 비교 모델 Euler (King & Huang, NDSS 2022)
# 원 구현: https://github.com/iHeartGraph/Euler
# 2층 GCN 인코더 + DropEdge(0.8). 인증 그래프만 사용하고 플로우는 쓰지 않는다.
# 데이터 로더, GRU, 디코더, 학습/평가 과정은 MAGNET과 동일하게 맞춘다.

import torch

from models.argus import GCN, DetectorEncoder


class Euler_GCN(GCN):
    def __init__(self, data_load, data_kws, h_dim, z_dim, device):
        super().__init__(data_load, data_kws, h_dim, z_dim, device)
        self.p_drop_edge = 0.8

    def forward_once(self, mask_enum, i):
        if self.data.dynamic_feats:
            x = self.data.xs[i].to(self.device)
        else:
            x = self.data.xs.to(self.device)

        ei = self.data.ei_masked(mask_enum, i).to(self.device)
        ew = self.data.ew_masked(mask_enum, i)
        if ew is not None:
            ew = ew.to(self.device)

        # DropEdge는 학습 때만 적용
        if torch.is_grad_enabled():
            keep = torch.rand(ei.size(1), device=self.device) > self.p_drop_edge
            ei = ei[:, keep]
            if ew is not None:
                ew = ew[keep]

        x = self.c1(x, ei, edge_weight=ew)
        x = self.relu(x)
        x = self.drop(x)
        x = self.c2(x, ei, edge_weight=ew)
        return self.tanh(x)


def detector_euler_rref(loader, kwargs, h_dim, z_dim, dataset='LANL', **kws):
    device = kwargs.pop('device')
    return DetectorEncoder(Euler_GCN(loader, kwargs, h_dim, z_dim, device), device, dataset)


def detector_euler_lanl_rref(loader, kwargs, h_dim, z_dim, **kws):
    return detector_euler_rref(loader, kwargs, h_dim, z_dim, dataset='LANL')


def detector_euler_pico_rref(loader, kwargs, h_dim, z_dim, **kws):
    return detector_euler_rref(loader, kwargs, h_dim, z_dim, dataset='PICO')
