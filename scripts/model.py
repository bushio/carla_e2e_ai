# model.py
import torch
import torch.nn as nn


class DepthwiseBlock(nn.Module):
    """深さ方向分離畳み込みブロック（MobileNet風）"""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            # Depthwise
            nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
            # Pointwise
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU6(inplace=True),
        )
    def forward(self, x): return self.net(x)


class LightweightE2ENet(nn.Module):
    """
    軽量E2Eネットワーク
    ─────────────────────────────────────
    入力:  RGB画像 (B, 3, 160, 320)
           ウェイポイント目標 (B, wp_dim*2)
    出力:  waypoints (B, wp_dim, 2)   ← 経路計画
           control   (B, 3)           ← throttle/steer/brake
    パラメータ数: ~700K
    ─────────────────────────────────────
    """
    def __init__(self, wp_dim=4):
        super().__init__()
        self.wp_dim = wp_dim

        # ── 知覚バックボーン ──
        self.backbone = nn.Sequential(
            DepthwiseBlock(3,    32, stride=2),   # → 80×160
            DepthwiseBlock(32,   64, stride=2),   # → 40×80
            DepthwiseBlock(64,  128, stride=2),   # → 20×40
            DepthwiseBlock(128, 256, stride=2),   # → 10×20
            DepthwiseBlock(256, 256, stride=2),   # →  5×10
            nn.AdaptiveAvgPool2d((3, 6)),          # →  3×6
        )
        feat_dim = 256 * 3 * 6   # = 4608

        # ── ウェイポイント埋め込み ──
        self.wp_embed = nn.Sequential(
            nn.Linear(wp_dim * 2, 64),
            nn.ReLU(),
        )

        # ── 経路計画ヘッド ──
        self.planner = nn.Sequential(
            nn.Linear(feat_dim + 64, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, wp_dim * 2),
        )

        # ── 制御ヘッド ──
        self.ctrl_head = nn.Sequential(
            nn.Linear(128 + wp_dim * 2, 64),
            nn.ReLU(),
        )

        # 各出力を分離
        self.throttle_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.brake_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

        self.steer_head = nn.Sequential(
            nn.Linear(64, 1),
            nn.Tanh()   # ← ここが最重要
        )

    def forward(self, img, waypoint):
        feat     = self.backbone(img).flatten(1)
        wp_emb   = self.wp_embed(waypoint)
        fused    = torch.cat([feat, wp_emb], dim=1)

        plan_feat = self.planner[:-1](fused)
        wp_delta  = self.planner[-1](plan_feat)
        wp_out    = wp_delta.view(-1, self.wp_dim, 2)

        ctrl_in = torch.cat([plan_feat, wp_delta], dim=1)
        ctrl_feat = self.ctrl_head(ctrl_in)

        throttle = self.throttle_head(ctrl_feat)
        brake    = self.brake_head(ctrl_feat)
        steer    = self.steer_head(ctrl_feat)

        # 🔥 throttle/brake競合防止
        brake = brake * (1.0 - throttle)

        ctrl = torch.cat([throttle, steer, brake], dim=1)

        return wp_out, ctrl