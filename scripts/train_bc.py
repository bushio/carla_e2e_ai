# train_bc.py
import os
import pickle
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from env import CarlaEnv
from model import LightweightE2ENet
from config import CFG

device = torch.device("cuda")

# ─────────────────────────────────────
# 1. データ収集（Autopilot）
# ─────────────────────────────────────
def collect_data():
    print("=" * 50)
    print("Phase1: データ収集開始")
    print("=" * 50)
    env  = CarlaEnv()
    data = []

    for ep in tqdm(range(CFG.bc_episodes), desc="データ収集"):
        obs = env.reset()
        env.vehicle.set_autopilot(True, 8000)

        for step in range(CFG.bc_steps):
            env.world.tick()
            obs = env._get_obs()
            if obs is None:
                continue

            ctrl = env.vehicle.get_control()
            wp_v = env.get_waypoints(CFG.wp_dim)

            data.append({
                "img":  obs,
                "wp":   wp_v,
                "ctrl": np.array([
                    ctrl.throttle,
                    ctrl.steer,
                    ctrl.brake,
                ], dtype=np.float32),
            })

        env.vehicle.set_autopilot(False)

    env.close()
    os.makedirs("./data", exist_ok=True)
    with open("./data/bc_dataset.pkl", "wb") as f:
        pickle.dump(data, f)
    print(f"\nデータ収集完了: {len(data):,} サンプル")
    return len(data)


# ─────────────────────────────────────
# 2. Dataset クラス
# ─────────────────────────────────────
class BCDataset(Dataset):
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = pickle.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        d    = self.data[i]
        img  = torch.from_numpy(
                   d["img"].transpose(2, 0, 1)).float() / 255.0
        wp   = torch.from_numpy(d["wp"]).float()
        ctrl = torch.from_numpy(d["ctrl"]).float()
        return img, wp, ctrl


# ─────────────────────────────────────
# 3. 学習ループ
# ─────────────────────────────────────
def train_bc():
    print("=" * 50)
    print("Phase2: Behavior Cloning 学習開始")
    print("=" * 50)

    dataset = BCDataset("./data/bc_dataset.pkl")
    loader  = DataLoader(
                  dataset,
                  batch_size  = CFG.bc_batch,
                  shuffle     = True,
                  num_workers = 4,
                  pin_memory  = True,
              )

    model  = LightweightE2ENet(wp_dim=CFG.wp_dim).to(device)
    optim  = torch.optim.AdamW(model.parameters(), lr=CFG.bc_lr)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(
                 optim, T_max=CFG.bc_epochs)
    writer = SummaryWriter(CFG.log_dir + "/bc")
    os.makedirs(CFG.ckpt_dir, exist_ok=True)

    best_loss = 1e9

    for epoch in range(CFG.bc_epochs):
        model.train()
        total_loss = 0

        for img, wp, ctrl_gt in tqdm(loader, desc=f"Epoch {epoch+1:3d}/{CFG.bc_epochs}"):
            img, wp, ctrl_gt = (
                img.to(device),
                wp.to(device),
                ctrl_gt.to(device),
            )

            _, ctrl_pred = model(img, wp)

            # throttle: Sigmoid [0, 1]
            loss_t = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 0], ctrl_gt[:, 0])

            # steer: Tanh [-1, 1] ← そのまま比較
            loss_s = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 1], ctrl_gt[:, 1]) * 3.0

            # brake: Sigmoid [0, 1]
            loss_b = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 2], ctrl_gt[:, 2])

            # ステア中立化ペナルティ（偏り防止）
            steer_bias = ctrl_pred[:, 1].mean() ** 2 * 0.5

            loss = loss_t + loss_s + loss_b + steer_bias

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        sched.step()
        writer.add_scalar("Loss/BC", avg_loss, epoch)

        print(f"Epoch {epoch+1:3d}/{CFG.bc_epochs} "
              f"| Loss: {avg_loss:.5f} "
              f"| LR: {sched.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(),
                       f"{CFG.ckpt_dir}/bc_best.pth")
            print(f"  → ベストモデル保存 (loss={best_loss:.5f})")

    writer.close()
    print(f"\nBC学習完了 | Best Loss: {best_loss:.5f}")
    print(f"モデル保存先: {CFG.ckpt_dir}/bc_best.pth")


# ─────────────────────────────────────
# メイン
# ─────────────────────────────────────
if __name__ == "__main__":
    # CARLAサーバー確認
    import carla
    try:
        c = carla.Client(CFG.host, CFG.port)
        c.set_timeout(CFG.timeout)
        print(f"CARLA接続確認: {c.get_server_version()}\n")
    except Exception as e:
        print(f"❌ CARLAサーバーに接続できません: {e}")
        print("先に CarlaUE4.sh を起動してください")
        exit(1)

    #collect_data()
    train_bc()
    print("\n全工程完了！次は train_rl.py を実行してください。")
