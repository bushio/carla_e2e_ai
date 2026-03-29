# pipeline_bc.py
"""
BC学習パイプライン
  1. データ収集
  2. BC学習
  3. モデル出力統計確認
  4. データ統計確認
  5. 結果・パラメータの自動記録
"""
import os
import json
import pickle
import datetime
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from env import CarlaEnv
from model import LightweightE2ENet
from config import CFG

device = torch.device("cuda")


# ═══════════════════════════════════════
# 学習パラメータ（ここで調整）
# ═══════════════════════════════════════
TRAIN_PARAMS = {
    # 損失の重み
    "loss_weight_throttle": 1.0,
    "loss_weight_steer":    5.0,   # ステアを重視
    "loss_weight_brake":    1.0,
    "loss_weight_steer_bias": 0.5, # ステア偏り防止

    # データフィルタリング
    "min_speed_kmh":      5.0,     # 低速除外閾値
    "brake_skip_ratio":   0.8,     # ブレーキデータ間引き率

    # 学習設定
    "bc_episodes": CFG.bc_episodes,
    "bc_steps":    CFG.bc_steps,
    "bc_epochs":   CFG.bc_epochs,
    "bc_batch":    CFG.bc_batch,
    "bc_lr":       CFG.bc_lr,

    #データ収集スキップ
    "collect_data_skip": True
}


# ═══════════════════════════════════════
# 1. データ収集
# ═══════════════════════════════════════
def collect_data():
    print("\n" + "═" * 55)
    print("  STEP 1: データ収集")
    print("═" * 55)

    env  = CarlaEnv()
    data = []
    skip_count = 0

    for ep in tqdm(range(CFG.bc_episodes), desc="データ収集"):
        obs = env.reset()
        env.vehicle.set_autopilot(True, 8000)
        env.tm.vehicle_percentage_speed_difference(
            env.vehicle, -20)
        env.tm.auto_lane_change(
            env.vehicle, False)

        for step in range(CFG.bc_steps):
            env.world.tick()
            obs = env._get_obs()
            if obs is None:
                continue

            ctrl = env.vehicle.get_control()
            vel  = env.vehicle.get_velocity()
            spd  = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5

            # 低速除外
            if spd < TRAIN_PARAMS["min_speed_kmh"]:
                skip_count += 1
                continue

            # ブレーキ過多を間引き
            if (ctrl.brake > 0.5 and
                    np.random.rand() < TRAIN_PARAMS["brake_skip_ratio"]):
                skip_count += 1
                continue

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

    print(f"  収集サンプル数: {len(data):,}")
    print(f"  スキップ数    : {skip_count:,}")
    return len(data)


# ═══════════════════════════════════════
# 2. Dataset
# ═══════════════════════════════════════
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


# ═══════════════════════════════════════
# 3. BC学習
# ═══════════════════════════════════════
def train_bc():
    print("\n" + "═" * 55)
    print("  STEP 2: Behavior Cloning 学習")
    print("═" * 55)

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

    best_loss  = 1e9
    epoch_logs = []

    for epoch in range(CFG.bc_epochs):
        model.train()
        total_loss = 0
        total_loss_t = total_loss_s = total_loss_b = 0

        for img, wp, ctrl_gt in tqdm(
                loader, desc=f"Epoch {epoch+1:3d}/{CFG.bc_epochs}",
                leave=False):
            img, wp, ctrl_gt = (
                img.to(device),
                wp.to(device),
                ctrl_gt.to(device),
            )

            _, ctrl_pred = model(img, wp)

            loss_t = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 0],
                         ctrl_gt[:, 0]
                     ) * TRAIN_PARAMS["loss_weight_throttle"]

            loss_s = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 1],
                         ctrl_gt[:, 1]
                     ) * TRAIN_PARAMS["loss_weight_steer"]

            loss_b = torch.nn.functional.mse_loss(
                         ctrl_pred[:, 2],
                         ctrl_gt[:, 2]
                     ) * TRAIN_PARAMS["loss_weight_brake"]

            # ステア偏り防止ペナルティ
            steer_bias = (
                ctrl_pred[:, 1].mean() ** 2
                * TRAIN_PARAMS["loss_weight_steer_bias"]
            )

            loss = loss_t + loss_s + loss_b + steer_bias

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)
            optim.step()

            total_loss   += loss.item()
            total_loss_t += loss_t.item()
            total_loss_s += loss_s.item()
            total_loss_b += loss_b.item()

        n          = len(loader)
        avg_loss   = total_loss   / n
        avg_loss_t = total_loss_t / n
        avg_loss_s = total_loss_s / n
        avg_loss_b = total_loss_b / n
        sched.step()

        writer.add_scalar("Loss/total",    avg_loss,   epoch)
        writer.add_scalar("Loss/throttle", avg_loss_t, epoch)
        writer.add_scalar("Loss/steer",    avg_loss_s, epoch)
        writer.add_scalar("Loss/brake",    avg_loss_b, epoch)

        epoch_logs.append({
            "epoch":    epoch + 1,
            "loss":     round(avg_loss,   5),
            "loss_t":   round(avg_loss_t, 5),
            "loss_s":   round(avg_loss_s, 5),
            "loss_b":   round(avg_loss_b, 5),
        })

        print(f"  Epoch {epoch+1:3d}/{CFG.bc_epochs} "
              f"| Total: {avg_loss:.5f} "
              f"| T: {avg_loss_t:.5f} "
              f"| S: {avg_loss_s:.5f} "
              f"| B: {avg_loss_b:.5f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(),
                       f"{CFG.ckpt_dir}/bc_best.pth")
            print(f"  → ベストモデル保存 (loss={best_loss:.5f})")

    writer.close()
    print(f"\n  BC学習完了 | Best Loss: {best_loss:.5f}")
    return best_loss, epoch_logs


# ═══════════════════════════════════════
# 4. データ統計
# ═══════════════════════════════════════
def analyze_data():
    print("\n" + "═" * 55)
    print("  STEP 3: データ統計確認")
    print("═" * 55)

    with open("./data/bc_dataset.pkl", "rb") as f:
        data = pickle.load(f)

    steers    = [d['ctrl'][1] for d in data]
    throttles = [d['ctrl'][0] for d in data]
    brakes    = [d['ctrl'][2] for d in data]

    stats = {
        "sample_count":   len(data),
        "throttle_mean":  round(float(np.mean(throttles)), 3),
        "throttle_std":   round(float(np.std(throttles)),  3),
        "steer_mean":     round(float(np.mean(steers)),    3),
        "steer_std":      round(float(np.std(steers)),     3),
        "brake_mean":     round(float(np.mean(brakes)),    3),
        "brake_std":      round(float(np.std(brakes)),     3),
        "steer_dist": {
            "-1.0〜-0.5": round(sum(1 for s in steers if s < -0.5)
                                / len(steers) * 100, 1),
            "-0.5〜-0.1": round(sum(1 for s in steers if -0.5<=s<-0.1)
                                / len(steers) * 100, 1),
            "-0.1〜 0.1": round(sum(1 for s in steers if -0.1<=s<=0.1)
                                / len(steers) * 100, 1),
            " 0.1〜 0.5": round(sum(1 for s in steers if 0.1<s<=0.5)
                                / len(steers) * 100, 1),
            " 0.5〜 1.0": round(sum(1 for s in steers if s > 0.5)
                                / len(steers) * 100, 1),
        }
    }

    print(f"  サンプル数  : {stats['sample_count']:,}")
    print(f"  Throttle    : 平均={stats['throttle_mean']:.3f}"
          f"  std={stats['throttle_std']:.3f}")
    print(f"  Steer       : 平均={stats['steer_mean']:.3f}"
          f"  std={stats['steer_std']:.3f}")
    print(f"  Brake       : 平均={stats['brake_mean']:.3f}"
          f"  std={stats['brake_std']:.3f}")
    print(f"  Steer分布:")
    for k, v in stats["steer_dist"].items():
        bar = "█" * int(v / 2)
        print(f"    {k}: {v:5.1f}%  {bar}")

    # 目標値チェック
    print("\n  ── 目標値チェック ──")
    checks = [
        ("Throttle平均 >= 0.5",
         stats["throttle_mean"] >= 0.5,
         stats["throttle_mean"]),
        ("Steer平均 -0.05〜0.05",
         abs(stats["steer_mean"]) <= 0.05,
         stats["steer_mean"]),
        ("Brake平均 <= 0.1",
         stats["brake_mean"] <= 0.1,
         stats["brake_mean"]),
    ]
    all_ok = True
    for label, ok, val in checks:
        mark = "✅" if ok else "⚠️ "
        print(f"  {mark} {label}: {val:.3f}")
        if not ok:
            all_ok = False

    return stats, all_ok


# ═══════════════════════════════════════
# 5. モデル出力統計
# ═══════════════════════════════════════
def analyze_model():
    print("\n" + "═" * 55)
    print("  STEP 4: モデル出力統計確認")
    print("═" * 55)

    model = LightweightE2ENet(wp_dim=CFG.wp_dim).to(device)
    model.load_state_dict(
        torch.load(f"{CFG.ckpt_dir}/bc_best.pth"))
    model.eval()

    results = []
    for _ in range(200):
        img = torch.randn(
                  1, 3, CFG.img_h, CFG.img_w).to(device)
        wp  = torch.randn(
                  1, CFG.wp_dim * 2).to(device)
        with torch.no_grad():
            _, ctrl = model(img, wp)
        results.append(ctrl.cpu().numpy()[0])

    results = np.array(results)
    model_stats = {
        "throttle_mean": round(float(results[:, 0].mean()), 3),
        "throttle_std":  round(float(results[:, 0].std()),  3),
        "steer_mean":    round(float(results[:, 1].mean()), 3),
        "steer_std":     round(float(results[:, 1].std()),  3),
        "brake_mean":    round(float(results[:, 2].mean()), 3),
        "brake_std":     round(float(results[:, 2].std()),  3),
    }

    print(f"  Throttle: 平均={model_stats['throttle_mean']:.3f}"
          f"  std={model_stats['throttle_std']:.3f}")
    print(f"  Steer   : 平均={model_stats['steer_mean']:.3f}"
          f"  std={model_stats['steer_std']:.3f}")
    print(f"  Brake   : 平均={model_stats['brake_mean']:.3f}"
          f"  std={model_stats['brake_std']:.3f}")

    # 目標値チェック
    print("\n  ── 目標値チェック ──")
    steer_ok = abs(model_stats["steer_mean"]) <= 0.1
    mark     = "✅" if steer_ok else "⚠️ "
    print(f"  {mark} Steer平均 -0.1〜0.1: "
          f"{model_stats['steer_mean']:.3f}")

    return model_stats, steer_ok


# ═══════════════════════════════════════
# 6. 結果記録
# ═══════════════════════════════════════
def save_results(data_stats, model_stats,
                 best_loss, epoch_logs, data_ok, model_ok):
    print("\n" + "═" * 55)
    print("  STEP 5: 結果・パラメータ記録")
    print("═" * 55)

    os.makedirs("./results", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    record = {
        "timestamp":   timestamp,
        "train_params": TRAIN_PARAMS,
        "config": {
            "town":      CFG.town,
            "img_h":     CFG.img_h,
            "img_w":     CFG.img_w,
            "wp_dim":    CFG.wp_dim,
            "bc_epochs": CFG.bc_epochs,
            "bc_batch":  CFG.bc_batch,
            "bc_lr":     CFG.bc_lr,
        },
        "best_loss":   best_loss,
        "data_stats":  data_stats,
        "model_stats": model_stats,
        "checks": {
            "data_ok":  data_ok,
            "model_ok": model_ok,
            "overall":  data_ok and model_ok,
        },
        "epoch_logs":  epoch_logs,
    }

    path = f"./results/bc_result_{timestamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    # 最新結果へのシンボリックリンク
    latest = "./results/bc_latest.json"
    if os.path.exists(latest):
        os.remove(latest)
    os.symlink(os.path.abspath(path), latest)

    print(f"  記録ファイル: {path}")
    print(f"  最新リンク  : {latest}")
    return path


# ═══════════════════════════════════════
# メイン
# ═══════════════════════════════════════
if __name__ == "__main__":
    import carla

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    # CARLAサーバー確認
    try:
        c = carla.Client(CFG.host, CFG.port)
        c.set_timeout(CFG.timeout)
        print(f"✅ CARLA接続確認: {c.get_server_version()}")
    except Exception as e:
        print(f"❌ CARLAサーバーに接続できません: {e}")
        exit(1)

    print("\n" + "═" * 55)
    print("  BC学習パイプライン開始")
    print(f"  開始時刻: "
          f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("═" * 55)
    print("\n  学習パラメータ:")
    for k, v in TRAIN_PARAMS.items():
        print(f"    {k}: {v}")

    # パイプライン実行
    if not TRAIN_PARAMS["collect_data_skip"]:
        collect_data()
    else:
        print(" データ収集をスキップ")

    best_loss, epoch_logs = train_bc()
    data_stats,  data_ok  = analyze_data()
    model_stats, model_ok = analyze_model()
    result_path = save_results(
        data_stats, model_stats,
        best_loss, epoch_logs,
        data_ok, model_ok,
    )

    # 最終サマリー
    print("\n" + "═" * 55)
    print("  パイプライン完了")
    print("═" * 55)
    print(f"  Best Loss   : {best_loss:.5f}")
    print(f"  Steer平均   : {model_stats['steer_mean']:.3f}")
    print(f"  データ品質  : {'✅ OK' if data_ok  else '⚠️  要確認'}")
    print(f"  モデル品質  : {'✅ OK' if model_ok else '⚠️  要確認'}")
    print(f"  結果ファイル: {result_path}")

    if data_ok and model_ok:
        print("\n  ✅ 全チェック通過！train_rl.py を実行できます。")
    else:
        print("\n  ⚠️  TRAIN_PARAMSを調整して再実行してください。")
