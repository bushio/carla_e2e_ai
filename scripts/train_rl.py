# train_rl.py
import os
import torch
import numpy as np
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from env import CarlaEnv
from model import LightweightE2ENet
from config import CFG

device = torch.device("cuda")


def train_rl():
    print("=" * 50)
    print("Phase2: RL Fine-tuning 開始 (混合精度学習)")
    print("=" * 50)

    # BC学習済みモデルをロード
    model = LightweightE2ENet(wp_dim=CFG.wp_dim).to(device)
    model.load_state_dict(
        torch.load(f"{CFG.ckpt_dir}/bc_best.pth"))
    print("✅ BC学習済みモデルをロード\n")

    optim  = torch.optim.AdamW(model.parameters(), lr=CFG.rl_lr)
    scaler = GradScaler()   # ← 混合精度用スケーラー
    writer = SummaryWriter(CFG.log_dir + "/rl")
    env    = CarlaEnv()
    os.makedirs(CFG.ckpt_dir, exist_ok=True)

    best_reward = -1e9

    # VRAM使用量を表示
    print(f"学習開始前 VRAM使用量: "
          f"{torch.cuda.memory_allocated()/1024**3:.2f} GB\n")

    for ep in tqdm(range(CFG.rl_episodes), desc="RLファインチューン"):
        obs = env.reset()
        if obs is None:
            continue

        log_probs = []
        rewards   = []
        ep_reward = 0

        for step in range(CFG.rl_steps):
            # 前処理
            img_t = torch.from_numpy(
                        obs.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device) / 255.0
            wp_t  = torch.from_numpy(
                        env.get_waypoints(CFG.wp_dim)
                    ).unsqueeze(0).to(device)

            # ── 混合精度推論 ──
            model.train()
            with autocast():
                _, ctrl = model(img_t, wp_t)

            # 探索ノイズ
            noise    = torch.randn_like(ctrl) * 0.05
            ctrl_exp = (ctrl + noise).clamp(-1, 1)

            # 制御コマンド取得
            throttle = ctrl_exp[0, 0].item()   # [0, 1]
            steer    = ctrl_exp[0, 1].item()   # [-1, 1] ← Tanhなのでそのまま
            brake    = ctrl_exp[0, 2].item()   # [0, 1]

            obs, reward, done = env.step(throttle, steer, brake)
            if obs is None:
                break

            # log_prob
            log_p = -0.5 * (
                (ctrl_exp - ctrl) ** 2
            ).sum() / (0.05 ** 2)
            log_probs.append(log_p)
            rewards.append(reward)
            ep_reward += reward

            if done:
                break

        # ── REINFORCE 更新（混合精度）──
        if len(rewards) < 2:
            continue

        # 割引報酬
        G, returns = 0, []
        for r in reversed(rewards):
            G = r + CFG.gamma * G
            returns.insert(0, G)
        returns = torch.tensor(
                      returns, dtype=torch.float32).to(device)
        returns = (returns - returns.mean()) / \
                  (returns.std() + 1e-8)

        with autocast():
            policy_loss = sum(
                -lp * Gt for lp, Gt in zip(log_probs, returns))

        optim.zero_grad()
        scaler.scale(policy_loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        scaler.step(optim)
        scaler.update()

        writer.add_scalar("Reward/RL", ep_reward, ep)
        writer.add_scalar("Loss/RL",   policy_loss.item(), ep)
        writer.add_scalar("Steps/RL",  len(rewards), ep)

        # ベストモデル保存
        if ep_reward > best_reward:
            best_reward = ep_reward
            torch.save(model.state_dict(),
                       f"{CFG.ckpt_dir}/rl_best.pth")

        # 定期ログ
        if (ep + 1) % 10 == 0:
            vram = torch.cuda.memory_allocated() / 1024**3
            print(f"\nEp {ep+1:4d}/{CFG.rl_episodes} "
                  f"| Reward: {ep_reward:8.2f} "
                  f"| Best: {best_reward:8.2f} "
                  f"| Steps: {len(rewards):4d} "
                  f"| VRAM: {vram:.2f}GB")

        # 定期チェックポイント
        if (ep + 1) % 100 == 0:
            torch.save(model.state_dict(),
                f"{CFG.ckpt_dir}/rl_ep{ep+1}.pth")
            print(f"  → チェックポイント保存 (ep={ep+1})")

    env.close()
    writer.close()
    print(f"\nRL学習完了！")
    print(f"Best Reward : {best_reward:.2f}")
    print(f"モデル保存先: {CFG.ckpt_dir}/rl_best.pth")


if __name__ == "__main__":
    import carla

    # VRAM断片化対策
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

    try:
        c = carla.Client(CFG.host, CFG.port)
        c.set_timeout(CFG.timeout)
        print(f"CARLA接続確認: {c.get_server_version()}\n")
    except Exception as e:
        print(f"❌ CARLAサーバーに接続できません: {e}")
        print("先に CarlaUE4.sh を起動してください")
        exit(1)

    train_rl()
    print("\n全工程完了！次は evaluate.py を実行してください。")