# evaluate.py
import os
import torch
import numpy as np
import cv2
from env import CarlaEnv
from model import LightweightE2ENet
from config import CFG

device = torch.device("cuda")


def evaluate(ckpt="rl_best.pth", episodes=10, record=True):
    print("=" * 50)
    print("評価開始")
    print(f"モデル: {CFG.ckpt_dir}/{ckpt}")
    print(f"録画 : {'ON' if record else 'OFF'}")
    print("=" * 50)

    # モデルロード
    model = LightweightE2ENet(wp_dim=CFG.wp_dim).to(device)
    model.load_state_dict(
        torch.load(f"{CFG.ckpt_dir}/{ckpt}"))
    model.eval()
    print("✅ モデルロード成功\n")

    # 録画フォルダ作成
    os.makedirs("./videos", exist_ok=True)

    env    = CarlaEnv()
    scores = []
    steps_list     = []
    collision_count = 0

    for ep in range(episodes):
        obs       = env.reset()
        ep_reward = 0
        step      = 0
        frames    = []

        while step < 1000:
            if obs is None:
                break

            # 前処理
            img_t = torch.from_numpy(
                        obs.transpose(2, 0, 1)
                    ).float().unsqueeze(0).to(device) / 255.0
            wp_t  = torch.from_numpy(
                        env.get_waypoints(CFG.wp_dim)
                    ).unsqueeze(0).to(device)

            # 推論
            with torch.no_grad():
                _, ctrl = model(img_t, wp_t)

            throttle =  ctrl[0, 0].item()
            steer    = (ctrl[0, 1].item() * 2 - 1)
            brake    =  ctrl[0, 2].item()

            # 速度取得
            import carla
            vel = env.vehicle.get_velocity()
            spd = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
            if spd > 35:
                brake = max(brake, 0.3)

            obs, reward, done = env.step(throttle, steer, brake)
            ep_reward += reward
            step      += 1

            # ── フレームにHUD情報を描画 ──
            if record and obs is not None:
                frame = obs.copy()
                frame = cv2.resize(frame, (640, 360))

                # 背景バー
                cv2.rectangle(frame, (0, 0), (640, 60),
                              (0, 0, 0), -1)

                # 速度
                cv2.putText(frame,
                    f"Speed : {spd:5.1f} km/h",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

                # Throttle
                cv2.putText(frame,
                    f"Throttle: {throttle:.2f}",
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 200, 255), 2)

                # Steer
                cv2.putText(frame,
                    f"Steer : {steer:+.2f}",
                    (250, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 200, 0), 2)

                # Brake
                cv2.putText(frame,
                    f"Brake : {brake:.2f}",
                    (250, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 80, 255), 2)

                # Step / Reward
                cv2.putText(frame,
                    f"Step:{step:4d}  Reward:{ep_reward:7.1f}",
                    (430, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)

                # Episode番号
                cv2.putText(frame,
                    f"Ep {ep+1}/{episodes}",
                    (430, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)

                # ステアリングバー
                bar_x = int(320 + steer * 150)
                cv2.rectangle(frame,
                    (170, 50), (470, 58), (50, 50, 50), -1)
                cv2.rectangle(frame,
                    (320, 50), (bar_x, 58), (0, 255, 255), -1)
                cv2.rectangle(frame,
                    (170, 50), (470, 58), (150, 150, 150), 1)

                # BGRに変換して保存
                frames.append(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            if done:
                collision_count += 1
                break

        # ── 動画保存 ──
        if record and frames:
            video_path = f"./videos/ep{ep+1:03d}_{ckpt[:-4]}.mp4"
            out = cv2.VideoWriter(
                video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                CFG.fps,
                (640, 360),
            )
            for f in frames:
                out.write(f)
            out.release()
            print(f"  📹 動画保存: {video_path}")

        scores.append(ep_reward)
        steps_list.append(step)

        print(f"Ep {ep+1:3d}/{episodes} "
              f"| Reward: {ep_reward:8.2f} "
              f"| Steps: {step:4d} "
              f"| 衝突: {'あり' if done else 'なし'}")

    env.close()

    # ── 評価サマリー ──
    print("\n" + "=" * 50)
    print("評価サマリー")
    print("=" * 50)
    print(f"平均報酬   : {np.mean(scores):8.2f} "
          f"± {np.std(scores):.2f}")
    print(f"最高報酬   : {np.max(scores):8.2f}")
    print(f"最低報酬   : {np.min(scores):8.2f}")
    print(f"平均ステップ: {np.mean(steps_list):6.1f}")
    print(f"衝突回数   : {collision_count}/{episodes}")
    print(f"衝突率     : {collision_count/episodes*100:.1f}%")
    if record:
        print(f"\n📹 動画保存先: ~/carla_e2e/videos/")


if __name__ == "__main__":
    import carla
    try:
        c = carla.Client(CFG.host, CFG.port)
        c.set_timeout(CFG.timeout)
        print(f"CARLA接続確認: {c.get_server_version()}\n")
    except Exception as e:
        print(f"❌ CARLAサーバーに接続できません: {e}")
        print("先に CarlaUE4.sh を起動してください")
        exit(1)

    evaluate()
