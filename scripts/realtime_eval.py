# evaluate.py
import os
import torch
import numpy as np
import cv2
import pygame
from env import CarlaEnv
from model import LightweightE2ENet
from config import CFG

device = torch.device("cuda")


def evaluate(ckpt="rl_best.pth", episodes=10, record=True):
    print("=" * 50)
    print("評価開始")
    print(f"モデル: {CFG.ckpt_dir}/{ckpt}")
    print("=" * 50)

    # モデルロード
    model = LightweightE2ENet(wp_dim=CFG.wp_dim).to(device)
    model.load_state_dict(
        torch.load(f"{CFG.ckpt_dir}/{ckpt}"))
    model.eval()
    print("✅ モデルロード成功\n")

    # ── pygame ウィンドウ初期化 ──
    pygame.init()
    screen = pygame.display.set_mode((640, 360))
    pygame.display.set_caption("CARLA E2E 走行評価")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("monospace", 16)

    os.makedirs("./videos", exist_ok=True)

    env    = CarlaEnv()
    scores = []
    steps_list      = []
    collision_count = 0

    for ep in range(episodes):
        obs       = env.reset()
        ep_reward = 0
        step      = 0
        frames    = []
        running   = True

        while step < 1000 and running:
            # ── pygameイベント処理（Qキーで終了）──
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False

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
            throttle =  max(throttle, 0.5)
            steer    = (ctrl[0, 1].item() * 2 - 1)
            brake    =  ctrl[0, 2].item()
            

            if throttle > brake:
                brake = 0.0
            else:
                throttle = 0.0
            
            print(throttle, steer, brake)
            # 速度取得
            import carla
            vel = env.vehicle.get_velocity()
            spd = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5
            if spd > 35:
                brake = max(brake, 0.3)

            obs, reward, done = env.step(throttle, steer, brake)
            ep_reward += reward
            step      += 1

            # ── pygame にフレームを描画 ──
            if obs is not None:
                frame = cv2.resize(obs, (640, 360))
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

                # pygameサーフェスに変換
                surf = pygame.surfarray.make_surface(
                           frame.transpose(1, 0, 2))
                screen.blit(surf, (0, 0))

                # ── HUD描画 ──
                # 半透明バー
                hud = pygame.Surface((640, 65), pygame.SRCALPHA)
                hud.fill((0, 0, 0, 160))
                screen.blit(hud, (0, 0))

                # テキスト
                def txt(text, x, y, color=(255,255,255)):
                    screen.blit(
                        font.render(text, True, color), (x, y))

                txt(f"Speed   : {spd:5.1f} km/h",
                    10, 8,  (0, 255, 100))
                txt(f"Throttle: {throttle:.2f}",
                    10, 26, (0, 200, 255))
                txt(f"Steer   : {steer:+.2f}",
                    10, 44, (255, 200, 0))
                txt(f"Brake   : {brake:.2f}",
                    220, 26, (255, 80, 80))
                txt(f"Reward  : {ep_reward:7.1f}",
                    220, 44, (200, 200, 200))
                txt(f"Ep {ep+1}/{episodes}  Step {step:4d}",
                    430, 8,  (200, 200, 200))

                # ステアリングバー
                pygame.draw.rect(screen,
                    (50, 50, 50),   (170, 55, 300, 8))
                bar_w = int(steer * 150)
                bar_x = 320 if bar_w >= 0 else 320 + bar_w
                pygame.draw.rect(screen,
                    (0, 255, 255),
                    (bar_x, 55, abs(bar_w), 8))
                pygame.draw.rect(screen,
                    (150, 150, 150), (170, 55, 300, 8), 1)
                pygame.draw.line(screen,
                    (255, 255, 255), (320, 52), (320, 65), 1)

                pygame.display.flip()
                clock.tick(CFG.fps)

                # 録画用フレーム保存
                if record:
                    frames.append(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if done:
                collision_count += 1
                break

        # ── 動画保存 ──
        if record and frames:
            video_path = f"./videos/ep{ep+1:03d}_{ckpt[:-4]}.mp4"
            out = cv2.VideoWriter(
                video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                CFG.fps, (640, 360),
            )
            for f in frames:
                out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            out.release()
            print(f"  📹 動画保存: {video_path}")

        scores.append(ep_reward)
        steps_list.append(step)

        print(f"Ep {ep+1:3d}/{episodes} "
              f"| Reward: {ep_reward:8.2f} "
              f"| Steps: {step:4d} "
              f"| 衝突: {'あり' if done else 'なし'}")

        if not running:
            break

    pygame.quit()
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
