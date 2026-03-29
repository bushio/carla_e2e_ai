from dataclasses import dataclass

@dataclass
class Config:
    # CARLA
    host:    str   = "localhost"
    port:    int   = 2000
    town:    str   = "Town03"
    fps:     int   = 20
    timeout: float = 15.0

    # センサー
    img_h: int = 160
    img_w: int = 320
    fov:   int = 90

    # モデル
    wp_dim: int = 4

    # 模倣学習 (Phase1)
    bc_episodes: int   = 200
    bc_steps:    int   = 500
    bc_lr:       float = 1e-3
    bc_batch:    int   = 24
    bc_epochs:   int   = 100

    # RL Fine-tuning (Phase2)
    rl_episodes: int   = 300
    rl_steps:    int   = 600
    rl_lr:       float = 3e-5
    gamma:       float = 0.99

    # 保存先
    ckpt_dir: str = "./checkpoints"
    log_dir:  str = "./runs"

CFG = Config()
