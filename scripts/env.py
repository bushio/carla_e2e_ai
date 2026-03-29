# env.py
import carla
import cv2
import time
import numpy as np
from config import CFG


class CarlaEnv:
    """CARLA クローズドループ環境"""

    def __init__(self):
        self.client  = carla.Client(CFG.host, CFG.port)
        self.client.set_timeout(CFG.timeout)
        self.world   = self.client.load_world(CFG.town)
        self.tm      = self.client.get_trafficmanager(8000)

        # 同期モード設定
        settings = self.world.get_settings()
        settings.synchronous_mode    = True
        settings.fixed_delta_seconds = 1.0 / CFG.fps
        self.world.apply_settings(settings)

        self.tm.set_synchronous_mode(True)

        self.vehicle         = None
        self.sensors         = {}
        self.obs             = None
        self._collision_flag = False
        self._lane_flag      = False

    # ── リセット ──
    def reset(self):
        self._cleanup()
        bp_lib = self.world.get_blueprint_library()

        # 車両スポーン
        bp  = bp_lib.find("vehicle.tesla.model3")
        sps = self.world.get_map().get_spawn_points()
        sp  = np.random.choice(sps)
        self.vehicle = self.world.spawn_actor(bp, sp)
        self.vehicle.set_autopilot(False)
        self._collision_flag = False
        self._lane_flag      = False

        # ─ カメラ ─
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CFG.img_w))
        cam_bp.set_attribute("image_size_y", str(CFG.img_h))
        cam_bp.set_attribute("fov",          str(CFG.fov))
        tf  = carla.Transform(carla.Location(x=2.2, z=1.5))
        cam = self.world.spawn_actor(cam_bp, tf, attach_to=self.vehicle)
        cam.listen(self._on_image)
        self.sensors["camera"] = cam

        # ─ 衝突センサー ─
        col_bp = bp_lib.find("sensor.other.collision")
        col    = self.world.spawn_actor(
                     col_bp, carla.Transform(), attach_to=self.vehicle)
        col.listen(lambda e: setattr(self, "_collision_flag", True))
        self.sensors["collision"] = col

        # ─ 車線逸脱センサー ─
        lane_bp = bp_lib.find("sensor.other.lane_invasion")
        lane    = self.world.spawn_actor(
                      lane_bp, carla.Transform(), attach_to=self.vehicle)
        lane.listen(lambda e: setattr(self, "_lane_flag", True))
        self.sensors["lane"] = lane

        # 初期Tick
        for _ in range(10):
            self.world.tick()

        return self._get_obs()

    # ── ステップ ──
    def step(self, throttle, steer, brake):
        ctrl = carla.VehicleControl(
            throttle = float(np.clip(throttle, 0, 1)),
            steer    = float(np.clip(steer,   -1, 1)),
            brake    = float(np.clip(brake,    0, 1)),
        )
        self.vehicle.apply_control(ctrl)
        self.world.tick()

        obs    = self._get_obs()
        reward = self._compute_reward()
        done   = self._collision_flag

        self._lane_flag = False

        return obs, reward, done

    # ── 報酬関数 ──
    def _compute_reward(self):
        loc = self.vehicle.get_location()
        vel = self.vehicle.get_velocity()
        spd = 3.6 * (vel.x**2 + vel.y**2 + vel.z**2) ** 0.5

        wp       = self.world.get_map().get_waypoint(loc)
        lane_dev = loc.distance(wp.transform.location)

        fwd    = self.vehicle.get_transform().get_forward_vector()
        wp_fwd = wp.transform.get_forward_vector()
        align  = fwd.x * wp_fwd.x + fwd.y * wp_fwd.y

        reward  = min(spd, 40) * 0.05
        reward += align        * 1.0
        reward -= lane_dev     * 1.5
        reward -= 10.0 if self._collision_flag else 0.0
        reward -= 0.5  if self._lane_flag      else 0.0
        return reward

    # ── ウェイポイント取得 ──
    def get_waypoints(self, n=4, dist=5.0):
        """現在位置から先読みウェイポイントを相対座標で返す"""
        loc = self.vehicle.get_location()
        wp  = self.world.get_map().get_waypoint(loc)
        cur = wp
        rel = []
        for _ in range(n):
            nxt = cur.next(dist)
            if not nxt:
                rel += [0.0, 0.0]
                continue
            w    = nxt[0].transform.location
            rel += [w.x - loc.x, w.y - loc.y]
            cur  = nxt[0]
        return np.array(rel, dtype=np.float32)

    # ── 内部ヘルパー ──
    def _on_image(self, img):
        arr      = np.frombuffer(img.raw_data, dtype=np.uint8)
        arr      = arr.reshape((CFG.img_h, CFG.img_w, 4))[:, :, :3]
        self.obs = arr.copy()

    def _get_obs(self):
        t0 = time.time()
        while self.obs is None and time.time() - t0 < 2.0:
            time.sleep(0.01)
        return self.obs

    def _cleanup(self):
        for s in self.sensors.values():
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        self.sensors = {}
        if self.vehicle:
            try:
                self.vehicle.destroy()
            except Exception:
                pass
        self.vehicle = None
        self.obs     = None

    def close(self):
        self._cleanup()
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        self.world.apply_settings(settings)
