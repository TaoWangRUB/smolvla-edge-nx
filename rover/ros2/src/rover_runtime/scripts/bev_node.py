#!/usr/bin/env python3
"""BEV front-end node (change rover-bev-frontend, tasks 1.3/1.5).

    camera --> ground mask --> per-column contact ray-cast --> ego grid
                                                                  |
                                        odom-frame accumulation   v
                                   /bev/image  (policy second camera key, B5)
                                   /bev/costmap (Nav2 layer input, B6)

Everything metric lives in bev_projection.py; this file is wiring plus the
ground segmentation, which is the one part B3 says will lie to you.

Ground mask sources (`mask_source` parameter):

  unet       the learned segmenter (task 1.3), trained on the sim's semantic
             labels. The only eval-valid source. Needs `unet_weights`.
  labels     a semantic label image from the simulator. Ground truth, and the
             teacher for the learned segmenter (task 1.3). Sim only.
  bootstrap  seed the ground colour from the image's bottom-centre patch --
             the rover is standing on that patch, so it is ground by
             construction -- then threshold colour distance. This exists so
             the pipeline runs before the segmenter is trained. It adapts to
             scene_manager.py's per-episode ground-colour randomization, which
             a fixed colour threshold does not, but it is still a heuristic:
             it is NOT eval-valid and the node says so at startup (B3).

Interfaces
  in   /vla_camera/image          sensor_msgs/Image   rgb8/bgr8
       /vla_camera/labels         sensor_msgs/Image   rgb8/mono8 (labels mode)
       /ackermann/gt_odom         nav_msgs/Odometry   pose for accumulation
       /goal_memory/relative      Float32MultiArray [range, bearing, bx, by]
  out  /bev/image                 sensor_msgs/Image   rgb8, 120x120
       /bev/costmap               nav_msgs/OccupancyGrid  -1 unknown / 0 / 100
"""

import threading
from collections import deque

import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32MultiArray
    _HAS_ROS = True
except ImportError:      # pragma: no cover - exercised only outside ROS
    _HAS_ROS = False
    Node = object

from bev_labels import LABEL_GROUND, is_ground
from bev_projection import (AGE_S, CH_OBSERVED, CH_OBSTACLE, COL_STRIDE,
                            BevGrid, OdomBevGrid, chassis_row, rasterize)


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


GROUND_LABEL = LABEL_GROUND
BOOTSTRAP_TOL = 40.0      # RGB euclidean distance, 0-255


def ground_mask_bootstrap(rgb, tol=BOOTSTRAP_TOL, band=0.08):
    """Ground = whatever lies just beyond the rover's own bumper (B3's trap).

    The reference is read from a full-width band immediately above the chassis
    silhouette -- the nearest real ground the camera can see -- so it tracks
    scene_manager.py's per-episode ground-colour slab, which a fixed threshold
    does not. Full width rather than centre-only because at docking range the
    target prop fills the centre of that band and the median then still reads
    ground. Sampling the image's true bottom reads the ROVER instead, which is
    how this started at 41% recall.
    """
    h, w, _ = rgb.shape
    v1 = chassis_row(h)
    v0 = max(0, v1 - int(h * band))
    ref = np.median(rgb[v0:v1].reshape(-1, 3), axis=0)
    d = np.linalg.norm(rgb.astype(np.float32) - ref[None, None, :], axis=2)
    return d < tol


def ground_mask_labels(label_img, ground_label=GROUND_LABEL):
    if ground_label == LABEL_GROUND:
        return is_ground(label_img)
    return (label_img[:, :, 0] if label_img.ndim == 3 else label_img) == ground_label


def occupancy_cells(grid):
    """BevGrid -> int8 array in OccupancyGrid order. -1 unknown, 0 free, 100 occupied.

    BevGrid rows run backwards in x and columns backwards in y; OccupancyGrid is
    row-major from its lower-left origin with +x right, +y up.
    """
    obs = grid.data[:, :, CH_OBSERVED] > 0.5
    occ = grid.data[:, :, CH_OBSTACLE] > 0.5
    cells = np.where(obs, np.where(occ, 100, 0), -1).astype(np.int8)
    return cells[::-1, ::-1].T


def to_occupancy(grid, stamp, frame_id='base_link'):
    """BevGrid -> OccupancyGrid. Unobserved publishes as -1, never as free."""
    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.info.resolution = float(grid.cell)
    msg.info.width = msg.info.height = int(grid.n)
    msg.info.origin.position.x = float(grid.x_min)
    msg.info.origin.position.y = float(grid.y_min)
    msg.info.origin.orientation.w = 1.0
    msg.data = occupancy_cells(grid).ravel().tolist()
    return msg


def to_image_msg(grid, stamp, frame_id='base_link'):
    img = grid.as_image()
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = img.shape[0], img.shape[1]
    msg.encoding = 'rgb8'
    msg.is_bigendian = 0
    msg.step = img.shape[1] * 3
    msg.data = img.tobytes()
    return msg


class BevNode(Node):
    def __init__(self):
        super().__init__('bev_front_end', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.declare_parameter('mask_source', 'bootstrap')
        self.declare_parameter('unet_weights', '')
        self.declare_parameter('odom_topic', '/ackermann/gt_odom')
        self.declare_parameter('period_s', 0.2)
        self.declare_parameter('col_stride', COL_STRIDE)
        self.declare_parameter('age_s', AGE_S)
        self.declare_parameter('accumulate', True)

        self.mask_source = self.get_parameter('mask_source').value
        # Built once at startup, not per frame: constructing the module and
        # moving it to the device costs more than the forward pass, and the
        # first CUDA call is a multi-hundred-ms warm-up that must not land
        # inside a tick (the same pre-warm rule as the policy server, D9).
        self.seg = None
        if self.mask_source == 'unet':
            from bev_segmenter import GroundSegmenter
            w = self.get_parameter('unet_weights').value
            if not w:
                raise RuntimeError('mask_source=unet needs unet_weights')
            self.seg = GroundSegmenter(w)
            self.seg.mask(np.zeros((8, 8, 3), dtype=np.uint8))
            self.get_logger().info(f'ground segmenter loaded: {w} '
                                   f'({self.seg.meta.get("test_metrics")})')

        self.col_stride = int(self.get_parameter('col_stride').value)
        self.accumulate = bool(self.get_parameter('accumulate').value)
        self.acc = OdomBevGrid(age_s=float(self.get_parameter('age_s').value))

        self.rgb = None
        self.rgb_t = None
        self.rgbs = {}
        self.labels = {}
        self.pose = None
        self.poses = deque(maxlen=64)
        self.goal = None
        self._busy = False

        self.pub_img = self.create_publisher(Image, '/bev/image', 1)
        self.pub_map = self.create_publisher(OccupancyGrid, '/bev/costmap', 1)
        self.create_subscription(Image, '/vla_camera/image', self.on_image, 1)
        self.create_subscription(Image, '/vla_camera/labels', self.on_labels, 1)
        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.on_odom, 50)
        self.create_subscription(Float32MultiArray, '/goal_memory/relative',
                                 self.on_goal, 10)
        self.create_timer(float(self.get_parameter('period_s').value), self.tick)

        if self.mask_source == 'bootstrap':
            self.get_logger().warn(
                'mask_source=bootstrap is a colour heuristic (B3): fine for '
                'bring-up, NOT valid for evaluation numbers')

    def on_image(self, m):
        if m.encoding not in ('rgb8', 'bgr8'):
            return
        a = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, 3)
        self.rgb = a[:, :, ::-1] if m.encoding == 'bgr8' else a
        self.rgbs[stamp_s(m.header)] = self.rgb
        while len(self.rgbs) > 16:
            del self.rgbs[next(iter(self.rgbs))]
        # The IMAGE's stamp is the observation time, not the tick's. A frame can
        # be a whole camera period old by the time the timer fires, and at
        # 0.5 m/s that is ~0.1 m of pose error baked into the ego crop.
        self.rgb_t = stamp_s(m.header)

    def on_labels(self, m):
        # gz's semantic labels_map arrives as rgb8 with the id in every
        # channel; a mono8 label image is accepted too (recorded episodes).
        n = {'mono8': 1, 'rgb8': 3, 'bgr8': 3}.get(m.encoding)
        if n is None:
            return
        # Keyed by stamp, not "latest": the label camera is a SEPARATE sensor
        # from the RGB one and their messages interleave, so taking whichever
        # arrived last pairs a mask with the wrong frame. Measured: only 5 of
        # 34 grids matched an offline render of the same episode until this
        # was keyed, and the two are the same code on the same pixels.
        self.labels[stamp_s(m.header)] = np.frombuffer(
            m.data, dtype=np.uint8).reshape(m.height, m.width, n)[:, :, 0]
        while len(self.labels) > 16:
            del self.labels[next(iter(self.labels))]

    def on_odom(self, m):
        from goal_memory_node import quat_yaw
        p = m.pose.pose.position
        self.pose = (p.x, p.y, quat_yaw(m.pose.pose.orientation))
        # Short history so a frame can be paired with the pose it was actually
        # taken at. 50 Hz odom, ~1 s of depth -- enough to cover any plausible
        # camera latency without becoming a TF buffer.
        self.poses.append((stamp_s(m.header), self.pose))

    def pose_at(self, t):
        """Recorded pose nearest time t, or the latest if there is no history.

        Deliberately nearest-sample rather than interpolated: it is exactly
        what `datagen/bev_render.py` does offline, and `test_bev_replay.py`
        requires the two to agree. If this becomes interpolation, that one
        must move with it.
        """
        if not self.poses:
            return self.pose
        if t is None:
            return self.poses[-1][1]
        return min(self.poses, key=lambda r: abs(r[0] - t))[1]

    def on_goal(self, m):
        if len(m.data) >= 4:
            self.goal = (float(m.data[2]), float(m.data[3]))

    def tick(self):
        if self._busy or self.rgb is None:
            return
        self._busy = True
        # Rasterization is tens of milliseconds of Python; keep it off the
        # executor or /clock and the 50 Hz tracker queue behind it.
        t, rgb, labels = self.select()
        if rgb is None:
            self._busy = False
            return
        threading.Thread(target=self._build,
                         args=(rgb, labels, self.pose_at(t), self.goal, t),
                         daemon=True).start()

    def select(self):
        """Newest (stamp, rgb, labels) the node can rasterize consistently.

        In `labels` mode the two images come from SEPARATE gz sensors and the
        label frame can lag its RGB by a message, so taking the newest RGB and
        whatever labels exist pairs a mask with the wrong frame. Take the
        newest stamp present in both instead; in the other modes the mask is a
        function of the RGB alone and the newest frame is always usable.
        """
        if self.mask_source != 'labels':
            return self.rgb_t, self.rgb, None
        common = [t for t in self.rgbs if t in self.labels]
        if not common:
            return None, None, None
        t = max(common)
        return t, self.rgbs[t], self.labels[t]

    def _build(self, rgb, labels, pose, goal, t):
        try:
            if self.mask_source == 'unet':
                mask = self.seg.mask(rgb)
            elif self.mask_source == 'labels':
                if labels is None or labels.shape != rgb.shape[:2]:
                    return
                mask = ground_mask_labels(labels)
            else:
                mask = ground_mask_bootstrap(rgb)

            grid = rasterize(mask, col_stride=self.col_stride)
            # Everything downstream is timestamped with the IMAGE, not with
            # now(): the accumulator ages evidence in observation time, and a
            # consumer that fuses /bev/image with anything else needs the
            # stamp to mean "when this was seen", not "when it was published".
            if t is None:
                t = self.get_clock().now().nanoseconds * 1e-9

            if self.accumulate and pose is not None:
                self.acc.integrate(grid, pose, t)
                grid = self.acc.crop_ego(pose, t, grid=grid)
            if goal is not None:
                grid.render_goal(*goal)

            msg_stamp = Time(seconds=t).to_msg()
            self.pub_img.publish(to_image_msg(grid, msg_stamp))
            self.pub_map.publish(to_occupancy(grid, msg_stamp))
        finally:
            self._busy = False


def main():
    rclpy.init()
    rclpy.spin(BevNode())


if __name__ == '__main__':
    main()
