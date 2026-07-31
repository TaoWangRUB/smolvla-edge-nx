#!/usr/bin/env python3
"""Record /bev/image to <stamp>.npy files (change rover-bev-frontend, 1.6).

The live half of `eval_results/test_bev_replay.py`: run this beside a live
`bev_node` while an episode plays, then diff what the node published against
what `datagen/bev_render.py` reconstructs from the recorded frames alone. If
they disagree, the dataset's second camera key is not what the robot will see.

  ros2 run rover_runtime bev_capture.py --out /tmp/bev_live
"""

import argparse
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image


class Capture(Node):
    def __init__(self, out):
        super().__init__('bev_capture', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.out = out
        os.makedirs(out, exist_ok=True)
        self.n = 0
        self.create_subscription(Image, '/bev/image', self.on_bev, 10)

    def on_bev(self, m):
        if m.encoding != 'rgb8':
            return
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(
            m.height, m.width, 3)
        # Filename IS the sim-time stamp: the offline path matches on it, and
        # a frame counter would not survive a dropped publish.
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        np.save(os.path.join(self.out, f'{t:.6f}.npy'), img)
        self.n += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rclpy.init()
    node = Capture(args.out)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    print(f'captured {node.n} BEV frames to {args.out}')


if __name__ == '__main__':
    main()
