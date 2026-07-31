#!/usr/bin/env python3
"""Semantic label taxonomy for the BEV ground segmenter (task 1.3).

Authority for the label ids. Two other files carry the same integers because
they cannot import Python from here -- `rover_sim/urdf/rover_vla.urdf.xacro`
(XML) and `rover_sim/scripts/scene_manager.py` (a different ROS package) --
and `test_bev_projection.py::label_ids_agree_across_packages` parses all three
and fails if they drift. Mirrored by test, not by intent.

Id 0 is left as Gazebo's "unlabelled" background: anything the world does not
annotate (sky, and any prop family added later without a Label plugin) reads
as 0, so ground is explicit and a forgotten annotation fails safe -- it becomes
not-ground, i.e. an obstacle, rather than free space the planner would drive
into.
"""

LABEL_BACKGROUND = 0     # gz default for unannotated geometry (sky included)
LABEL_GROUND = 1         # base ground_plane + scene_manager's ep_ground slab
LABEL_PROP = 2           # ep_prop_* barrels / pillars / crates / balls
LABEL_STRUCTURE = 3      # world-fixed walls, kerbs, parking structures
LABEL_ROVER = 4          # the ego vehicle's own body in the bottom of frame

# The segmenter is binary: ground vs everything else. Only LABEL_GROUND is
# drivable; LABEL_ROVER is deliberately NOT ground even though it occludes it,
# because the contact-row scan must start below the chassis silhouette (1.4).
GROUND_IDS = (LABEL_GROUND,)


def is_ground(labels):
    """Label image (H, W) or (H, W, 3) -> bool ground mask (H, W).

    Gazebo's semantic labels_map is rgb8 with the id replicated across all
    three channels; accept either that or an already-flattened mono image.
    """
    if labels.ndim == 3:
        labels = labels[:, :, 0]
    mask = labels == GROUND_IDS[0]
    for i in GROUND_IDS[1:]:
        mask |= labels == i
    return mask
