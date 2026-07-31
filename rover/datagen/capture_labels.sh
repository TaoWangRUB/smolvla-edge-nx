#!/bin/bash
# Semantic-label capture for the ground segmenter (change rover-bev-frontend,
# task 1.3). Same loop as batch_datagen.sh, but the sim is launched with
# labels:=true and the recorder writes labels/%06d.png beside every frame.
#
# Runs on the HOST (ROS 2 Jazzy + gz Harmonic installed natively) or in the
# sim container -- set WS to whichever workspace is built.
#
#   bash rover/datagen/capture_labels.sh
#   SEEDS_PER_SCENE=5 OUT_ROOT=/tmp/cap bash rover/datagen/capture_labels.sh
#
# Seed ranges deliberately reuse the datagen train ranges (1000/2000/3000) and
# NEVER touch 9000+, which is the eval set the 1.4 gate scores on: the
# segmenter must not have seen the episodes it will be measured through.
export GZ_IP=127.0.0.1
WS="${WS:-/home/taowang/workspace/smolvla-edge-nx/rover/ros2}"
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"

OUT_ROOT="${OUT_ROOT:-/home/taowang/workspace/smolvla-edge-nx/rover/data/labels_raw}"
LOG="${LOG:-$OUT_ROOT/capture.log}"
WORLDS="$WS/install/rover_sim/share/rover_sim/worlds"
mkdir -p "$OUT_ROOT"

echo "CAPTURE_START $(date +%T)" >> "$LOG"

kill_sim () {
  pkill -f "ros2 launch rover_sim" 2>/dev/null
  pkill -f "gz sim" 2>/dev/null
  pkill -f parameter_bridge 2>/dev/null
  pkill -f robot_state_publisher 2>/dev/null
  pkill -f state_publisher.py 2>/dev/null
  sleep 4
}

run_scene () {
  local scene=$1 seed0=$2 n=$3
  kill_sim
  ros2 launch rover_sim sim_bringup.launch.py labels:=true \
    world:="$WORLDS/$scene.sdf" > "/tmp/sim_labels_$scene.log" 2>&1 &
  for i in $(seq 1 80); do
    grep -qaE "activated ackermann_steering" "/tmp/sim_labels_$scene.log" && break
    sleep 3
  done
  if ! grep -qaE "activated ackermann_steering" "/tmp/sim_labels_$scene.log"; then
    echo "ERROR sim $scene failed to start" >> "$LOG"
    return 1
  fi
  echo "SCENE_UP $scene" >> "$LOG"
  for k in $(seq 0 $((n - 1))); do
    local seed=$((seed0 + k))
    local dir
    dir=$(printf '%s/%s_seed%05d' "$OUT_ROOT" "$scene" "$seed")
    # Idempotent by default: gz service calls intermittently time out under
    # batch load (README ops gotcha) and take the whole episode with them --
    # 29 of 100 on the first task-1.3 run. Re-running the script fills the
    # holes instead of redoing the work. RETRY_ALL=1 forces a full redo.
    if [ -z "$RETRY_ALL" ] && [ -n "$(ls "$dir/labels" 2>/dev/null)" ]; then
      continue
    fi
    out=$(timeout 240 ros2 run rover_expert run_episode.py \
          --scene "$scene" --seed "$seed" --labels --out-root "$OUT_ROOT" \
          2>/dev/null | grep -oE "\{.*\}" | tail -1)
    echo "EPISODE_DONE $scene $seed $out" >> "$LOG"
  done
}

# open_ground and corridor spawn the randomized ground slab, so they carry the
# ground-colour axis the segmenter is validated on. parking_lot is in
# NO_SLAB_SCENES (its bay lines must stay visible) and is the fixed-ground
# control slice -- fewer episodes, it varies only by lighting.
run_scene open_ground "${OG_SEED0:-1000}" "${SEEDS_PER_SCENE:-40}"
run_scene corridor    "${CO_SEED0:-2000}" "${SEEDS_PER_SCENE:-40}"
run_scene parking_lot "${PL_SEED0:-3000}" "$(( ${SEEDS_PER_SCENE:-40} / 2 ))"

kill_sim
echo "CAPTURE_DONE $(date +%T) episodes=$(grep -c EPISODE_DONE "$LOG")" >> "$LOG"
