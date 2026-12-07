import gc
import json
import os

import numpy as np
from pyquaternion import Quaternion
from nuscenes.utils.splits import create_splits_scenes
from tqdm import tqdm

# nuScenes metadata only (no camera, lidar, or radar files).
# Train and val scenes are in v1.0-trainval. Test scenes are in v1.0-test.
# The test archive has ego poses and an empty annotation table, so test
# samples still have a future path and have no nearby objects.
DATAROOT = os.path.expanduser("./data/sets")
OUTPUT_FILE = "nuscenes_waypoints.json"
VERSIONS = ("v1.0-trainval", "v1.0-test")

PAST_STEPS = 3  # 1.5, 1.0, and 0.5 seconds ago at 2 Hz
FUTURE_STEPS = 6  # 0.5 through 3.0 seconds ahead at 2 Hz
MAX_AGENTS = 10
AGENT_RADIUS_M = 40.0


def global_to_ego_frame(global_xy, ego_translation, ego_rotation):
    """
    Transform a global (x, y) point into the ego frame.
    +X is forward, +Y is left.
    """
    dx = global_xy[0] - ego_translation[0]
    dy = global_xy[1] - ego_translation[1]
    rot_matrix = Quaternion(ego_rotation).rotation_matrix
    local_point = np.dot(rot_matrix.T, np.array([dx, dy, 0.0]))
    return local_point[:2]


def wrap_angle(angle):
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def yaw_of(rotation):
    return float(Quaternion(rotation).yaw_pitch_roll[0])


def load_table(version, table_name):
    path = os.path.join(DATAROOT, version, f"{table_name}.json")
    with open(path) as f:
        return json.load(f)


def index_by_token(rows):
    return {row["token"]: row for row in rows}


def lidar_keyframe_pose_tokens(version):
    """Map each keyframe sample to its LIDAR_TOP ego_pose token."""
    sample_data = load_table(version, "sample_data")
    pose_tokens = {}
    for row in sample_data:
        if row["is_key_frame"] and "LIDAR_TOP" in row["filename"]:
            pose_tokens[row["sample_token"]] = row["ego_pose_token"]
    del sample_data
    gc.collect()
    return pose_tokens


def load_needed_poses(version, pose_tokens):
    needed = set(pose_tokens.values())
    poses = {}
    for row in load_table(version, "ego_pose"):
        if row["token"] in needed:
            poses[row["token"]] = row
    gc.collect()
    return poses


def class_group(category_name):
    if category_name.startswith("human.pedestrian"):
        return "pedestrian"
    if category_name in ("vehicle.bicycle", "vehicle.motorcycle"):
        return "bicycle"
    if category_name.startswith("vehicle."):
        return "vehicle"
    return "other"


def motion_tag(attribute_names):
    for tag in ("moving", "stopped", "parked"):
        if any(tag in name for name in attribute_names):
            return tag
    return "other"


def annotation_speed(ann, anns_by_token, samples_by_token):
    """Horizontal speed in m/s from the annotation track. 0 when unknown."""
    has_prev = ann["prev"] != ""
    has_next = ann["next"] != ""
    if not has_prev and not has_next:
        return 0.0

    first = anns_by_token[ann["prev"]] if has_prev else ann
    last = anns_by_token[ann["next"]] if has_next else ann
    t0 = samples_by_token[first["sample_token"]]["timestamp"]
    t1 = samples_by_token[last["sample_token"]]["timestamp"]
    dt = (t1 - t0) * 1e-6
    max_dt = 3.0 if has_prev and has_next else 1.5
    if dt <= 0.0 or dt > max_dt:
        return 0.0

    dx = last["translation"][0] - first["translation"][0]
    dy = last["translation"][1] - first["translation"][1]
    return float(np.hypot(dx, dy) / dt)


def empty_agent():
    return {
        "present": 0,
        "xy": [0.0, 0.0],
        "length": 0.0,
        "width": 0.0,
        "relative_heading": 0.0,
        "speed_mps": 0.0,
        "class_group": "other",
        "motion": "other",
    }


def round_pair(xy):
    return [round(float(xy[0]), 4), round(float(xy[1]), 4)]


def scene_samples(scene, samples_by_token):
    samples = []
    token = scene["first_sample_token"]
    while token != "":
        sample = samples_by_token[token]
        samples.append(sample)
        token = sample["next"]
    return samples


def pose_of(sample, pose_tokens, poses):
    pose_token = pose_tokens.get(sample["token"])
    if pose_token is None:
        return None
    pose = poses.get(pose_token)
    if pose is None:
        return None
    return pose["translation"], pose["rotation"], pose["timestamp"]


def nearby_agents(sample, ego_translation, ego_rotation, ego_yaw, tables):
    anns = tables["anns_by_sample"].get(sample["token"], [])
    candidates = []
    for ann in anns:
        local_xy = global_to_ego_frame(ann["translation"], ego_translation, ego_rotation)
        distance = float(np.hypot(local_xy[0], local_xy[1]))
        if distance > AGENT_RADIUS_M:
            continue
        category_name = tables["category_by_instance"][ann["instance_token"]]
        attribute_names = [
            tables["attribute_names"][token] for token in ann["attribute_tokens"]
        ]
        agent_yaw = yaw_of(ann["rotation"])
        # nuScenes box size is [width, length, height].
        width, length = ann["size"][0], ann["size"][1]
        candidates.append(
            (
                distance,
                {
                    "present": 1,
                    "xy": round_pair(local_xy),
                    "length": round(float(length), 4),
                    "width": round(float(width), 4),
                    "relative_heading": round(wrap_angle(agent_yaw - ego_yaw), 4),
                    "speed_mps": round(
                        annotation_speed(
                            ann, tables["anns_by_token"], tables["samples_by_token"]
                        ),
                        4,
                    ),
                    "class_group": class_group(category_name),
                    "motion": motion_tag(attribute_names),
                },
            )
        )

    candidates.sort(key=lambda item: item[0])
    agents = [agent for _, agent in candidates[:MAX_AGENTS]]
    while len(agents) < MAX_AGENTS:
        agents.append(empty_agent())
    return agents


def extract_version(version, scene_splits):
    print(f"Indexing {version}...")
    scenes = load_table(version, "scene")
    samples_by_token = index_by_token(load_table(version, "sample"))
    logs_by_token = index_by_token(load_table(version, "log"))
    attributes = load_table(version, "attribute")
    categories = index_by_token(load_table(version, "category"))
    instances = load_table(version, "instance")
    annotations = load_table(version, "sample_annotation")

    pose_tokens = lidar_keyframe_pose_tokens(version)
    poses = load_needed_poses(version, pose_tokens)

    anns_by_token = index_by_token(annotations)
    anns_by_sample = {}
    for ann in annotations:
        anns_by_sample.setdefault(ann["sample_token"], []).append(ann)

    category_by_instance = {
        inst["token"]: categories[inst["category_token"]]["name"] for inst in instances
    }
    tables = {
        "anns_by_token": anns_by_token,
        "anns_by_sample": anns_by_sample,
        "samples_by_token": samples_by_token,
        "category_by_instance": category_by_instance,
        "attribute_names": {row["token"]: row["name"] for row in attributes},
    }

    dataset_samples = []
    allowed_splits = {"v1.0-trainval": {"train", "val"}, "v1.0-test": {"test"}}[version]

    for scene in tqdm(scenes, desc=f"Scenes in {version}"):
        split = scene_splits.get(scene["name"])
        if split not in allowed_splits:
            continue

        frames = scene_samples(scene, samples_by_token)
        frame_poses = [pose_of(sample, pose_tokens, poses) for sample in frames]
        location = logs_by_token[scene["log_token"]]["location"]

        last_start = len(frames) - FUTURE_STEPS
        for i in range(PAST_STEPS, last_start):
            window = frame_poses[i - PAST_STEPS : i + FUTURE_STEPS + 1]
            if any(pose is None for pose in window):
                continue

            curr_trans, curr_rot, curr_ts = frame_poses[i]
            prev_trans, prev_rot, prev_ts = frame_poses[i - 1]
            dt = (curr_ts - prev_ts) * 1e-6
            if dt <= 0.0:
                continue

            history = [
                round_pair(
                    global_to_ego_frame(frame_poses[i - step][0], curr_trans, curr_rot)
                )
                for step in (PAST_STEPS, PAST_STEPS - 1, PAST_STEPS - 2)
            ]
            future = [
                round_pair(
                    global_to_ego_frame(frame_poses[i + step][0], curr_trans, curr_rot)
                )
                for step in range(1, FUTURE_STEPS + 1)
            ]

            step_distance = float(np.hypot(history[-1][0], history[-1][1]))
            yaw_rate = wrap_angle(yaw_of(curr_rot) - yaw_of(prev_rot)) / dt

            dataset_samples.append(
                {
                    "split": split,
                    "scene_name": scene["name"],
                    "location": location,
                    "sample_token": frames[i]["token"],
                    "ego_history_xy": history,
                    "speed_mps": round(step_distance / dt, 4),
                    "yaw_rate_rps": round(yaw_rate, 4),
                    "agents": nearby_agents(
                        frames[i], curr_trans, curr_rot, yaw_of(curr_rot), tables
                    ),
                    "waypoints_xy": future,
                }
            )

    return dataset_samples


def extract_dataset():
    scene_splits = {}
    for split, names in create_splits_scenes().items():
        if split in ("train", "val", "test"):
            for name in names:
                scene_splits[name] = split

    dataset_samples = []
    for version in VERSIONS:
        dataset_samples.extend(extract_version(version, scene_splits))
        gc.collect()

    with open(OUTPUT_FILE, "w") as f:
        json.dump(dataset_samples, f)

    counts = {}
    for row in dataset_samples:
        counts[row["split"]] = counts.get(row["split"], 0) + 1

    print(f"\nWrote {len(dataset_samples)} samples to {OUTPUT_FILE}.")
    for split in ("train", "val", "test"):
        print(f"  {split}: {counts.get(split, 0)}")
    if dataset_samples:
        preview = dict(dataset_samples[0])
        preview["agents"] = preview["agents"][:2]
        print("Sample entry preview (first two agent slots):")
        print(json.dumps(preview, indent=2))


if __name__ == "__main__":
    extract_dataset()
