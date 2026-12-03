"""Data transforms required by the final PhyperGait configurations."""

import numpy as np
import torchvision.transforms as T

from data import transform as base_transform
from utils import get_valid_args, is_dict, is_list


class InversePosesPre:
    """Randomly swap left/right COCO joints for each frame."""

    def __init__(self, probability=0.5, joint_format="coco"):
        self.probability = probability
        if joint_format == "coco":
            self.invers_arr = [
                0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15
            ]
        elif joint_format in ["alphapose", "openpose"]:
            self.invers_arr = [
                0, 1, 5, 6, 7, 2, 3, 4, 11, 12, 13, 8, 9, 10, 15, 14, 17, 16
            ]
        else:
            raise ValueError(f"Unsupported joint format: {joint_format}")

    def __call__(self, data):
        for frame_idx in range(len(data)):
            if np.random.random() <= self.probability:
                data[frame_idx] = data[frame_idx, self.invers_arr, :]
        return data


class JointNoise:
    """Add one Gaussian coordinate offset per joint across a sequence."""

    def __init__(self, std=0.25):
        self.std = std

    def __call__(self, data):
        noise = np.hstack(
            (
                np.random.normal(0, self.std, (data.shape[1], 2)),
                np.zeros((data.shape[1], 1)),
            )
        ).astype(np.float32)
        return data + np.repeat(noise[np.newaxis, ...], data.shape[0], axis=0)


class GaitTR_MultiInput:
    """Build joint, relative-joint, velocity, and bone pose channels."""

    def __init__(self, joint_format="coco"):
        if joint_format == "coco":
            self.connect_joint = np.array(
                [5, 0, 0, 1, 2, 0, 0, 5, 6, 7, 8, 5, 6, 11, 12, 13, 14]
            )
            self.center = 0
        elif joint_format in ["alphapose", "openpose"]:
            self.connect_joint = np.array(
                [1, 1, 1, 2, 3, 1, 5, 6, 2, 8, 9, 5, 11, 12, 0, 0, 14, 15]
            )
            self.center = 1
        else:
            raise ValueError(f"Unsupported joint format: {joint_format}")

    def __call__(self, data):
        data = np.transpose(data, (2, 0, 1))
        data = data[:2, :, :]

        channels, frames, joints = data.shape
        data_new = np.zeros((5, channels, frames, joints))

        data_new[0, :channels, :, :] = data
        for joint_idx in range(joints):
            data_new[1, :, :, joint_idx] = (
                data[:, :, joint_idx] - data[:, :, self.center]
            )

        for frame_idx in range(frames - 2):
            data_new[2, :, frame_idx, :] = (
                data[:, frame_idx + 1, :] - data[:, frame_idx, :]
            )
            data_new[3, :, frame_idx, :] = (
                data[:, frame_idx + 2, :] - data[:, frame_idx, :]
            )

        for joint_idx in range(len(self.connect_joint)):
            data_new[4, :, :, joint_idx] = (
                data[:, :, joint_idx] - data[:, :, self.connect_joint[joint_idx]]
            )

        data_new = data_new.reshape(5 * channels, frames, joints)
        return np.transpose(data_new, (1, 2, 0))


class SkeletonInput:
    """Convert a pose sequence from (T, V, C) to (C, T, V, 1)."""

    def __call__(self, data):
        data = np.transpose(data, (2, 0, 1))
        return data[..., np.newaxis]


def get_transform(trf_cfg=None):
    if is_dict(trf_cfg):
        transform = getattr(base_transform, trf_cfg["type"])
        valid_trf_arg = get_valid_args(transform, trf_cfg, ["type"])
        return transform(**valid_trf_arg)
    if trf_cfg is None:
        return lambda x: x
    if is_list(trf_cfg):
        return [get_transform(cfg) for cfg in trf_cfg]
    raise TypeError("Unsupported transform configuration type")


def Compose(trf_cfg):
    if not is_list(trf_cfg):
        raise TypeError("trf_cfg must be a list")
    return T.Compose([get_transform(cfg) for cfg in trf_cfg])
