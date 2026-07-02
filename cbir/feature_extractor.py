from cbir.color import (
    extract_color_feature
)

from cbir.texture import (
    extract_texture_feature
)

from cbir.shape import (
    extract_shape_feature
)

import numpy as np


def normalize(feature):
    """
    Normalisasi feature vector
    """

    feature = np.array(
        feature,
        dtype=np.float32
    )

    norm = np.linalg.norm(
        feature
    )

    if norm == 0:
        return feature

    return feature / norm


def extract_feature(image_path):
    """
    Menggabungkan:

    Color Histogram
    GLCM
    Hu Moment
    """

    color_feature = (
        extract_color_feature(
            image_path
        )
    )

    texture_feature = (
        extract_texture_feature(
            image_path
        )
    )

    shape_feature = (
        extract_shape_feature(
            image_path
        )
    )

    color_feature = normalize(
        color_feature
    )

    texture_feature = normalize(
        texture_feature
    )

    shape_feature = normalize(
        shape_feature
    )

    feature_vector = np.concatenate([
        color_feature,
        texture_feature,
        shape_feature
    ])

    return feature_vector