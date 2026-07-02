import numpy as np


def euclidean_distance(feature1, feature2):
    """
    Menghitung Euclidean Distance
    antara dua feature vector
    """

    return np.linalg.norm(
        feature1 - feature2
    )