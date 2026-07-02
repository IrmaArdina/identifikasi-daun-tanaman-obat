import cv2
import numpy as np

from skimage.feature import (
    graycomatrix,
    graycoprops
)


def extract_texture_feature(image_path):
    """
    Ekstraksi fitur tekstur menggunakan GLCM

    Output:
    [contrast,
     correlation,
     energy,
     homogeneity]
    """

    image = cv2.imread(image_path)

    if image is None:
        return None

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(
        gray,
        (256, 256)
    )

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(
        glcm,
        "contrast"
    )[0, 0]

    correlation = graycoprops(
        glcm,
        "correlation"
    )[0, 0]

    energy = graycoprops(
        glcm,
        "energy"
    )[0, 0]

    homogeneity = graycoprops(
        glcm,
        "homogeneity"
    )[0, 0]

    feature = np.array([
        contrast,
        correlation,
        energy,
        homogeneity
    ])

    return feature