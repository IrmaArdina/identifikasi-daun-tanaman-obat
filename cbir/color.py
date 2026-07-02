import cv2
import numpy as np


def extract_color_feature(image_path):
    """
    Ekstraksi fitur warna menggunakan
    HSV Color Histogram

    Output:
    512 fitur
    """

    image = cv2.imread(image_path)

    if image is None:
        return None

    image = cv2.resize(
        image,
        (256, 256)
    )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(
        hist,
        hist
    )

    feature = hist.flatten()

    return feature