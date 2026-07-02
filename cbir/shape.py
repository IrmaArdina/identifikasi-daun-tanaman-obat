import cv2
import numpy as np


def extract_shape_feature(image_path):
    """
    Ekstraksi fitur bentuk menggunakan
    Hu Moments

    Output:
    7 fitur Hu Moments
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

    _, thresh = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    moments = cv2.moments(
        thresh
    )

    hu = cv2.HuMoments(
        moments
    ).flatten()

    hu = np.where(
        hu == 0,
        1e-10,
        hu
    )

    hu = -np.sign(hu) * np.log10(
        np.abs(hu)
    )

    return hu