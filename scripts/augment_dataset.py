import os
import cv2
import numpy as np

DATASET_DIR = "dataset"
OUTPUT_DIR = "augmented_dataset"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


def save_image(path, image):

    folder = os.path.dirname(path)

    os.makedirs(
        folder,
        exist_ok=True
    )

    cv2.imwrite(
        path,
        image
    )


def rotate_image(image, angle):

    h, w = image.shape[:2]

    center = (
        w // 2,
        h // 2
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    return cv2.warpAffine(
        image,
        matrix,
        (w, h)
    )


def change_brightness(image, value):

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(hsv)

    # ubah ke int16 dulu
    v = v.astype(np.int16)

    v = np.clip(
        v + value,
        0,
        255
    )

    v = v.astype(np.uint8)

    hsv = cv2.merge(
        [h, s, v]
    )

    return cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )

total_original = 0
total_augmented = 0

print("\nMulai augmentasi...\n")

for root, dirs, files in os.walk(DATASET_DIR):

    for file in files:

        if not file.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png"
            )
        ):
            continue

        image_path = os.path.join(
            root,
            file
        )

        image = cv2.imread(
            image_path
        )

        if image is None:
            continue

        total_original += 1

        relative_path = os.path.relpath(
            image_path,
            DATASET_DIR
        )

        filename = os.path.splitext(
            os.path.basename(
                relative_path
            )
        )[0]

        output_folder = os.path.join(
            OUTPUT_DIR,
            os.path.dirname(
                relative_path
            )
        )

        # ==========================
        # ORIGINAL
        # ==========================

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_orig.jpg"
            ),
            image
        )

        # ==========================
        # FLIP
        # ==========================

        flip = cv2.flip(
            image,
            1
        )

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_flip.jpg"
            ),
            flip
        )

        # ==========================
        # ROTATE 90
        # ==========================

        rot90 = rotate_image(
            image,
            90
        )

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_rot90.jpg"
            ),
            rot90
        )

        # ==========================
        # ROTATE 180
        # ==========================

        rot180 = rotate_image(
            image,
            180
        )

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_rot180.jpg"
            ),
            rot180
        )

        # ==========================
        # BRIGHTER
        # ==========================

        bright = change_brightness(
            image,
            40
        )

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_bright.jpg"
            ),
            bright
        )

        # ==========================
        # DARKER
        # ==========================

        dark = change_brightness(
            image,
            -40
        )

        save_image(
            os.path.join(
                output_folder,
                f"{filename}_dark.jpg"
            ),
            dark
        )

        total_augmented += 6

print("=" * 60)
print(
    "Total gambar asli :",
    total_original
)
print(
    "Total hasil augmentasi :",
    total_augmented
)
print(
    "Total dataset akhir :",
    total_augmented
)
print("=" * 60)