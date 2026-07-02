import os
import sys
import pickle

# ==========================================
# ROOT PROJECT
# ==========================================

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(
    0,
    ROOT_DIR
)

# ==========================================
# IMPORT FEATURE EXTRACTOR
# ==========================================

from cbir.feature_extractor import (
    extract_feature
)

# ==========================================
# CONFIG
# ==========================================

DATASET_PATH = os.path.join(
    ROOT_DIR,
    "augmented_dataset"
)

OUTPUT_DIR = os.path.join(
    ROOT_DIR,
    "indexes"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "features.pkl"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ==========================================
# DATABASE FITUR
# ==========================================

database = []

total_processed = 0
total_failed = 0

print("\n")
print("=" * 60)
print("MEMBANGUN INDEX FITUR DATASET AUGMENTASI")
print("=" * 60)

# ==========================================
# LOOP DATASET
# ==========================================

for root, dirs, files in os.walk(
    DATASET_PATH
):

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
        ).replace(
            "\\",
            "/"
        )

        print(
            f"Processing: {image_path}"
        )

        try:

            feature = extract_feature(
                image_path
            )

            if feature is None:

                total_failed += 1

                print(
                    f"FAILED : {image_path}"
                )

                continue

            database.append(
                {
                    "path": image_path,
                    "feature": feature
                }
            )

            total_processed += 1

        except Exception as e:

            total_failed += 1

            print(
                f"ERROR : {image_path}"
            )

            print(e)

# ==========================================
# SAVE INDEX
# ==========================================

with open(
    OUTPUT_FILE,
    "wb"
) as f:

    pickle.dump(
        database,
        f
    )

# ==========================================
# SUMMARY
# ==========================================

print("\n")
print("=" * 60)
print(
    f"Total gambar berhasil diproses : {total_processed}"
)
print(
    f"Total gambar gagal            : {total_failed}"
)
print(
    f"Total index tersimpan         : {len(database)}"
)
print(
    f"File index tersimpan          : {OUTPUT_FILE}"
)
print("=" * 60)