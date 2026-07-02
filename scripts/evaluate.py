import os
import sys

ROOT_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

sys.path.insert(0, ROOT_DIR)

from cbir.retrieval import retrieve_similar_images


DATASET_PATH = os.path.join(
    ROOT_DIR,
    "dataset"
)

TOP_K = 5


def get_class_name(path):

    parts = path.replace(
        "\\",
        "/"
    ).split("/")

    # Dataset asli
    if "dataset" in parts:

        idx = parts.index(
            "dataset"
        )

        if idx + 1 < len(parts):

            return parts[idx + 1]

    # Dataset augmentasi
    if "augmented_dataset" in parts:

        idx = parts.index(
            "augmented_dataset"
        )

        if idx + 1 < len(parts):

            return parts[idx + 1]

    return "unknown"


def evaluate_query(query_image):

    query_class = get_class_name(
        query_image
    )

    results = retrieve_similar_images(
        query_image,
        top_k=TOP_K
    )

    correct = 0

    print("\n" + "=" * 60)
    print(
        "QUERY :",
        os.path.basename(
            query_image
        )
    )
    print(
        "CLASS :",
        query_class
    )
    print("=" * 60)

    for i, result in enumerate(
        results,
        start=1
    ):

        result_class = get_class_name(
            result["path"]
        )

        is_correct = (
            result_class ==
            query_class
        )

        if is_correct:

            correct += 1

        print(
            f"{i}. "
            f"{result_class:<25} "
            f"Distance: "
            f"{result['distance']:.4f}"
        )

        # Debug path
        print(
            f"   -> {result['path']}"
        )

    precision = (
        correct / TOP_K
    )

    print("-" * 60)
    print(
        f"Correct: "
        f"{correct}/{TOP_K}"
    )

    print(
        f"Precision@{TOP_K}: "
        f"{precision:.2%}"
    )

    return precision


def find_first_image(folder):

    for root, dirs, files in os.walk(
        folder
    ):

        for file in files:

            if file.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            ):

                return os.path.join(
                    root,
                    file
                )

    return None


def main():

    precisions = []

    classes = []

    print("\n")
    print("=" * 60)
    print("EVALUASI CBIR")
    print("=" * 60)

    for item in os.listdir(
        DATASET_PATH
    ):

        class_folder = os.path.join(
            DATASET_PATH,
            item
        )

        if os.path.isdir(
            class_folder
        ):

            query_image = (
                find_first_image(
                    class_folder
                )
            )

            if query_image:

                precision = (
                    evaluate_query(
                        query_image
                    )
                )

                precisions.append(
                    precision
                )

                classes.append(
                    item
                )

    print("\n")
    print("=" * 60)
    print("RINGKASAN HASIL")
    print("=" * 60)

    for cls, prec in zip(
        classes,
        precisions
    ):

        print(
            f"{cls:<25} "
            f"{prec:.2%}"
        )

    average = (
        sum(precisions)
        / len(precisions)
    )

    print("-" * 60)

    print(
        f"Average Precision@{TOP_K}: "
        f"{average:.2%}"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()