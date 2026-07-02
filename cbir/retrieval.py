import pickle

from cbir.feature_extractor import extract_feature
from cbir.similarity import euclidean_distance


INDEX_FILE = "indexes/features.pkl"


def retrieve_similar_images(query_image, top_k=5):

    query_feature = extract_feature(
        query_image
    )

    with open(
        INDEX_FILE,
        "rb"
    ) as f:

        database = pickle.load(f)

    results = []

    for item in database:

        distance = euclidean_distance(
            query_feature,
            item["feature"]
        )

        results.append(
            {
                "path": item["path"],
                "distance": distance
            }
        )

    results = sorted(
        results,
        key=lambda x: x["distance"]
    )

    return results[:top_k]