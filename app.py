import os
from time import sleep

from flask import (
    Flask,
    render_template,
    request,
    send_from_directory
)

from werkzeug.utils import secure_filename

from cbir.retrieval import retrieve_similar_images

app = Flask(__name__)

# ==========================================
# CONFIG
# ==========================================

UPLOAD_FOLDER = "uploads"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

app.config["UPLOAD_FOLDER"] = (
    UPLOAD_FOLDER
)

# ==========================================
# HOME
# ==========================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )

@app.route("/about")
def about():
    return render_template("about.html")
# ==========================================
# UPLOAD + CBIR
# ==========================================

@app.route(
    "/upload",
    methods=["GET", "POST"]
)
def upload():

    results = []
    query_image = None

    if request.method == "POST":

        if "image" not in request.files:

            return render_template(
                "upload.html",
                results=[],
                query_image=None
            )

        file = request.files["image"]

        if file.filename == "":

            return render_template(
                "upload.html",
                results=[],
                query_image=None
            )

        filename = secure_filename(
            file.filename
        )

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        # Simpan file upload
        file.save(filepath)

        query_image = (
            "uploads/" + filename
        )

        # Simulasi loading
        sleep(3)

        # ======================================
        # CBIR RETRIEVAL
        # ======================================

        results = retrieve_similar_images(
            filepath,
            top_k=5
        )

        for item in results:

            original_path = (
                item["path"]
                .replace("\\", "/")
            )

            # ----------------------------------
            # Jika hasil dari augmented_dataset
            # ----------------------------------
            if "augmented_dataset/" in original_path:

                idx = original_path.find(
                    "augmented_dataset/"
                )

                relative_path = (
                    original_path[idx:]
                )

            # ----------------------------------
            # Jika hasil dari dataset
            # ----------------------------------
            elif "dataset/" in original_path:

                idx = original_path.find(
                    "dataset/"
                )

                relative_path = (
                    original_path[idx:]
                )

            # ----------------------------------
            # Fallback
            # ----------------------------------
            else:

                relative_path = (
                    os.path.basename(
                        original_path
                    )
                )

            item["path"] = relative_path

            item["web_path"] = (
                "/" +
                relative_path.replace(
                    " ",
                    "%20"
                )
            )

            print("=" * 50)
            print("ORIGINAL :", original_path)
            print("RELATIVE :", relative_path)
            print("WEB PATH :", item["web_path"])
            print("=" * 50)

    return render_template(
        "upload.html",
        query_image=query_image,
        results=results
    )


# ==========================================
# DATASET IMAGES
# ==========================================

@app.route(
    "/dataset/<path:filename>"
)
def dataset_file(filename):

    return send_from_directory(
        os.path.abspath(
            "dataset"
        ),
        filename
    )


# ==========================================
# AUGMENTED DATASET IMAGES
# ==========================================

@app.route(
    "/augmented_dataset/<path:filename>"
)
def augmented_file(filename):

    return send_from_directory(
        os.path.abspath(
            "augmented_dataset"
        ),
        filename
    )

@app.route("/dataset")
def dataset():
    return render_template("dataset.html")
# ==========================================
# UPLOAD IMAGES
# ==========================================

@app.route(
    "/uploads/<path:filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        os.path.abspath(
            "uploads"
        ),
        filename
    )


# ==========================================
# RUN APP
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )