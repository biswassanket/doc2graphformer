import os
import shutil
import requests
import zipfile
from src.utils import create_folder

from src.paths import DATA


def download_url(url, save_path, chunk_size=128):
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(save_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=chunk_size):
                file.write(chunk)


def funsd():
    print("Downloading FUNSD")

    dlz = DATA / "funsd.zip"
    download_url("https://guillaumejaume.github.io/FUNSD/dataset.zip", dlz)
    with zipfile.ZipFile(dlz, "r") as zip_ref:
        zip_ref.extractall(DATA)
    os.remove(dlz)
    os.rename(DATA / "dataset", DATA / "FUNSD")

    # adjusted annotations
    aa_train = os.path.join(DATA / "adjusted_annotations.zip")
    download_url(
        "https://docs.google.com/uc?export=download&id=1cQE2dnLGh93u3xMUeGQRXM81tF2l0Zut",
        aa_train,
    )
    with zipfile.ZipFile(aa_train, "r") as zip_ref:
        zip_ref.extractall(DATA / "FUNSD/training_data")
    os.remove(aa_train)

    aa_test = os.path.join(DATA / "adjusted_annotations.zip")
    download_url(
        "https://docs.google.com/uc?export=download&id=18LXbRhjnkdsAvWBFhUdr7_44bfaBo0-v",
        aa_test,
    )
    with zipfile.ZipFile(aa_test, "r") as zip_ref:
        zip_ref.extractall(DATA / "FUNSD/testing_data")
    os.remove(aa_test)


def xfund():
    """
    Download and prepare the XFUND dataset.
    """
    print("Downloading XFUND")

    # Define paths
    XFUND = DATA / "XFUND"
    create_folder(XFUND)

    # Base URL for downloading files
    base_url = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/"

    # Languages in the dataset
    languages = ["zh", "es", "fr", "de", "pt", "ja", "it"]  # Add/remove as needed
    training_data = XFUND / "training_data"
    testing_data = XFUND / "testing_data"
    create_folder(training_data)
    create_folder(testing_data)
    # Loop over each language and download files
    for lang in languages:
        try:
            # Paths for train and test data
            lang_train_path = training_data / lang
            lang_test_path = testing_data / lang
            lang_train_json = lang_train_path / "annotations"
            lang_train_images = lang_train_path / "images"
            lang_test_json = lang_test_path / "annotations"
            lang_test_images = lang_test_path / "images"
            create_folder(lang_train_path)
            create_folder(lang_test_path)
            create_folder(lang_train_json)
            create_folder(lang_train_images)
            create_folder(lang_test_json)
            create_folder(lang_test_images)

            # Download and extract training data
            train_zip = os.path.join(XFUND, f"{lang}.train.zip")
            download_url(base_url + f"{lang}.train.zip", train_zip)
            with zipfile.ZipFile(train_zip, "r") as zip_ref:
                zip_ref.extractall(lang_train_images)
            os.remove(train_zip)

            # Download training annotations
            train_json = os.path.join(XFUND, f"{lang}.train.json")
            download_url(base_url + f"{lang}.train.json", train_json)
            shutil.move(train_json, lang_train_json)

            # Download and extract testing data
            test_zip = os.path.join(XFUND, f"{lang}.val.zip")
            download_url(base_url + f"{lang}.val.zip", test_zip)
            with zipfile.ZipFile(test_zip, "r") as zip_ref:
                zip_ref.extractall(lang_test_images)
            os.remove(test_zip)

            # Download testing annotations
            test_json = os.path.join(XFUND, f"{lang}.val.json")
            download_url(base_url + f"{lang}.val.json", test_json)
            shutil.move(test_json, lang_test_json)

            print(f"Successfully processed language: {lang}")

        except Exception as e:
            print(f"Failed to process files for language {lang}: {e}")

    print("XFUND dataset is ready.")
    return


def get_data(dataset):
    if dataset == "FUNSD":
        return funsd()
    return xfund()
