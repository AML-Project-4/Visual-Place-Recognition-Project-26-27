"""Download and extract the project datasets into ./data (run from the repo root)."""

import os
import shutil

import gdown

URLS = {
    "tokyo_xs": "https://drive.google.com/file/d/16FCz-rh6ywLfFmGD_VtiSLo-Vet8DzlY/view?usp=sharing",
    "sf_xs": "https://drive.google.com/file/d/1-S482w3L0fDYPxBTfxCNroUN6ySOgZ2Q/view?usp=sharing",
    "gsv_xs": "https://drive.google.com/file/d/1eByA2OAavRhnNtKGNTGGLZ9CUFTqCB1L/view?usp=sharing",
    "svox": "https://drive.google.com/file/d/1v7BB23Zh_jPk0gJH4p-cBoWeRKPdUJsO/view?usp=sharing"
}


def main():
    os.makedirs("data", exist_ok=True)
    for dataset_name, url in URLS.items():
        print(f"Downloading {dataset_name}")
        zip_filepath = f"data/{dataset_name}.zip"
        gdown.download(url, zip_filepath, fuzzy=True)
        shutil.unpack_archive(zip_filepath, extract_dir="data")
        os.remove(zip_filepath)


if __name__ == "__main__":
    main()
