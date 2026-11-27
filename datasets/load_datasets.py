import os
import shutil

import argparse

DATASETS = ["tokyo_xs", "sf_xs", "gsv_xs", "svox"]


def load_dataset(drive_path):
    # Extract into ./data, relative to where the script is run from
    local_data_dir = "data"
    os.makedirs(local_data_dir, exist_ok=True)

    for name in DATASETS:
        drive_zip_path = os.path.join(drive_path, f"{name}.zip")
        local_zip_path = os.path.join("/tmp", f"{name}.zip")

        # Copy the zip to local disk first: reading it sequentially once is much
        # faster than letting the extractor seek around inside the Drive mount
        print(f"[{name}] Copying zip from Drive...")
        shutil.copy(drive_zip_path, local_zip_path)

        print(f"[{name}] Unpacking to {local_data_dir}/ ...")
        shutil.unpack_archive(local_zip_path, extract_dir=local_data_dir)
        os.remove(local_zip_path)

    print(f"Done! Datasets are ready in {os.path.abspath(local_data_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog='Load Dataset Script',
        description='Load the datasets from Google Drive to local storage'
    )
    parser.add_argument('--drive_path', type=str, default='/content/drive/MyDrive/Polito/VPR-AML2026/datasets',
                        help='Path to the Google Drive folder where the dataset zips are stored')
    args = parser.parse_args()
    load_dataset(args.drive_path)
