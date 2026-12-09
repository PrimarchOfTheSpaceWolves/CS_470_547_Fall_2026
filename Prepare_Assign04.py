###############################################################################
# IMPORTS
###############################################################################

import os
import io
import csv
import shutil
import hashlib
import zipfile
import requests
from PIL import Image
from General_Assign04 import *

###############################################################################
# CONSTANTS
###############################################################################

# The PBC dataset (version 1, so the data cannot change mid-semester)
PBC_PAGE_URL = "https://data.mendeley.com/datasets/snkd93bnjr/1"
PBC_ZIP_URL = ("https://data.mendeley.com/public-files/datasets/snkd93bnjr/files/"
               + "2fc38728-2ae7-4a62-a857-032af82334c3/file_downloaded")

# Where the downloaded archive is stored (about 270-280 MB)
ZIP_PATH = os.path.join(BASE_DIR, "PBC_dataset_normal_DIB.zip")

# Keep the archive after the data is prepared?
KEEP_ZIP = False

# Fixed "seed" for choosing and splitting the images.
# Do NOT change this: everyone must end up with the SAME train/val/test split!
SPLIT_SEED = "CS470_547_A04"

# Folder in the archive --> class (for classes that use the whole folder)
FOLDER_TO_CLASS = {
    "basophil": "basophil",
    "eosinophil": "eosinophil",
    "erythroblast": "erythroblast",
    "ig": "immature_granulocyte",
    "lymphocyte": "lymphocyte",
    "monocyte": "monocyte",
}

# The neutrophil folder is split by FILENAME PREFIX (e.g., BNE_12345.jpg).
# Neutrophil images with any other prefix have no stage label and are skipped.
NEUTROPHIL_FOLDER = "neutrophil"
NEUTROPHIL_PREFIX_TO_CLASS = {
    "BNE": "band_neutrophil",
    "SNE": "segmented_neutrophil",
}

###############################################################################
# DOWNLOAD FILE (streamed, since the archive is large)
###############################################################################

def download_file(file_url, save_path):
    part_path = save_path + ".part"
    headers = {"User-Agent": "Mozilla/5.0"}

    with requests.get(file_url, stream=True, timeout=60, headers=headers) as r:
        r.raise_for_status()
        total_bytes = int(r.headers.get("content-length", 0))
        done_bytes = 0
        next_report = 0

        with open(part_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024*1024):
                f.write(chunk)
                done_bytes += len(chunk)
                if done_bytes >= next_report:
                    if total_bytes > 0:
                        print("   %4d / %4d MB" % (done_bytes // 2**20, total_bytes // 2**20))
                    else:
                        print("   %4d MB" % (done_bytes // 2**20))
                    next_report += 25 * 2**20

    os.replace(part_path, save_path)

###############################################################################
# OPEN THE ARCHIVE
# (The "Download All" button on the dataset page wraps the real archive in an
#  outer zip file; if that is what we were given, unwrap it first.)
###############################################################################

def is_image_member(member):
    parts = member.split("/")
    if "__MACOSX" in parts or parts[-1].startswith("._"):
        return False
    return parts[-1].lower().endswith((".jpg", ".jpeg"))

def open_archive(zip_path):
    archive = zipfile.ZipFile(zip_path)
    members = archive.namelist()

    has_images = any(is_image_member(m) for m in members)
    inner_zips = [m for m in members
                  if m.lower().endswith(".zip") and "__MACOSX" not in m]

    if not has_images and len(inner_zips) > 0:
        inner_path = zip_path + ".inner"
        print("Unwrapping inner archive:", inner_zips[0])
        with archive.open(inner_zips[0]) as src, open(inner_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        archive.close()
        return zipfile.ZipFile(inner_path), inner_path

    return archive, None

###############################################################################
# FIGURE OUT WHICH CLASS (IF ANY) AN IMAGE IN THE ARCHIVE BELONGS TO
###############################################################################

def get_member_class(member):
    parts = member.split("/")
    if len(parts) < 2:
        return None

    folder = parts[-2].lower()
    prefix = parts[-1].split("_")[0].upper()

    if folder in FOLDER_TO_CLASS:
        return FOLDER_TO_CLASS[folder]
    if folder == NEUTROPHIL_FOLDER and prefix in NEUTROPHIL_PREFIX_TO_CLASS:
        return NEUTROPHIL_PREFIX_TO_CLASS[prefix]

    return None

###############################################################################
# DETERMINISTIC "SHUFFLE" ORDER
# (Sorting by a hash of the filename gives the same pseudo-random order on
#  every computer and every version of Python.)
###############################################################################

def get_order_key(member):
    filename = member.split("/")[-1]
    return hashlib.sha1((SPLIT_SEED + filename).encode("utf-8")).hexdigest()

###############################################################################
# READ ONE IMAGE FROM THE ARCHIVE (returns None if it cannot be decoded)
###############################################################################

def read_valid_image_bytes(archive, member):
    try:
        image_bytes = archive.read(member)
        Image.open(io.BytesIO(image_bytes)).verify()
        return image_bytes
    except Exception:
        return None

###############################################################################
# MAIN
###############################################################################

def main():
    print("***********************************************************")
    print("Images provided by the PBC dataset (CC BY 4.0):")
    print("     Acevedo, Merino, Alferez, Molina, Boldu, and Rodellar (2020),")
    print("     \"A dataset for microscopic peripheral blood cell images for")
    print("     development of automatic recognition systems\",")
    print("     Mendeley Data, V1, doi: 10.17632/snkd93bnjr.1")
    print("     " + PBC_PAGE_URL)
    print("This dataset is intended for research and educational purposes only.")
    print("***********************************************************")

    # Already done?
    if is_data_ready():
        print("Data already prepared in:", DATA_DIR)
        print("Nothing to do!")
        return

    # Using an external data directory? Make sure we really want to overwrite it.
    if "ASSIGN04_DATA_DIR" in os.environ and os.path.exists(DATA_DIR):
        check_overwrite = input("ASSIGN04_DATA_DIR is set; this will DELETE and re-create: "
                                + DATA_DIR + "\nContinue? (y/n) ")
        if check_overwrite != "y":
            print("Exiting...")
            exit(1)

    os.makedirs(BASE_DIR, exist_ok=True)

    # Download the archive (unless we already have it)
    if os.path.exists(ZIP_PATH):
        print("Using existing archive:", ZIP_PATH)
    else:
        print("Downloading archive (about 270-280 MB) to:", ZIP_PATH)
        try:
            download_file(PBC_ZIP_URL, ZIP_PATH)
        except Exception as e:
            print("ERROR: Download failed:", e)
            print("You can download it by hand instead:")
            print("  1. Go to: " + PBC_PAGE_URL)
            print("  2. Click \"Download All\"")
            print("  3. Save the zip file as: " + ZIP_PATH)
            print("  4. Run this script again")
            exit(1)

    if not zipfile.is_zipfile(ZIP_PATH):
        print("ERROR: This is not a valid zip file:", ZIP_PATH)
        print("Delete it and run this script again (or download it by hand from "
              + PBC_PAGE_URL + ").")
        exit(1)

    archive, inner_path = open_archive(ZIP_PATH)

    # Group the images in the archive by class
    members_per_class = {class_name: [] for class_name in CLASS_NAMES}
    neutrophil_prefixes = {}
    skipped_cnt = 0

    for member in archive.namelist():
        if not is_image_member(member):
            continue

        parts = member.split("/")
        if len(parts) >= 2 and parts[-2].lower() == NEUTROPHIL_FOLDER:
            prefix = parts[-1].split("_")[0].upper()
            neutrophil_prefixes[prefix] = neutrophil_prefixes.get(prefix, 0) + 1

        class_name = get_member_class(member)
        if class_name is None:
            skipped_cnt += 1
        else:
            members_per_class[class_name].append(member)

    needed_cnt = sum(SPLIT_COUNTS.values())

    print("Images found in archive:")
    for class_name in CLASS_NAMES:
        print("   %-22s %5d (need %d)" % (class_name, len(members_per_class[class_name]), needed_cnt))
    print("   %-22s %5d" % ("(not used)", skipped_cnt))
    print("Filename prefixes in the neutrophil folder:", neutrophil_prefixes)

    # Re-create the data directory
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR)

    # Choose, split, and save the images for each class
    csv_rows = []
    used_filenames = set()

    for class_name in CLASS_NAMES:
        print("*", class_name)
        candidates = sorted(members_per_class[class_name], key=get_order_key)
        candidate_index = 0

        for split in SPLIT_COUNTS:
            split_dir = os.path.join(DATA_DIR, split, class_name)
            os.makedirs(split_dir)

            saved_cnt = 0
            while saved_cnt < SPLIT_COUNTS[split]:
                if candidate_index >= len(candidates):
                    print("ERROR: Not enough usable images for class:", class_name)
                    print("(Is this the right archive? See the counts printed above.)")
                    archive.close()
                    shutil.rmtree(DATA_DIR)
                    exit(1)

                member = candidates[candidate_index]
                candidate_index += 1
                filename = member.split("/")[-1]

                # Skip duplicate filenames and images that cannot be decoded
                if filename in used_filenames:
                    continue
                image_bytes = read_valid_image_bytes(archive, member)
                if image_bytes is None:
                    print("   (skipping unreadable image: " + filename + ")")
                    continue

                with open(os.path.join(split_dir, filename), "wb") as f:
                    f.write(image_bytes)

                used_filenames.add(filename)
                csv_rows.append([filename, class_name, split])
                saved_cnt += 1

    archive.close()

    # Save the list of images (for reference)
    with open(DATA_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class", "split"])
        writer.writerows(csv_rows)

    # Clean up
    if inner_path is not None:
        os.remove(inner_path)
    if not KEEP_ZIP:
        os.remove(ZIP_PATH)
        print("Removed archive:", ZIP_PATH)

    if not is_data_ready():
        print("ERROR: Something went wrong; the data is incomplete in:", DATA_DIR)
        exit(1)

    print("Done! Data prepared in:", DATA_DIR)
    for split in SPLIT_COUNTS:
        print("   %-6s %5d images (%d per class)"
              % (split, SPLIT_COUNTS[split] * len(CLASS_NAMES), SPLIT_COUNTS[split]))

if __name__ == "__main__":
    main()
