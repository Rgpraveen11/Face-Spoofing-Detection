import random
import shutil
from pathlib import Path

# Original NUAA dataset location
RAW = Path(r"D:\Face_Spoofing_Detection\dataset\NUAA\raw")

# Project dataset location
OUTPUT = Path(r"D:\Face_Spoofing_Detection\dataset")

random.seed(42)


def read_list(filename):
    file_path = RAW / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    return [
        line.strip().replace("\\", "/")
        for line in file_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]


# Read official training and testing lists
client_train = read_list("client_train_raw.txt")
imposter_train = read_list("imposter_train_raw.txt")
client_test = read_list("client_test_raw.txt")
imposter_test = read_list("imposter_test_raw.txt")

# Divide training subjects into training and validation groups
all_train = client_train + imposter_train

subjects = sorted({
    item.split("/")[0] for item in all_train
})

random.shuffle(subjects)

if len(subjects) < 2:
    raise ValueError("Not enough subjects for a separate validation set.")

validation_count = max(1, round(len(subjects) * 0.2))
validation_subjects = set(subjects[:validation_count])


def organize(images, source_folder, class_name, split):
    destination = OUTPUT / split / class_name
    destination.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = 0

    for item in images:
        source = RAW / source_folder / Path(item)

        if source.exists():
            target = destination / source.name
            shutil.copy2(source, target)
            copied += 1
        else:
            missing += 1

    print(
        f"{split}/{class_name}: "
        f"{copied} copied, {missing} missing"
    )


# Training and validation
for class_name, source_folder, images in [
    ("real", "ClientRaw", client_train),
    ("spoof", "ImposterRaw", imposter_train)
]:
    train_images = [
        item for item in images
        if item.split("/")[0] not in validation_subjects
    ]

    validation_images = [
        item for item in images
        if item.split("/")[0] in validation_subjects
    ]

    organize(train_images, source_folder, class_name, "train")
    organize(validation_images, source_folder, class_name, "validation")


# Official testing images
organize(client_test, "ClientRaw", "real", "test")
organize(imposter_test, "ImposterRaw", "spoof", "test")

print("\nDataset organization completed!")