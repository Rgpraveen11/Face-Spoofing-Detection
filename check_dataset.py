from pathlib import Path
import cv2

base = Path("dataset")

for split in ["train", "validation", "test"]:
    for category in ["real", "spoof"]:
        folder = base / split / category

        images = list(folder.glob("*.jpg"))
        readable = 0

        for image_path in images:
            image = cv2.imread(str(image_path))
            if image is not None:
                readable += 1

        print(
            f"{split}/{category}: "
            f"{readable}/{len(images)} readable"
        )

print("\nDataset verification completed!")