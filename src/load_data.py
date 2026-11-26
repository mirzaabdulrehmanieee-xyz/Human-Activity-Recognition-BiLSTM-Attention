
from pathlib import Path
import numpy as np

# Nine raw sensor channels
CHANNELS = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z"
]


def find_root(data_dir):
    """Find the folder containing train and test."""

    data_dir = Path(data_dir)

    for folder in [data_dir] + list(data_dir.rglob("*")):
        if (
            folder.is_dir()
            and (folder / "train" / "Inertial Signals").is_dir()
            and (folder / "test" / "Inertial Signals").is_dir()
        ):
            return folder

    raise FileNotFoundError(
        "Dataset root not found. Check data folder structure."
    )


def load_raw(data_dir="data"):

    root = find_root(data_dir)

    output = {}

    for split in ["train", "test"]:

        signal_folder = root / split / "Inertial Signals"

        X = np.stack(
            [
                np.loadtxt(
                    signal_folder / f"{channel}_{split}.txt",
                    dtype=np.float32
                )
                for channel in CHANNELS
            ],
            axis=-1
        )

        y = np.loadtxt(
            root / split / f"y_{split}.txt",
            dtype=int
        )

        subject = np.loadtxt(
            root / split / f"subject_{split}.txt",
            dtype=int
        )

        output[split] = {
            "X": X,
            "y": y,
            "subject": subject
        }

    names = [
        line.split()[1]
        for line in (root / "activity_labels.txt").read_text().splitlines()
        if line.strip()
    ]

    output["activity_names"] = names

    return output


if __name__ == "__main__":

    raw = load_raw()

    for split in ["train", "test"]:

        data = raw[split]

        print(f"\n{split.upper()} DATA")
        print("X shape:", data["X"].shape)
        print("y shape:", data["y"].shape)
        print("Subjects:", sorted(set(data["subject"].tolist())))
        print("Subject shape:", data["subject"].shape)
    print("\nActivities:", raw["activity_names"])
