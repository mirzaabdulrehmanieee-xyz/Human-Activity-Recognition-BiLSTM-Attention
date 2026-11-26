
import numpy as np
import torch

from src.load_data import load_raw, CHANNELS


# Validation volunteers specified in assignment
VAL_SUBJECTS = [3, 15, 25, 30]


def prepare_data():

    # Load raw dataset
    raw = load_raw("data")

    train_data = raw["train"]
    test_data = raw["test"]

    X_train_all = train_data["X"]
    y_train_all = train_data["y"]
    subjects = train_data["subject"]

    X_test = test_data["X"]
    y_test = test_data["y"]

    # Convert labels from 1-6 to 0-5
    y_train_all = y_train_all - 1
    y_test = y_test - 1

    # Split training data by subjects
    is_val = np.isin(subjects, VAL_SUBJECTS)

    X_train = X_train_all[~is_val]
    y_train = y_train_all[~is_val]

    X_val = X_train_all[is_val]
    y_val = y_train_all[is_val]

    # Calculate mean and standard deviation
    # Only from training windows
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1))

    std[std == 0] = 1.0

    # Standardize all datasets using training statistics
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    # Convert to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_val = torch.tensor(y_val, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    # Print results
    print("\nDATA PREPARATION COMPLETE")

    print("\nDataset Shapes:")
    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Testing:", X_test.shape, y_test.shape)

    print("\nVolunteer IDs:")
    print("Training:", sorted(set(subjects[~is_val].tolist())))
    print("Validation:", sorted(set(subjects[is_val].tolist())))
    print("Testing:", sorted(set(test_data["subject"].tolist())))

    print("\nActivity Counts (original training data):")

    for i, name in enumerate(raw["activity_names"]):
        count = np.sum(y_train_all == i)
        print(f"{name}: {count}")

    print("\nTraining Channel Mean:")
    print(mean)

    print("\nTraining Channel Standard Deviation:")
    print(std)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "mean": mean,
        "std": std,
        "activity_names": raw["activity_names"],
        "channels": CHANNELS
    }


if __name__ == "__main__":
    data = prepare_data()
