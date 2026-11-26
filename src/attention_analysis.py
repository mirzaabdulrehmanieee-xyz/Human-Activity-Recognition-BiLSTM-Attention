
import torch
import matplotlib.pyplot as plt
import csv
import os

from torch.utils.data import TensorDataset, DataLoader

from prepare import prepare_data
from model import HARNet


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")
BATCH_SIZE = 64
FS = 50

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

os.makedirs("results/attention", exist_ok=True)


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("\nLoading test data...")

data = prepare_data()

X_test = data["X_test"]
y_test = data["y_test"]

test_dataset = TensorDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test samples:", len(test_dataset))


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = HARNet(
    input_size=9,
    hidden_size=64,
    attention_size=64,
    num_classes=6
).to(DEVICE)

model.load_state_dict(
    torch.load(
        "results/best_harnet.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Best HARNet model loaded!")


# ==========================================
# 4. EXTRACT PREDICTIONS AND ATTENTION
# ==========================================

all_predictions = []
all_labels = []
all_attention = []

with torch.no_grad():

    for batch_X, batch_y in test_loader:

        batch_X = batch_X.to(DEVICE)

        logits, attention = model(batch_X)

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.append(predictions.cpu())
        all_labels.append(batch_y.cpu())
        all_attention.append(attention.cpu())


y_pred = torch.cat(all_predictions)
y_true = torch.cat(all_labels)

attention_all = torch.cat(all_attention, dim=0)


print("\nAttention extraction completed!")

print("Predictions:", y_pred.shape)
print("Labels:", y_true.shape)
print("Attention:", attention_all.shape)


# ==========================================
# 5. SELECT CORRECTLY CLASSIFIED WINDOWS
# ==========================================

print("\nSelecting correctly classified windows...")

correct_indices = {}

for class_id, activity in enumerate(ACTIVITIES):

    correct_mask = (
        (y_true == class_id) &
        (y_pred == class_id)
    )

    indices = torch.where(correct_mask)[0]

    if len(indices) == 0:

        print("No correct window found:", activity)
        continue

    selected_index = indices[0].item()

    correct_indices[class_id] = selected_index

    print(
        activity,
        "Selected test window:",
        selected_index
    )


# ==========================================
# 6. TIME AXIS
# ==========================================

time = [i / FS for i in range(128)]


# ==========================================
# 7. PLOT ONE WINDOW PER ACTIVITY
# ==========================================

print("\nGenerating individual attention plots...")

for class_id, activity in enumerate(ACTIVITIES):

    if class_id not in correct_indices:
        continue

    idx = correct_indices[class_id]

    signal = X_test[idx]
    alpha = attention_all[idx]

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 7),
        sharex=True
    )

    # Body acceleration signals
    axes[0].plot(
        time,
        signal[:, 0].tolist(),
        label="Body Acc X"
    )

    axes[0].plot(
        time,
        signal[:, 1].tolist(),
        label="Body Acc Y"
    )

    axes[0].plot(
        time,
        signal[:, 2].tolist(),
        label="Body Acc Z"
    )

    axes[0].set_title(
        activity + " - Body Acceleration"
    )

    axes[0].set_ylabel("Acceleration (g)")
    axes[0].legend()
    axes[0].grid(True)

    # Attention weights
    axes[1].plot(
        time,
        alpha.tolist(),
        label="Attention Weight"
    )

    axes[1].set_title("Temporal Attention")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Attention Weight")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()

    filename = (
        "results/attention/"
        + activity.lower()
        + "_attention.png"
    )

    plt.savefig(
        filename,
        dpi=300
    )

    plt.close()

    print("Saved:", filename)


# ==========================================
# 8. AVERAGE ATTENTION PER ACTIVITY
# ==========================================

print("\nCalculating average attention...")

average_attention = {}
mean_max_attention = {}

fig, ax = plt.subplots(figsize=(12, 6))

for class_id, activity in enumerate(ACTIVITIES):

    mask = (y_true == class_id)

    class_attention = attention_all[mask]

    # Average over all test windows of activity
    avg_attention = class_attention.mean(dim=0)

    average_attention[class_id] = avg_attention

    # Mean of maximum attention
    maximum_per_window = class_attention.max(dim=1).values

    mean_max = maximum_per_window.mean().item()

    mean_max_attention[class_id] = mean_max

    # Plot average curve
    ax.plot(
        time,
        avg_attention.tolist(),
        label=activity
    )

    print(
        f"{activity}: Mean max attention = {mean_max:.6f}"
    )


ax.set_title("Average Attention per Activity")

ax.set_xlabel("Time (seconds)")

ax.set_ylabel("Average Attention Weight")

ax.legend()

ax.grid(True)

plt.tight_layout()

plt.savefig(
    "results/attention/average_attention.png",
    dpi=300
)

plt.show()

print("\nAverage attention graph saved!")


# ==========================================
# 9. SAVE MEAN MAX ATTENTION CSV
# ==========================================

with open(
    "results/attention/mean_max_attention.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Activity",
        "Mean Maximum Attention"
    ])

    for class_id, activity in enumerate(ACTIVITIES):

        writer.writerow([
            activity,
            mean_max_attention[class_id]
        ])


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n========== ATTENTION ANALYSIS COMPLETE ==========")

print("Correctly classified windows:", len(correct_indices))

print("Total test windows:", len(y_true))

print("\nMean Maximum Attention:")

for class_id, activity in enumerate(ACTIVITIES):

    print(
        activity,
        ":",
        round(mean_max_attention[class_id], 6)
    )

print("\nAll attention results saved successfully!")
