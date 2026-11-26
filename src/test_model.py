
import torch
import matplotlib.pyplot as plt
import csv
import os

from torch.utils.data import TensorDataset, DataLoader

from prepare import prepare_data
from model import HARNet
from metrics import accuracy_score, confusion_matrix, per_class_accuracy


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
DEVICE = torch.device("cpu")

os.makedirs("results", exist_ok=True)

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("\nLoading test dataset...")

data = prepare_data()

X_test = data["X_test"]
y_test = data["y_test"]

test_dataset = TensorDataset(X_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test windows:", len(test_dataset))


# ==========================================
# 3. LOAD BEST MODEL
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

print("\nBest model loaded successfully!")


# ==========================================
# 4. PREDICT TEST DATA
# ==========================================

all_predictions = []
all_labels = []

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


y_pred = torch.cat(all_predictions)
y_true = torch.cat(all_labels)


# ==========================================
# 5. CALCULATE METRICS
# ==========================================

test_accuracy = accuracy_score(
    y_true,
    y_pred
)

cm = confusion_matrix(
    y_true,
    y_pred,
    num_classes=6
)

class_accuracy = per_class_accuracy(cm)


print("\n========== TEST RESULTS ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nPer Class Accuracy:")

for i, name in enumerate(ACTIVITIES):

    print(
        f"{name}: {class_accuracy[i].item() * 100:.2f}%"
    )


# ==========================================
# 6. VERIFY TEST COUNT
# ==========================================

print("\nTotal Confusion Matrix Entries:", cm.sum().item())

print("Total Test Samples:", len(y_true))


# ==========================================
# 7. SAVE CONFUSION MATRIX CSV
# ==========================================

with open(
    "results/confusion_matrix.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["True/Predicted"] + ACTIVITIES)

    for i, row in enumerate(cm.tolist()):

        writer.writerow([ACTIVITIES[i]] + row)


# ==========================================
# 8. SAVE PER CLASS ACCURACY CSV
# ==========================================

with open(
    "results/per_class_accuracy.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow(["Activity", "Accuracy"])

    for i, name in enumerate(ACTIVITIES):

        writer.writerow([
            name,
            class_accuracy[i].item() * 100
        ])


# ==========================================
# 9. SAVE TEST ACCURACY
# ==========================================

with open("results/test_summary.txt", "w") as file:

    file.write(
        f"Test Accuracy: {test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Total Test Windows: {len(y_true)}\n"
    )


# ==========================================
# 10. CONFUSION MATRIX HEATMAP
# ==========================================

plt.figure(figsize=(11, 8))

plt.imshow(
    cm.tolist(),
    cmap="Blues"
)

plt.colorbar(label="Number of Windows")

plt.xticks(
    range(6),
    ACTIVITIES,
    rotation=35,
    ha="right"
)

plt.yticks(
    range(6),
    ACTIVITIES
)

plt.xlabel("Predicted Activity")
plt.ylabel("True Activity")

plt.title("HARNet Test Confusion Matrix")

for i in range(6):

    for j in range(6):

        plt.text(
            j,
            i,
            str(cm[i, j].item()),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.show()


print("\nAll test results saved successfully!")


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("Correct Predictions:", (y_true == y_pred).sum().item())

print("Incorrect Predictions:", (y_true != y_pred).sum().item())

print("Confusion Matrix Total:", cm.sum().item())

print("\nTESTING COMPLETED SUCCESSFULLY!")
