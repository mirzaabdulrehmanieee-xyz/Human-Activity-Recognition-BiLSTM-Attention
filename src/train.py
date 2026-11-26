
import os
import copy
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader

from prepare import prepare_data
from model import HARNet


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
GRAD_CLIP = 1.0

DEVICE = torch.device("cpu")

os.makedirs("results", exist_ok=True)

print("Training Device:", DEVICE)


# ==========================================
# 2. LOAD PREPARED DATA
# ==========================================

print("\nLoading dataset...")

data = prepare_data()

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]


# ==========================================
# 3. CREATE DATASETS
# ==========================================

train_dataset = TensorDataset(
    X_train,
    y_train
)

val_dataset = TensorDataset(
    X_val,
    y_val
)


# ==========================================
# 4. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("\nDataset Information")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ==========================================
# 5. INITIALIZE MODEL
# ==========================================

model = HARNet(
    input_size=9,
    hidden_size=64,
    attention_size=64,
    num_classes=6
).to(DEVICE)


# ==========================================
# 6. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 7. TRAINING HISTORY
# ==========================================

train_losses = []
val_losses = []
val_accuracies = []

best_val_loss = float("inf")
best_epoch = 0

best_model_state = None


# ==========================================
# 8. TRAINING LOOP
# ==========================================

print("\n========== TRAINING STARTED ==========\n")

for epoch in range(EPOCHS):

    # --------------------------------------
    # TRAINING
    # --------------------------------------

    model.train()

    running_train_loss = 0.0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        logits, attention_weights = model(batch_X)

        # Calculate loss
        loss = criterion(logits, batch_y)

        # Backpropagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        # Update weights
        optimizer.step()

        running_train_loss += loss.item() * batch_X.size(0)

    epoch_train_loss = (
        running_train_loss / len(train_dataset)
    )

    # --------------------------------------
    # VALIDATION
    # --------------------------------------

    model.eval()

    running_val_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            logits, attention_weights = model(batch_X)

            loss = criterion(logits, batch_y)

            running_val_loss += loss.item() * batch_X.size(0)

            predictions = torch.argmax(
                logits,
                dim=1
            )

            correct += (
                predictions == batch_y
            ).sum().item()

            total += batch_y.size(0)

    epoch_val_loss = (
        running_val_loss / len(val_dataset)
    )

    epoch_val_accuracy = (
        100.0 * correct / total
    )

    # --------------------------------------
    # RECORD METRICS
    # --------------------------------------

    train_losses.append(epoch_train_loss)

    val_losses.append(epoch_val_loss)

    val_accuracies.append(epoch_val_accuracy)

    # --------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------

    if epoch_val_loss < best_val_loss:

        best_val_loss = epoch_val_loss

        best_epoch = epoch + 1

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_model_state,
            "results/best_harnet.pth"
        )

    # --------------------------------------
    # PRINT EPOCH RESULTS
    # --------------------------------------

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {epoch_train_loss:.4f} | "
        f"Val Loss: {epoch_val_loss:.4f} | "
        f"Val Accuracy: {epoch_val_accuracy:.2f}%"
    )


# ==========================================
# 9. LOAD BEST MODEL
# ==========================================

model.load_state_dict(best_model_state)

print("\n========== TRAINING COMPLETED ==========")

print("Best Epoch:", best_epoch)

print("Best Validation Loss:", best_val_loss)

print(
    "Best model saved at: results/best_harnet.pth"
)


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

np.savez(
    "results/training_history.npz",
    train_losses=np.array(train_losses),
    val_losses=np.array(val_losses),
    val_accuracies=np.array(val_accuracies)
)


# ==========================================
# 11. PLOT TRAINING CURVES
# ==========================================

epochs_range = range(1, EPOCHS + 1)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

# Loss graph
axes[0].plot(
    epochs_range,
    train_losses,
    label="Training Loss"
)

axes[0].plot(
    epochs_range,
    val_losses,
    label="Validation Loss"
)

axes[0].set_title("Training and Validation Loss")

axes[0].set_xlabel("Epoch")

axes[0].set_ylabel("Loss")

axes[0].legend()

axes[0].grid(True)


# Accuracy graph
axes[1].plot(
    epochs_range,
    val_accuracies,
    label="Validation Accuracy"
)

axes[1].set_title("Validation Accuracy")

axes[1].set_xlabel("Epoch")

axes[1].set_ylabel("Accuracy (%)")

axes[1].legend()

axes[1].grid(True)


plt.tight_layout()

plt.savefig(
    "results/training_curves.png",
    dpi=300
)

plt.show()

print("\nTraining curves saved successfully!")
