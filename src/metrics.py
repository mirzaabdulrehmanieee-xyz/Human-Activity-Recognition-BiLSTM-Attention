
import torch


# ==========================================
# 1. ACCURACY
# ==========================================

def accuracy_score(y_true, y_pred):

    correct = (y_true == y_pred).sum().item()

    total = len(y_true)

    return correct / total


# ==========================================
# 2. CONFUSION MATRIX
# ==========================================

def confusion_matrix(y_true, y_pred, num_classes=6):

    matrix = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long
    )

    for true, pred in zip(y_true, y_pred):

        matrix[true.item(), pred.item()] += 1

    return matrix


# ==========================================
# 3. PER CLASS ACCURACY
# ==========================================

def per_class_accuracy(matrix):

    correct = matrix.diag().float()

    total = matrix.sum(dim=1).float()

    accuracy = correct / total.clamp(min=1)

    return accuracy


# ==========================================
# 4. TESTING
# ==========================================

if __name__ == "__main__":

    true = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])

    pred = torch.tensor([0, 1, 2, 3, 4, 4, 0, 1])

    acc = accuracy_score(true, pred)

    cm = confusion_matrix(true, pred)

    class_acc = per_class_accuracy(cm)

    print("Accuracy:", acc)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nPer Class Accuracy:")
    print(class_acc)
