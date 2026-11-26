
import torch
import torch.nn as nn

from src.layers import BiLSTM, Attention


# ==========================================
# HARNet MODEL
# ==========================================

class HARNet(nn.Module):

    def __init__(
        self,
        input_size=9,
        hidden_size=64,
        attention_size=64,
        num_classes=6
    ):

        super().__init__()

        # Bidirectional LSTM
        self.bilstm = BiLSTM(
            input_size=input_size,
            hidden_size=hidden_size
        )

        # Attention mechanism
        self.attention = Attention(
            hidden_size=hidden_size * 2,
            attention_size=attention_size
        )

        # Final classification layer
        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x):

        # Step 1: BiLSTM
        sequence_output = self.bilstm(x)

        # Step 2: Attention
        context, attention_weights = self.attention(
            sequence_output
        )

        # Step 3: Classification
        logits = self.classifier(context)

        return logits, attention_weights


# ==========================================
# HARNet TESTING
# ==========================================

if __name__ == "__main__":

    batch_size = 64
    seq_length = 128
    input_size = 9

    # Create HARNet
    model = HARNet()

    # Dummy sensor input
    x = torch.randn(
        batch_size,
        seq_length,
        input_size
    )

    # Forward pass
    logits, attention_weights = model(x)

    # Count parameters
    total_parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\n========== HARNET TEST ==========")

    print("Input shape:", x.shape)

    print("Logits shape:", logits.shape)

    print("Attention weights shape:",
          attention_weights.shape)

    print("Total trainable parameters:",
          total_parameters)

    print("\n========== PARAMETER VERIFICATION ==========")

    print("BiLSTM parameters:",
          sum(p.numel() for p in model.bilstm.parameters()))

    print("Attention parameters:",
          sum(p.numel() for p in model.attention.parameters()))

    print("Classifier parameters:",
          sum(p.numel() for p in model.classifier.parameters()))

    print("\nHARNet implementation completed!")
