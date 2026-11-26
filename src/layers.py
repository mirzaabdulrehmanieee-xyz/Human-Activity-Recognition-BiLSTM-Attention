
import torch
import torch.nn as nn
import math


# ==========================================
# 1. RNN CELL
# ==========================================

class RNNCell(nn.Module):

    def __init__(self, input_size=9, hidden_size=64):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W = nn.Parameter(torch.empty(hidden_size, input_size))
        self.U = nn.Parameter(torch.empty(hidden_size, hidden_size))
        self.b = nn.Parameter(torch.empty(hidden_size))

        bound = 1 / math.sqrt(hidden_size)

        nn.init.uniform_(self.W, -bound, bound)
        nn.init.uniform_(self.U, -bound, bound)
        nn.init.uniform_(self.b, -bound, bound)

    def forward(self, x, h_prev):

        return torch.tanh(
            x @ self.W.T +
            h_prev @ self.U.T +
            self.b
        )


# ==========================================
# 2. LSTM CELL
# ==========================================

class LSTMCell(nn.Module):

    def __init__(self, input_size=9, hidden_size=64):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W = nn.Parameter(torch.empty(4 * hidden_size, input_size))
        self.U = nn.Parameter(torch.empty(4 * hidden_size, hidden_size))
        self.b = nn.Parameter(torch.empty(4 * hidden_size))

        bound = 1 / math.sqrt(hidden_size)

        nn.init.uniform_(self.W, -bound, bound)
        nn.init.uniform_(self.U, -bound, bound)
        nn.init.uniform_(self.b, -bound, bound)

    def forward(self, x, h_prev, c_prev):

        gates = (
            x @ self.W.T +
            h_prev @ self.U.T +
            self.b
        )

        i, f, g, o = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)

        c = f * c_prev + i * g
        h = o * torch.tanh(c)

        return h, c


# ==========================================
# 3. LSTM LAYER
# ==========================================

class LSTM(nn.Module):

    def __init__(self, input_size=9, hidden_size=64):
        super().__init__()

        self.hidden_size = hidden_size
        self.cell = LSTMCell(input_size, hidden_size)

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        h = torch.zeros(
            batch_size, self.hidden_size,
            device=x.device, dtype=x.dtype
        )

        c = torch.zeros(
            batch_size, self.hidden_size,
            device=x.device, dtype=x.dtype
        )

        outputs = []

        for t in range(seq_length):

            h, c = self.cell(x[:, t, :], h, c)

            outputs.append(h)

        return torch.stack(outputs, dim=1)


# ==========================================
# 4. BIDIRECTIONAL LSTM
# ==========================================

class BiLSTM(nn.Module):

    def __init__(self, input_size=9, hidden_size=64):
        super().__init__()

        self.forward_lstm = LSTM(input_size, hidden_size)
        self.backward_lstm = LSTM(input_size, hidden_size)

    def forward(self, x):

        forward_output = self.forward_lstm(x)

        reversed_x = torch.flip(x, dims=[1])

        backward_output = self.backward_lstm(reversed_x)

        backward_output = torch.flip(
            backward_output, dims=[1]
        )

        return torch.cat(
            [forward_output, backward_output],
            dim=2
        )


# ==========================================
# 5. ATTENTION MECHANISM
# ==========================================

class Attention(nn.Module):

    def __init__(self, hidden_size=128, attention_size=64):
        super().__init__()

        self.Wa = nn.Parameter(
            torch.empty(attention_size, hidden_size)
        )

        self.ba = nn.Parameter(
            torch.empty(attention_size)
        )

        self.v = nn.Parameter(
            torch.empty(attention_size)
        )

        bound = 1 / math.sqrt(attention_size)

        nn.init.uniform_(self.Wa, -bound, bound)
        nn.init.uniform_(self.ba, -bound, bound)
        nn.init.uniform_(self.v, -bound, bound)

    def forward(self, h):

        # h shape: (B, T, 128)

        # Calculate attention scores
        scores = torch.tanh(
            h @ self.Wa.T + self.ba
        )

        scores = scores @ self.v

        # Normalize attention scores
        alpha = torch.softmax(scores, dim=1)

        # Weighted context vector
        context = torch.sum(
            alpha.unsqueeze(-1) * h,
            dim=1
        )

        return context, alpha


# ==========================================
# 6. TESTING ALL COMPONENTS
# ==========================================

if __name__ == "__main__":

    batch_size = 64
    input_size = 9
    hidden_size = 64
    seq_length = 128

    x = torch.randn(batch_size, seq_length, input_size)

    print("\n========== RNN CELL TEST ==========")

    rnn = RNNCell(input_size, hidden_size)
    h = rnn(x[:, 0, :], torch.zeros(batch_size, hidden_size))

    print("RNN output:", h.shape)
    print("RNN parameters:", sum(p.numel() for p in rnn.parameters()))

    print("\n========== LSTM CELL TEST ==========")

    lstm_cell = LSTMCell(input_size, hidden_size)

    h, c = lstm_cell(
        x[:, 0, :],
        torch.zeros(batch_size, hidden_size),
        torch.zeros(batch_size, hidden_size)
    )

    print("LSTM hidden:", h.shape)
    print("LSTM cell:", c.shape)

    print("\n========== LSTM LAYER TEST ==========")

    lstm = LSTM(input_size, hidden_size)
    lstm_output = lstm(x)

    print("LSTM output:", lstm_output.shape)

    print("\n========== BiLSTM TEST ==========")

    bilstm = BiLSTM(input_size, hidden_size)
    bilstm_output = bilstm(x)

    print("BiLSTM output:", bilstm_output.shape)
    print("BiLSTM parameters:", sum(p.numel() for p in bilstm.parameters()))

    print("\n========== ATTENTION TEST ==========")

    attention = Attention(hidden_size=128, attention_size=64)

    context, alpha = attention(bilstm_output)

    print("BiLSTM input:", bilstm_output.shape)
    print("Context vector:", context.shape)
    print("Attention weights:", alpha.shape)

    print("Attention sum:", alpha.sum(dim=1))
    print("Minimum attention:", alpha.min().item())

    print(
        "Attention parameters:",
        sum(p.numel() for p in attention.parameters())
    )

    print("\nALL TESTS COMPLETED SUCCESSFULLY!")
