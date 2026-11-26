
import sys
from pathlib import Path

import streamlit as st
import torch
import pandas as pd
import matplotlib.pyplot as plt

# =====================================================
# PROJECT CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.model import HARNet
from src.prepare import prepare_data


MODEL_PATH = ROOT_DIR / "results" / "best_harnet.pth"

ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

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

DEVICE = torch.device("cpu")


# =====================================================
# LOAD DATASET
# =====================================================

@st.cache_resource
def get_data():

    return prepare_data()


# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    model = HARNet(
        input_size=9,
        hidden_size=64,
        attention_size=64,
        num_classes=6
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    return model


# =====================================================
# CONVERT INPUT TO TENSOR
# =====================================================

def make_tensor(window):

    if isinstance(window, torch.Tensor):

        return window.detach().cpu().float()

    return torch.tensor(
        window,
        dtype=torch.float32
    )


# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_activity(model, window):

    window = make_tensor(window)

    if tuple(window.shape) != (128, 9):

        raise ValueError(
            f"Expected input shape (128, 9), "
            f"but received {tuple(window.shape)}"
        )

    input_tensor = window.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        logits, attention = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

    return (
        predicted_class,
        probabilities.cpu().tolist(),
        attention.squeeze(0).cpu().tolist()
    )


# =====================================================
# SENSOR SIGNAL VISUALIZATION
# =====================================================

def plot_signals(window):

    window = make_tensor(window)

    # Convert tensor into a normal Python list
    values = window.tolist()

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(13, 8),
        sharex=True
    )

    axes = axes.flatten()

    for i in range(9):

        # Extract one channel using normal list indexing
        channel_values = [
            row[i] for row in values
        ]

        axes[i].plot(
            range(128),
            channel_values,
            linewidth=1
        )

        axes[i].set_title(CHANNELS[i])
        axes[i].set_xlabel("Time Step")
        axes[i].set_ylabel("Signal Value")
        axes[i].grid(alpha=0.3)

    fig.tight_layout()

    return fig


# =====================================================
# CLASS PROBABILITY VISUALIZATION
# =====================================================

def plot_probabilities(probabilities):

    fig, ax = plt.subplots(figsize=(10, 4))

    probability_percent = [
        value * 100 for value in probabilities
    ]

    bars = ax.bar(
        ACTIVITIES,
        probability_percent
    )

    ax.set_title("Activity Classification Probabilities")
    ax.set_ylabel("Probability (%)")
    ax.set_xlabel("Activity")
    ax.set_ylim(0, 105)

    ax.tick_params(
        axis="x",
        rotation=25
    )

    for bar, value in zip(bars, probability_percent):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.1f}%",
            ha="center"
        )

    fig.tight_layout()

    return fig


# =====================================================
# ATTENTION VISUALIZATION
# =====================================================

def plot_attention(attention):

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        range(128),
        attention,
        linewidth=1.5
    )

    ax.fill_between(
        range(128),
        attention,
        alpha=0.2
    )

    ax.set_title("Temporal Attention Weights")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Attention Weight")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


# =====================================================
# STREAMLIT FRONTEND
# =====================================================

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide"
)

st.title("Human Activity Recognition System")

st.markdown(
    """
    ### BiLSTM with Temporal Attention

    This application recognizes six human activities using
    the trained HARNet deep learning model.
    """
)

st.markdown("---")


# =====================================================
# LOAD MODEL AND DATA
# =====================================================

try:

    with st.spinner("Loading trained model and dataset..."):

        data = get_data()
        model = load_model()

    X_TEST = data["X_test"]
    Y_TEST = data["y_test"]

    st.success(
        "Trained model and test dataset loaded successfully!"
    )

except Exception as error:

    st.error(f"Loading Error: {error}")
    st.stop()


# =====================================================
# INPUT SELECTION
# =====================================================

st.subheader("Select Input Method")

input_option = st.radio(
    "Choose your input:",
    [
        "Select Test Window",
        "Upload CSV File"
    ],
    horizontal=True
)

window = None
actual_label = None


# =====================================================
# OPTION 1: SELECT TEST WINDOW
# =====================================================

if input_option == "Select Test Window":

    selected_index = st.number_input(
        "Select Test Window Index",
        min_value=0,
        max_value=len(X_TEST) - 1,
        value=0,
        step=1
    )

    selected_index = int(selected_index)

    window = X_TEST[selected_index]

    actual_label = int(
        Y_TEST[selected_index].item()
    )


# =====================================================
# OPTION 2: UPLOAD CSV
# =====================================================

else:

    st.info(
        """
        Upload a CSV file containing exactly 128 rows and 9 columns.

        Required channel order:

        body_acc_x, body_acc_y, body_acc_z,
        body_gyro_x, body_gyro_y, body_gyro_z,
        total_acc_x, total_acc_y, total_acc_z.

        Values must already be standardized using the
        training dataset's mean and standard deviation.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Sensor Data CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(
                uploaded_file,
                header=None
            )

            # Handle CSV files containing a header row
            if uploaded_df.shape == (129, 9):

                uploaded_df = pd.read_csv(
                    uploaded_file,
                    header=0
                )

            uploaded_df = uploaded_df.apply(
                pd.to_numeric,
                errors="raise"
            )

            if uploaded_df.shape != (128, 9):

                st.error(
                    f"Invalid CSV dimensions: {uploaded_df.shape}. "
                    "Expected 128 rows and 9 columns."
                )

            else:

                window = torch.tensor(
                    uploaded_df.values.tolist(),
                    dtype=torch.float32
                )

                st.success(
                    "CSV uploaded successfully!"
                )

        except Exception as error:

            st.error(
                f"CSV Processing Error: {error}"
            )


# =====================================================
# DISPLAY SENSOR SIGNALS AND PREDICTION
# =====================================================

if window is not None:

    st.markdown("---")

    st.subheader("Sensor Signal Visualization")

    signal_fig = plot_signals(window)

    st.pyplot(
        signal_fig,
        use_container_width=True
    )

    plt.close(signal_fig)

    # ---------------------------------------------
    # Prediction
    # ---------------------------------------------

    try:

        predicted_class, probabilities, attention = predict_activity(
            model,
            window
        )

        st.markdown("---")

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Predicted Activity",
                ACTIVITIES[predicted_class]
            )

        with col2:

            st.metric(
                "Prediction Confidence",
                f"{probabilities[predicted_class] * 100:.2f}%"
            )

        # Actual label for test dataset
        if actual_label is not None:

            st.write(
                f"**Actual Activity:** {ACTIVITIES[actual_label]}"
            )

            if predicted_class == actual_label:

                st.success(
                    "Correct Prediction!"
                )

            else:

                st.warning(
                    "Incorrect Prediction"
                )

        # -----------------------------------------
        # Probability chart
        # -----------------------------------------

        st.markdown("---")

        st.subheader("Activity Class Probabilities")

        probability_fig = plot_probabilities(
            probabilities
        )

        st.pyplot(
            probability_fig,
            use_container_width=True
        )

        plt.close(probability_fig)

        # -----------------------------------------
        # Attention chart
        # -----------------------------------------

        st.markdown("---")

        st.subheader("Attention Weight Visualization")

        attention_fig = plot_attention(
            attention
        )

        st.pyplot(
            attention_fig,
            use_container_width=True
        )

        plt.close(attention_fig)

        st.success(
            "Activity recognition completed successfully!"
        )

    except Exception as error:

        st.error(
            f"Prediction Error: {error}"
        )


# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "HARNet | BiLSTM + Temporal Attention | UCI HAR Dataset"
)
