
import os
import numpy as np
import matplotlib.pyplot as plt

from load_data import load_raw, CHANNELS

FS = 50


def plot_one_per_activity(split, names,
                          out_path="results/example_windows.png"):

    t = np.arange(128) / FS

    fig, axes = plt.subplots(
        2, 6,
        figsize=(22, 7),
        sharex=True
    )

    for k, name in enumerate(names):

        # Find first window of this activity
        i = int(np.flatnonzero(split["y"] == k + 1)[0])

        # Body acceleration signals
        for c in range(3):
            axes[0, k].plot(
                t,
                split["X"][i, :, c],
                label=CHANNELS[c]
            )

        # Gyroscope signals
        for c in range(3):
            axes[1, k].plot(
                t,
                split["X"][i, :, 3 + c],
                label=CHANNELS[3 + c]
            )

        axes[0, k].set_title(name, fontsize=9)
        axes[1, k].set_xlabel("Time (seconds)")

    axes[0, 0].set_ylabel("Body Acceleration (g)")
    axes[1, 0].set_ylabel("Gyroscope (rad/s)")

    axes[0, 0].legend(fontsize=6)
    axes[1, 0].legend(fontsize=6)

    fig.suptitle("Human Activity Recognition - Sensor Signals")

    fig.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig.savefig(out_path, dpi=150)

    plt.show()

    print("Figure saved:", out_path)


if __name__ == "__main__":

    raw = load_raw()

    plot_one_per_activity(
        raw["train"],
        raw["activity_names"]
    )

