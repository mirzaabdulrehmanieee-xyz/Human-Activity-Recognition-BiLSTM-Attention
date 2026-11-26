
# Task 6 – HARNet Analysis

## 6.1 Why is the validation set chosen by person rather than by picking random windows?

The validation set is selected by person rather than randomly selecting windows because neighbouring windows overlap by 50%. Random splitting may place highly similar windows from the same volunteer in both training and validation sets.

This can cause data leakage and produce overly optimistic validation accuracy. Splitting by person ensures that the model is evaluated on volunteers it has not seen during training.

## 6.2 Which two activities are confused most often?

SITTING and STANDING are the two activities that are confused most frequently.

According to our test confusion matrix:

- SITTING predicted as STANDING: 61 windows.
- STANDING predicted as SITTING: 99 windows.
- Total confusion between these activities: 160 windows.

These activities are difficult to distinguish because both involve relatively limited body movement. A smartphone worn at the waist may record similar acceleration and gyroscope patterns during sitting and standing.

## 6.3 Why is LAYING recognized almost perfectly?

LAYING achieved 100% classification accuracy in our test results.

The total acceleration signals contain information about the phone's orientation relative to gravity. When a person is lying down, the phone's orientation and corresponding acceleration patterns differ from those observed during sitting and standing.

These gravity-related signals help the model identify the LAYING activity more easily.

## 6.4 Is attention more peaked for moving or still activities?

Attention is significantly more peaked for moving activities than for still activities.

The mean maximum attention values are:

| Activity | Mean Maximum Attention |
|---|---:|
| WALKING | 0.228907 |
| WALKING_UPSTAIRS | 0.197192 |
| WALKING_DOWNSTAIRS | 0.252234 |
| SITTING | 0.015239 |
| STANDING | 0.023014 |
| LAYING | 0.009716 |

Moving activities have considerably higher maximum attention values. This indicates that the model focuses more strongly on particular time steps where changes in acceleration and body movement provide useful information.

For still activities, attention is more evenly distributed across the window because sensor patterns are relatively stable.

Perfectly flat attention has a maximum value of:

1/128 = 0.0078125

## 6.5 Why is bidirectional LSTM allowed here?

A bidirectional LSTM is allowed because the complete 2.56-second sensor window is available before making an activity prediction.

Therefore, the model can process the sequence in both forward and backward directions to learn information from the entire window.

However, bidirectional processing is not suitable for real-time prediction when future sensor samples are unavailable, such as predicting an activity from an ongoing incomplete sensor stream.

## 6.6 Why does an LSTM preserve information better than a plain RNN?

An LSTM uses a cell state to preserve information over long sequences.

Its cell state update is:

c_t = f_t * c_(t-1) + i_t * g_t

The forget gate controls which previous information should be retained, while the input gate determines what new information should be added.

This controlled cell-state update helps reduce the vanishing gradient problem compared with a basic RNN.

Gradient clipping prevents exploding gradients by limiting the total gradient norm to 1.0. This helps maintain stable training and prevents excessively large parameter updates.

---

## Overall Model Results

| Metric | Result |
|---|---:|
| Training Epochs | 30 |
| Best Epoch | 16 |
| Best Validation Loss | 0.07927 |
| Test Windows | 2,947 |
| Test Accuracy | 89.35% |
| Total Parameters | 46,982 |

HARNet successfully classified six human activities using a Bidirectional LSTM and an Attention Mechanism. The model achieved 89.35% test accuracy, demonstrating its ability to recognize both moving and stationary activities.
