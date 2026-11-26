# HARNet: BiLSTM with Temporal Attention

## 1. Model Overview

HARNet is a deep learning model designed for Human Activity Recognition using smartphone sensor data. It uses a Bidirectional Long Short-Term Memory (BiLSTM) network followed by a Temporal Attention mechanism to classify six human activities.

## 2. Input Data

The model receives a sequence containing:

- 128 time steps per window
- 9 sensor channels
- 3 body acceleration signals
- 3 body gyroscope signals
- 3 total acceleration signals

The input shape is `(128, 9)` for each sample.

## 3. Model Architecture

The architecture consists of three main components:

1. **BiLSTM:** Processes the input sequence in both forward and backward directions. The hidden size is 64 in each direction, producing 128-dimensional output features at every time step.
2. **Temporal Attention:** Assigns different importance weights to time steps and combines the sequence information into a context representation.
3. **Fully Connected Layer:** Uses the context representation to predict one of six activity classes.

## 4. Trainable Parameters

The complete HARNet architecture contains 46,982 trainable parameters.

## 5. Output Classes

The model predicts one of the following activities:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

## 6. Final Evaluation

The trained model achieved 89.35% test accuracy on 2,947 test windows. Temporal attention also provides insight into which parts of the sensor sequence contribute more strongly to the prediction.

## 7. Conclusion

The combination of BiLSTM and Temporal Attention enables the model to learn temporal patterns from smartphone sensor signals while highlighting important time steps for activity classification.