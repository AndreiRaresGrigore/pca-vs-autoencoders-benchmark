"""Keras feedforward network used for the Diamonds price regression (as in the notebook and the report)."""
from tensorflow import keras
from tensorflow.keras import layers


def build_fnn(input_dim, learning_rate=0.001, weight_decay=0.0):
    """Build Feedforward Neural Network for regression."""
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.1),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)  # Output: single continuous value (price)
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate,
            weight_decay=weight_decay
        ),
        loss='mse',
        metrics=['mae']
    )

    return model
