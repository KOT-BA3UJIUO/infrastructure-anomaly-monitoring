from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    RepeatVector,
    TimeDistributed,
    Dense,
)


def build_lstm_autoencoder(window_size, n_features):
    """
    Создает LSTM-автоэнкодер для реконструкции временных окон.
    """

    model = Sequential([
        Input(shape=(window_size, n_features)),

        # Encoder
        LSTM(
            64,
            activation="tanh"
        ),

        # Повторяем скрытое представление
        # для каждого временного шага
        RepeatVector(window_size),

        # Decoder
        LSTM(
            64,
            activation="tanh",
            return_sequences=True
        ),

        # Восстанавливаем исходные признаки
        TimeDistributed(
            Dense(n_features)
        )
    ])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model