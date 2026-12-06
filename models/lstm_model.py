"""
models/lstm_model.py
--------------------
LSTM-based sequence model for learning temporal patterns in lottery draws.

Why LSTM?
  Long Short-Term Memory networks are suited for sequential data because they
  maintain a hidden state that can capture long-range dependencies across many
  time steps.  Here we treat each draw as a time step and train the LSTM to
  predict a probability distribution over the full number pool given the last
  `window_size` draws.

Critical Limitations
--------------------
* Lottery draws are i.i.d. random events.  There is NO true sequential
  dependency to learn.  The LSTM will fit to noise in the training data.
* Performance on unseen draws is expected to be no better than chance.
* This module exists to demonstrate sequence-modeling methodology,
  not to provide actionable predictions.

DISCLAIMER: This system is for statistical research only. Results do NOT
predict future lottery outcomes.
"""

import numpy as np
import pandas as pd
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # suppress TF verbosity

from typing import Optional, Tuple, List
import joblib


class LSTMModel:
    """
    LSTM sequence model that outputs a probability distribution over numbers.

    Usage
    -----
    model = LSTMModel(pool=list(range(1, 43)), window_size=10)
    model.fit(df, epochs=20)
    probs = model.predict_probabilities(df.tail(10))
    """

    def __init__(
        self,
        pool: List[int],
        window_size: int = 10,
        embedding_dim: int = 16,
        lstm_units: int = 64,
        dropout_rate: float = 0.3,
    ):
        """
        Parameters
        ----------
        pool : list[int]
            All valid lottery numbers (e.g. [1..42]).
        window_size : int
            Number of past draws used as input sequence.
        embedding_dim : int
            Dimension of number embedding vectors.
        lstm_units : int
            LSTM hidden state size.
        dropout_rate : float
            Dropout fraction applied after LSTM layer.
        """
        self.pool = sorted(pool)
        self.n_numbers = len(pool)
        self.window_size = window_size
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate

        # Map number → 0-based index
        self._num_to_idx = {n: i for i, n in enumerate(self.pool)}

        self._model = None
        self._history = None
        self._is_fitted = False

    def _build_model(self):
        """Construct the Keras LSTM model architecture."""
        import tensorflow as tf
        from tensorflow import keras

        # Input: (batch, window_size, n_numbers)  — multi-hot encoding per draw
        inp = keras.Input(shape=(self.window_size, self.n_numbers), name="draw_sequence")

        # Dense embedding projection
        x = keras.layers.TimeDistributed(
            keras.layers.Dense(self.embedding_dim, activation="relu"),
            name="embedding",
        )(inp)

        # LSTM layers with dropout
        x = keras.layers.LSTM(self.lstm_units, return_sequences=True, name="lstm_1")(x)
        x = keras.layers.Dropout(self.dropout_rate)(x)
        x = keras.layers.LSTM(self.lstm_units // 2, name="lstm_2")(x)
        x = keras.layers.Dropout(self.dropout_rate)(x)

        # Output: probability over each number in pool
        out = keras.layers.Dense(self.n_numbers, activation="sigmoid", name="output")(x)

        model = keras.Model(inputs=inp, outputs=out)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def _encode_draw(self, numbers: list) -> np.ndarray:
        """Multi-hot encode a single draw into a vector of length n_numbers."""
        vec = np.zeros(self.n_numbers, dtype=np.float32)
        for n in numbers:
            if n in self._num_to_idx:
                vec[self._num_to_idx[n]] = 1.0
        return vec

    def _build_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build (X, y) arrays for supervised training.

        X shape: (n_samples, window_size, n_numbers)
        y shape: (n_samples, n_numbers)  — multi-hot target for next draw
        """
        encoded = np.stack([self._encode_draw(row) for row in df["numbers_list"]])
        X, y = [], []
        for i in range(len(encoded) - self.window_size):
            X.append(encoded[i : i + self.window_size])
            y.append(encoded[i + self.window_size])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def fit(
        self,
        df: pd.DataFrame,
        epochs: int = 30,
        batch_size: int = 32,
        validation_split: float = 0.1,
        verbose: int = 0,
    ) -> "LSTMModel":
        """
        Train the LSTM on historical draw sequences.

        Parameters
        ----------
        df : pd.DataFrame  – sorted chronologically, with 'numbers_list' column.
        epochs : int
        batch_size : int
        validation_split : float
        verbose : int  – 0 = silent, 1 = progress bar

        Returns
        -------
        self
        """
        if len(df) <= self.window_size:
            raise ValueError(
                f"Need more than {self.window_size} draws to train. "
                f"Got {len(df)}."
            )

        X, y = self._build_sequences(df)
        self._model = self._build_model()

        self._history = self._model.fit(
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=verbose,
        )
        self._is_fitted = True
        return self

    def predict_probabilities(self, recent_df: pd.DataFrame) -> pd.Series:
        """
        Predict a probability distribution over the number pool.

        Parameters
        ----------
        recent_df : pd.DataFrame
            The most recent draws (at least `window_size` rows required).
            Uses the last `window_size` rows.

        Returns
        -------
        pd.Series
            Index = pool numbers, values = predicted probability in [0, 1].
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before .predict_probabilities().")

        if len(recent_df) < self.window_size:
            raise ValueError(
                f"Need at least {self.window_size} draws for prediction, "
                f"got {len(recent_df)}."
            )

        last_draws = recent_df.tail(self.window_size)
        encoded = np.stack([self._encode_draw(row) for row in last_draws["numbers_list"]])
        X = encoded[np.newaxis, ...]  # shape: (1, window_size, n_numbers)

        raw_probs = self._model.predict(X, verbose=0)[0]  # (n_numbers,)

        series = pd.Series(raw_probs, index=self.pool)
        # Normalize to [0, 1] range without forcing sum-to-1 (sigmoid outputs)
        series = series.clip(0, 1)
        return series

    def get_training_history(self) -> Optional[dict]:
        """Return training loss/val_loss history for plotting."""
        if self._history is None:
            return None
        return {
            "loss": self._history.history.get("loss", []),
            "val_loss": self._history.history.get("val_loss", []),
        }

    def save(self, path: str):
        """Persist the Keras model weights to disk."""
        if self._model:
            self._model.save(path)

    @classmethod
    def load(cls, path: str, pool: List[int], window_size: int) -> "LSTMModel":
        """Load a previously saved model."""
        from tensorflow import keras

        instance = cls(pool=pool, window_size=window_size)
        instance._model = keras.models.load_model(path)
        instance._is_fitted = True
        return instance
