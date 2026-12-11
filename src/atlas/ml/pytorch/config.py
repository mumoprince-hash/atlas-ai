"""PyTorch configuration with validated hyperparameters.

No torch import happens here so the module loads without PyTorch installed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PyTorchConfig:
    """Validated hyperparameters for PyTorch neural models.

    Conservative initial defaults preferred. All values should be
    reproducible and documented in model provenance.

    Do not optimize hyperparameters against the final holdout test set.
    """

    # Architecture
    hidden_dim: int = 64
    """Hidden layer width for MLP / sequence heads."""
    n_hidden_layers: int = 2
    """Number of hidden layers in the MLP."""
    dropout: float = 0.1
    """Dropout probability applied between hidden layers."""
    use_batch_norm: bool = True
    """Whether to apply batch normalization in the MLP."""

    # Sequence architectures
    sequence_length: int = 10
    """Number of time steps fed to sequence models."""
    rnn_hidden_dim: int = 32
    """Hidden size for LSTM / GRU."""
    rnn_num_layers: int = 1
    """Number of recurrent layers."""
    cnn_channels: int = 16
    """Number of convolutional channels in the temporal CNN."""
    cnn_kernel_size: int = 3
    """Kernel size for the temporal CNN causal convolutions."""
    transformer_heads: int = 4
    """Number of attention heads in the Transformer encoder."""
    transformer_layers: int = 2
    """Number of Transformer encoder layers."""

    # Objective and training
    objective: str = "regression"
    """Model objective: 'regression' or 'direction'."""
    n_epochs: int = 50
    """Maximum training epochs."""
    batch_size: int = 32
    """Mini-batch size."""
    learning_rate: float = 1e-3
    """Adam learning rate."""
    weight_decay: float = 1e-4
    """L2 weight decay."""
    gradient_clip_norm: float | None = 1.0
    """Gradient clipping max norm (None disables clipping)."""
    early_stopping: bool = True
    """Whether to use early stopping with validation data."""
    early_stopping_patience: int = 8
    """Epochs without validation improvement before early stopping."""
    device: str = "cpu"
    """Training device: 'cpu' or 'cuda'."""

    # Reproducibility
    random_seed: int = 42
    """Random seed for reproducible initialization."""

    def __post_init__(self) -> None:
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must >= 1, got {self.hidden_dim}")
        if self.n_hidden_layers < 1:
            raise ValueError(f"n_hidden_layers must >= 1, got {self.n_hidden_layers}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.sequence_length < 2:
            raise ValueError(f"sequence_length must >= 2, got {self.sequence_length}")
        if self.rnn_hidden_dim < 1:
            raise ValueError(f"rnn_hidden_dim must >= 1, got {self.rnn_hidden_dim}")
        if self.rnn_num_layers < 1:
            raise ValueError(f"rnn_num_layers must >= 1, got {self.rnn_num_layers}")
        if self.cnn_channels < 1:
            raise ValueError(f"cnn_channels must >= 1, got {self.cnn_channels}")
        if self.cnn_kernel_size < 1:
            raise ValueError(f"cnn_kernel_size must >= 1, got {self.cnn_kernel_size}")
        if self.transformer_heads < 1:
            raise ValueError(f"transformer_heads must >= 1, got {self.transformer_heads}")
        if self.transformer_layers < 1:
            raise ValueError(f"transformer_layers must >= 1, got {self.transformer_layers}")
        if self.n_epochs < 1:
            raise ValueError(f"n_epochs must >= 1, got {self.n_epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must >= 1, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must > 0, got {self.learning_rate}")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must >= 0, got {self.weight_decay}")
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError(
                f"gradient_clip_norm must be > 0 or None, got {self.gradient_clip_norm}"
            )
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must >= 1, got {self.early_stopping_patience}"
            )
        if self.device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {self.device!r}")
        if self.objective not in ("regression", "direction"):
            raise ValueError(
                f"objective must be 'regression' or 'direction', got {self.objective!r}"
            )
        if not isinstance(self.early_stopping, bool):
            raise TypeError(f"early_stopping must be a bool, got {self.early_stopping!r}")


@dataclass(frozen=True)
class PyTorchTrainingConfig:
    """Training orchestration configuration for PyTorch models."""

    label_horizon: int = 1
    """Prediction horizon in bars."""
    min_train_bars: int = 30
    """Minimum training samples."""
    min_val_bars: int = 10
    """Minimum validation samples."""
    min_test_bars: int = 10
    """Minimum test samples."""
    early_stopping: bool = True
    """Whether to use early stopping with validation data."""
    random_seed: int = 42
    """Base random seed for the training run."""
    validate_feature_schema: bool = True
    """Whether to validate feature schema compatibility."""
