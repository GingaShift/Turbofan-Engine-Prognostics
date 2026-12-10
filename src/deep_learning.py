"""Small CPU LSTM for the FD001 RUL regression experiment."""

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
HIDDEN_UNITS = 32
BATCH_SIZE = 64
LEARNING_RATE = 0.001
MAX_EPOCHS = 40
PATIENCE = 5
TARGET_SCALE = 125


class LSTMRegressor(nn.Module):
    """One unidirectional layer, then a scalar prediction from the last timestep."""

    def __init__(self, feature_count):
        super().__init__()
        self.lstm = nn.LSTM(feature_count, HIDDEN_UNITS, batch_first=True)
        self.head = nn.Linear(HIDDEN_UNITS, 1)

    def forward(self, windows):
        sequence, _ = self.lstm(windows)
        return self.head(sequence[:, -1, :]).squeeze(-1)


def set_seed():
    """Use a fixed CPU thread count and fresh RNG state for each independent fit."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


@torch.inference_mode()
def predict(model, windows):
    """Predict in batches and convert the one-dimensional output back to cycles."""
    model.eval()
    batches = torch.from_numpy(windows).split(BATCH_SIZE)
    return torch.cat([model(batch) for batch in batches]).numpy() * TARGET_SCALE


def train_lstm(windows, targets, *, validation=None, max_epochs=MAX_EPOCHS):
    """Train a fresh CPU model and return model, selected epoch, and learning curve.

    Supply inner-validation windows and targets to enable early stopping.
    During a refit, omit validation and train for exactly the selected epoch count.
    """
    set_seed()
    model = LSTMRegressor(windows.shape[-1])
    denominator = TARGET_SCALE
    target_values = np.array(targets, dtype=np.float32, copy=True)
    dataset = TensorDataset(torch.from_numpy(windows), torch.from_numpy(target_values) / denominator)
    batches = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    history = []
    best_loss, best_epoch, best_weights = float("inf"), max_epochs, None
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for inputs, target in batches:
            optimizer.zero_grad()
            loss = criterion(model(inputs), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(inputs)
        row = {"epoch": epoch, "train_rmse_capped": np.sqrt(total_loss / len(dataset)) * denominator}
        history.append(row)
        if validation is None:
            continue
        x_val, y_val = validation
        val_loss = float(np.mean(((predict(model, x_val) - y_val) / denominator) ** 2))
        row["validation_rmse_capped"] = np.sqrt(val_loss) * denominator
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    if best_weights is not None:
        model.load_state_dict(best_weights)
    return model, best_epoch, history
