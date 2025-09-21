import yaml
import pathlib
import librosa as li
from ddsp.core import extract_loudness, extract_pitch
from effortless_config import Config
import numpy as np
from tqdm import tqdm
import numpy as np
from os import makedirs, path
from torch.utils.data import DataLoader, BatchSampler
import torch
import os
from scipy.io import wavfile


def get_files(data_location, extension, **kwargs):
    return list(pathlib.Path(data_location).rglob(f"*.{extension}"))


def preprocess(f, sampling_rate, block_size, signal_length, oneshot, **kwargs):
    x, sr = li.load(f, sr=sampling_rate)
    N = (signal_length - len(x) % signal_length) % signal_length
    x = np.pad(x, (0, N))

    if oneshot:
        x = x[..., :signal_length]

    pitch = extract_pitch(x, sampling_rate, block_size)
    loudness = extract_loudness(x, sampling_rate, block_size)

    x = x.reshape(-1, signal_length)
    pitch = pitch.reshape(x.shape[0], -1)
    loudness = loudness.reshape(x.shape[0], -1)

    return x, pitch, loudness


class Dataset(torch.utils.data.Dataset):
    def __init__(self, out_dir):
        super().__init__()
        self.signals = np.load(path.join(out_dir, "signals.npy"))
        self.pitchs = np.load(path.join(out_dir, "pitchs.npy"))
        self.loudness = np.load(path.join(out_dir, "loudness.npy"))

    def __len__(self):
        return self.signals.shape[0]

    def __getitem__(self, idx):
        s = torch.from_numpy(self.signals[idx])
        p = torch.from_numpy(self.pitchs[idx])
        l = torch.from_numpy(self.loudness[idx])
        return s, p, l


class PlayerDataset(torch.utils.data.Dataset):
    """
    A dataset class that organizes and provides access to signals, pitches, and loudness levels categorized by player IDs.
    It allows data to be accessed in a manner that is compatible with PyTorch's data loading utilities.

    Parameters:
    - out_dir (str): The directory where the data files are stored.
    - player_ids (list, optional): A list of player IDs to include in the dataset. If None, includes all players.
    """
    def __init__(self, out_dir, player_ids=None):
        super().__init__()
        self.data_by_player = {}  # Organize data by player ID in a dictionary
        self.indices = []

        if player_ids is None:
            player_ids = range(1, 22)  # Include all players by default

        for player_id in player_ids:
            signals = np.load(os.path.join(out_dir, f"signals_{player_id:02d}.npy"))
            pitches = np.load(os.path.join(out_dir, f"pitches_{player_id:02d}.npy"))
            loudness = np.load(os.path.join(out_dir, f"loudness_{player_id:02d}.npy"))

            # Store data for each player
            self.data_by_player[player_id - 1] = [(signals[i], pitches[i], loudness[i]) for i in range(signals.shape[0])]
            # Update indices for this player
            self.indices.extend([(player_id - 1, i) for i in range(signals.shape[0])])

        self.player_ids = list(self.data_by_player.keys())  # Save the list of player IDs

    def __len__(self):
        return sum(len(data) for data in self.data_by_player.values())

    def __getitem__(self, idx):
        player_id, sample_idx = self.indices[idx]
        signal, pitch, loudness = self.data_by_player[player_id][sample_idx]

        return player_id, torch.from_numpy(signal).float(), torch.from_numpy(pitch).float(), torch.from_numpy(loudness).float()

    def get_data_by_player(self, player_id):
        # Retrieve all data for a specified player
        return self.data_by_player[player_id]

    def get_player_ids(self):
        # Get a list of all player IDs
        return self.player_ids

    def get_indices_for_player_id(self, player_id):
        # Return all indices for a given player ID
        return [idx for idx, (pid, _) in enumerate(self.indices) if pid == player_id]


class PlayerBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, shuffle=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __iter__(self):
        player_ids = self.dataset.get_player_ids()
        if self.shuffle:
            # Randomize the order of player ids
            np.random.shuffle(player_ids)

        for player_id in player_ids:
            # Gets all indices for the current player
            indices = self.dataset.get_indices_for_player_id(player_id)
            if self.shuffle:
                # Randomize the order of the current player data
                np.random.shuffle(indices)

            # Split the current player's index into batches
            for i in range(0, len(indices), self.batch_size):
                batch_indices = indices[i:i + self.batch_size]
                # Make sure that each batch contains only data from the current player
                yield batch_indices

    def __len__(self):
        # The total number of batches should be calculated based on the amount of data and batch size for each player
        total_batch = 0
        for player_id in self.dataset.get_player_ids():
            player_data_count = len(self.dataset.get_data_by_player(player_id))
            total_batch += (player_data_count + self.batch_size - 1) // self.batch_size
        return total_batch


def main():
    class args(Config):
        CONFIG = "config.yaml"

    args.parse_args()
    with open(args.CONFIG, "r") as config:
        config = yaml.safe_load(config)

    files = get_files(**config["data"])
    pb = tqdm(files)

    signals = []
    pitchs = []
    loudness = []

    for f in pb:
        pb.set_description(str(f))
        x, p, l = preprocess(f, **config["preprocess"])
        signals.append(x)
        pitchs.append(p)
        loudness.append(l)

    signals = np.concatenate(signals, 0).astype(np.float32)
    pitchs = np.concatenate(pitchs, 0).astype(np.float32)
    loudness = np.concatenate(loudness, 0).astype(np.float32)

    out_dir = config["preprocess"]["out_dir"]
    makedirs(out_dir, exist_ok=True)

    np.save(path.join(out_dir, "signals.npy"), signals)
    np.save(path.join(out_dir, "pitchs.npy"), pitchs)
    np.save(path.join(out_dir, "loudness.npy"), loudness)


if __name__ == "__main__":
    main()