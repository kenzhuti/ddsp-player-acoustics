import pandas as pd
import pathlib
import os
import numpy as np
import librosa
from ddsp.core import extract_loudness
import yaml
from effortless_config import Config

def get_files(data_location, query_string, extension, **kwargs):
    return sorted(list(pathlib.Path(data_location).rglob(f"{query_string}*.{extension}")))

def preprocess(f, pitch_csv, sampling_rate, block_size, signal_length, oneshot, **kwargs):
    x, sr = librosa.load(f, sr=sampling_rate)
    N = (signal_length - len(x) % signal_length) % signal_length
    x = np.pad(x, (0, N))

    if oneshot:
        x = x[..., :signal_length]

    pitch = pd.read_csv(pitch_csv)
    loudness = extract_loudness(x, sampling_rate, block_size)

    loudness_time = librosa.times_like(loudness, sr=sampling_rate, hop_length=block_size)
    f0 = pitch['frequency'].values
    time = pitch['time'].values
    f0 = np.interp(loudness_time, time, f0)
    f0[loudness_time > time[-1]] = 0    # remove the extrapolations outside the real time range

    x = x.reshape(-1, signal_length)
    pitch = f0.reshape(x.shape[0], -1)
    loudness = loudness.reshape(x.shape[0], -1)

    return x, pitch, loudness

class args(Config):
    CONFIG = "multi_player_config.yaml"
    NAME = "debug"
    ROOT = "runs"
    STEPS = 500000
    BATCH = 16
    START_LR = 1e-3
    STOP_LR = 1e-4
    DECAY_OVER = 400000


args.parse_args()

with open(args.CONFIG, "r") as config:
    config = yaml.safe_load(config)

afp = '../ViolinEtudes-zenodo/original'
ptf = '../finetuned_instrument_model_100_005'

# Process 21 players
for player_id in range(1, 22):
    player = f'{player_id:02}' # Generate two-digit player identifiers such as '01', '02',... , '21'
    audio_files = get_files(afp,  query_string=player, extension='mp3')
    pitch_files = get_files(ptf,  query_string=player, extension='csv')

    signals, pitches, loudness = [], [], []

    for i, a in enumerate(audio_files):
        print(f"Processing {player}, file {i+1}/{len(audio_files)}")
        p = pitch_files[i]
        x, p, l = preprocess(a, p, **config["preprocess"])
        signals.append(x)
        pitches.append(p)
        loudness.append(l)

    signals = np.concatenate(signals, 0).astype(np.float32)
    pitches = np.concatenate(pitches, 0).astype(np.float32)
    loudness = np.concatenate(loudness, 0).astype(np.float32)

    out_dir = config["preprocess"]["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    # Save data, file name contains player identifier
    np.save(os.path.join(out_dir, f"signals_{player}.npy"), signals)
    np.save(os.path.join(out_dir, f"pitches_{player}.npy"), pitches)
    np.save(os.path.join(out_dir, f"loudness_{player}.npy"), loudness)

    print(f"Completed processing for player {player}.")