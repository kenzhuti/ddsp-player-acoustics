import pandas as pd
import pathlib
import os
import numpy as np
import librosa
from ddsp.core import extract_loudness
import yaml

def get_files(data_location, extension, **kwargs):
    return sorted(list(pathlib.Path(data_location).rglob(f"*.{extension}")))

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

with open('config.yaml', "r") as config:
    config = yaml.safe_load(config)


afp = '/mnt/Data/violinEtudesISMIR22/monoKreutzer'
ptf = '/mnt/Data/violinEtudesISMIR22/finetuned_instrument_model_50_005_iter2/monoKreutzer'
audio_files = get_files(afp, 'mp3')
pitch_files = get_files(ptf, 'csv')

signals = []
pitches = []
loudness = []

for i, a in enumerate(audio_files):
    print(i)
    p = pitch_files[i]
    x, p, l = preprocess(a, p, **config["preprocess"])
    signals.append(x)
    pitches.append(p)
    loudness.append(l)

signals = np.concatenate(signals, 0).astype(np.float32)
pitches = np.concatenate(pitches, 0).astype(np.float32)
loudness = np.concatenate(loudness, 0).astype(np.float32)

out_dir = 'my_preprocessed'
os.makedirs(out_dir, exist_ok=True)

np.save(os.path.join(out_dir, "signals.npy"), signals)
np.save(os.path.join(out_dir, "pitchs.npy"), pitches)
np.save(os.path.join(out_dir, "loudness.npy"), loudness)

