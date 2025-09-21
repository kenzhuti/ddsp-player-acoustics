import os

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, BatchSampler
import yaml
from ddsp.model import DDSP_Multi_Player
from effortless_config import Config
from os import path
from preprocess import Dataset
from preprocess import PlayerDataset, PlayerBatchSampler
from tqdm import tqdm
from ddsp.core import multiscale_fft, safe_log, mean_std_loudness_player
import soundfile as sf
from einops import rearrange
from ddsp.utils import get_scheduler
import numpy as np
import logging
import json


class args(Config):
    CONFIG = "multi_player_config.yaml"
    NAME = "debug"
    ROOT = "runs"
    STEPS = 4000000  # 500000
    BATCH = 16
    START_LR = 1e-3
    STOP_LR = 1e-4
    DECAY_OVER = 400000


args.parse_args()

def convert_to_python_types(obj):
    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_python_types(v) for v in obj]
    elif isinstance(obj, (np.float32, np.float64, np.int32, np.int64)):
        return float(obj) if 'float' in str(type(obj)) else int(obj)
    else:
        return obj

with open(args.CONFIG, "r") as config:
    config = yaml.safe_load(config)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model = DDSP_Multi_Player(**config["model"]).to(device)

dataset = PlayerDataset(config["preprocess"]["out_dir"])

batch_sampler = PlayerBatchSampler(dataset, batch_size=args.BATCH)
dataloader = DataLoader(dataset, batch_sampler=batch_sampler)

mean_std_by_player = mean_std_loudness_player(dataloader)
mean_loudness_player = {player: stats[0] for player, stats in mean_std_by_player.items()}
std_loudness_player = {player: stats[1] for player, stats in mean_std_by_player.items()}
#mean_loudness_player, std_loudness_player = mean_loudness_player.items(), std_loudness_player.items()
config["data"]["mean_loudness"] = mean_loudness_player
config["data"]["std_loudness"] = std_loudness_player

# Convert all NumPy data types to native Python types
config = convert_to_python_types(config)
writer = SummaryWriter(path.join(args.ROOT, args.NAME), flush_secs=20)

with open(path.join(args.ROOT, args.NAME, args.CONFIG), "w") as out_config:
    yaml.safe_dump(config, out_config)

opt = torch.optim.Adam(model.parameters(), lr=args.START_LR)

schedule = get_scheduler(
    len(dataloader),
    args.START_LR,
    args.STOP_LR,
    args.DECAY_OVER,
)

scheduler = torch.optim.lr_scheduler.LambdaLR(opt, schedule)

best_loss = float("inf")
mean_loss = 0
n_element = 0
step = 0
epochs = int(np.ceil(args.STEPS / len(dataloader)))
log_file_path = os.path.join(args.ROOT, args.NAME, "training_log.txt")
# Set up logging
logging.basicConfig(filename=log_file_path, level=logging.DEBUG, format='%(asctime)s %(message)s')
print("Multi-player training -> steps: ", args.STEPS, ", len(dataloader): ", len(dataloader), ", epochs: ", epochs)

for e in tqdm(range(epochs)):
    for player, s, p, l in dataloader:
        s = s.to(device) # signal
        p = p.unsqueeze(-1).to(device) # pitch
        l = l.unsqueeze(-1).to(device) # loudness
        player = player.to(device)
        assert torch.allclose(player, player[0]), "all player_ids in the batch are the same" # Processed in class PlayerBatchSampler
        player = player[0]

        # Apply per-player loudness normalisation
        mean_loudness, std_loudness = mean_std_by_player[player.item()]
        #print("player: ", player, "mean_loudness: ", mean_loudness, "std_loudness: ", std_loudness)
        l_normalized = (l - mean_loudness) / std_loudness

        # Check if the normalized loudness l is zero
        if torch.allclose(l_normalized, torch.zeros_like(l_normalized)):
            log_file_path.write(f'Epoch {e}, Step {step}: Normalized loudness is zero\n')

        y = model(p, l_normalized, player).squeeze(-1)
        #print("s.shape: ", s.shape, "y.shape: ", y.shape)

        ori_stft = multiscale_fft(
            s,
            config["train"]["scales"],
            config["train"]["overlap"],
        )
        rec_stft = multiscale_fft(
            y,
            config["train"]["scales"],
            config["train"]["overlap"],
        ) # reconstructed STFT

        # new train loss function supports real-valued and complex-valued inputs
        loss = 0
        amplitude_loss = 0
        phase_loss = 0

        alpha = 0  # 1: Voiced - with phase; 0: Unvoiced - no phase
        loss_type = 'L1' # 'MSE' or 'L1'
        for s_x, s_y in zip(ori_stft, rec_stft):
            # Complex STFT loss（Reference: TSNetVocoder）
            # Amplitude loss
            if loss_type == 'MSE':
                amplitude_linear_loss = F.mse_loss(torch.abs(s_x), torch.abs(s_y), reduction='mean')
                amplitude_log_loss = F.mse_loss(safe_log(torch.abs(s_x)), safe_log(torch.abs(s_y)), reduction='mean')
            elif loss_type == 'L1':
                amplitude_linear_loss = F.l1_loss(torch.abs(s_x), torch.abs(s_y), reduction='mean')
                amplitude_log_loss = F.l1_loss(safe_log(torch.abs(s_x)), safe_log(torch.abs(s_y)), reduction='mean')

            amplitude_loss = amplitude_linear_loss + amplitude_log_loss

            # Refine Angle loss - avoid phase wrapping problem (pi, -pi)
            # cosine difference
            cos_phase_diff = torch.cos(torch.angle(s_x) - torch.angle(s_y))
            # Phase loss is 1 minus the cosine difference to keep the loss non-negative
            phase_loss = alpha * (1 - cos_phase_diff).mean()

            # add up
            loss = loss + amplitude_loss + phase_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        writer.add_scalar("amplitude_loss", amplitude_loss, step)
        writer.add_scalar("phase_loss", phase_loss, step)
        writer.add_scalar("loss", loss.item(), step)
        if step % 800 == 0:
            print(f"Step {step}: Loss: {loss}, amplitude loss: {amplitude_loss}, phase loss: {phase_loss}\n")

        step += 1

        n_element += 1
        mean_loss += (loss.item() - mean_loss) / n_element

    if not e % 50:
        logging.debug(f'Epoch {e}, Step {step}: l_normalized: {l_normalized}, player: {player.item()}')
        print("The last player in dataloader: ", player.item())
        writer.add_scalar("lr", schedule(e), e)
        writer.add_scalar("reverb_decay", model.reverb.decay.item(), e)
        writer.add_scalar("reverb_wet", model.reverb.wet.item(), e)
        scheduler.step()
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(
                model.state_dict(),
                path.join(args.ROOT, args.NAME, f"state_{e:06d}.pth"),
            )
        with open(log_file_path, "a") as log_file:
            print(f"Epoch {e}: Best Loss: {best_loss}\n")
            log_file.write(f"Epoch {e}: Best Loss: {best_loss}\n")

        mean_loss = 0
        n_element = 0

        audio = torch.cat([s, y], -1).reshape(-1).detach().cpu().numpy()

        sf.write(
            path.join(args.ROOT, args.NAME, f"eval_player_{player.item()}_{e:06d}.wav"),
            audio,
            config["preprocess"]["sampling_rate"],
        )
