import torch
import yaml
from effortless_config import Config
from os import path, makedirs, system
from ddsp.model import DDSP_Multi_Player
import soundfile as sf
from preprocess import get_files

torch.set_grad_enabled(False)


class args(Config):
    RUN = None
    DATA = False
    OUT_DIR = "export"
    REALTIME = False
    pth = "state_001850.pth"


args.parse_args()
makedirs(args.OUT_DIR, exist_ok=True)


class ScriptDDSP(torch.nn.Module):
    def __init__(self, ddsp, mean_loudness, std_loudness, realtime, n_players):
        super().__init__()
        self.ddsp = ddsp
        self.ddsp.bi_lstm.flatten_parameters()
        self.realtime = realtime

        # Adjust for handling player embeddings
        self.mean_loudness = torch.tensor([mean_loudness.get(str(i), 0.0) for i in range(n_players)], dtype=torch.float32)
        self.std_loudness = torch.tensor([std_loudness.get(str(i), 1.0) for i in range(n_players)], dtype=torch.float32)

    def forward(self, pitch, loudness, player_id):
        # Normalize loudness for each player
        mean_l = self.mean_loudness[player_id]
        std_l = self.std_loudness[player_id]
        loudness_normalized = (loudness - mean_l) / std_l
        if self.realtime:
            return self.ddsp.realtime_forward(pitch, loudness_normalized, player_id)
        else:
            return self.ddsp(pitch, loudness_normalized, player_id)


with open(path.join(args.RUN, "multi_player_config.yaml"), "r") as config_file:
    config = yaml.safe_load(config_file)

ddsp = DDSP_Multi_Player(**config["model"])

state = ddsp.state_dict()
pretrained = torch.load(path.join(args.RUN, args.pth), map_location="cpu")
state.update(pretrained)
ddsp.load_state_dict(state)

name = path.basename(path.normpath(args.RUN))

# Adjust ScriptDDSP initialization to include the number of players
scripted_model = torch.jit.script(
    ScriptDDSP(
        ddsp,
        config["data"]["mean_loudness"],
        config["data"]["std_loudness"],
        args.REALTIME,
        config["model"]["n_players"]
    )
)
torch.jit.save(scripted_model, path.join(args.OUT_DIR, f"ddsp_multi_player_{name}_pretrained.ts"))

impulse = ddsp.reverb.build_impulse().reshape(-1).numpy()
sf.write(path.join(args.OUT_DIR, f"ddsp_multi_player_{name}_impulse.wav"), impulse, config["preprocess"]["sampling_rate"])

with open(path.join(args.OUT_DIR, f"ddsp_multi_player_{name}_config.yaml"), "w") as config_out:
    yaml.safe_dump(config, config_out)

if args.DATA:
    # Data handling remains the same
    makedirs(path.join(args.OUT_DIR, "data"), exist_ok=True)
    file_list = get_files(**config["data"])
    file_list = [str(f).replace(" ", "\\ ") for f in file_list]
    system(f"cp {' '.join(file_list)} {path.normpath(args.OUT_DIR)}/data/")