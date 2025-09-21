# DDSP PlayerAcoustics
DDSP PlayerAcoustics extends extend the standard conditioning tuple ( $f_(t)$, $l_(t)$, $z(t)$) with a player ID embedding 𝑝, resulting in the new tuple ( $f_(t)$, $l_(t)$, $z(t)$, $p$), realising Acoustic Transfer across players just by swapping the player ID.

The implementation is developed on the basis of [DDSP PyTorch version](https://github.com/acids-ircam/ddsp_pytorch) developed by [Ircam](https://www.ircam.fr/), and the original files are maintained.


## Usage

Edit the `multi_player_config.yaml` file to fit your needs (audio location, preprocess folder, sampling rate, model parameters...), then preprocess your data using 

```bash
python multi_player_preprocess.py
```

You can then train your model using 

```bash
python train_multi_player.py --name mytraining --steps 10000000 --batch 16 --lr .001
```

Once trained, export it using
```bash
python export_multi_player.py --run runs/debug
```
It will produce a file named `ddsp_multi_player_multi_player_pretrained.ts`, that you can use inside a python environment like that


```python
# multiple player model version
import torch

model = torch.jit.load("ddsp_multi_player_debug_pretrained.ts")

pitch = torch.randn(1, 200, 1)
loudness = torch.randn(1, 200, 1)
player_id = 0
player_embed = torch.tensor(player_id)).squeeze(-1)

audio = model(pitch, loudness, player_embed)
```
Further details for inference can be found in `inference.ipynb`.

## Audio Demos
In the `audio_demos_inference` directory, you can find audio demonstrations where Player 6’s recordings are transferred to the acoustic conditions of Players 0, 1, 2, 12, and 13.

## Checkpoints
Two types of checkpoints are provided for reproducibility and further use:

- **Exported JIT models** (`.ts`): Located in the `export` directory. These are TorchScript-compiled versions intended for direct inference and deployment.  
- **Training checkpoints** (`.pth`): Located in the `runs` directory. These contain the raw model weights together with training logs and configuration files, suitable for resuming training or fine-tuning.
