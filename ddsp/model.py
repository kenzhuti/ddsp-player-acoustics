import torch
import torch.nn as nn
from .core import mlp, gru, scale_function, remove_above_nyquist, upsample
from .core import harmonic_synth, amp_to_impulse_response, fft_convolve
from .core import resample
import math


class Reverb(nn.Module):
    def __init__(self, length, sampling_rate, initial_wet=0, initial_decay=5):
        super().__init__()
        self.length = length
        self.sampling_rate = sampling_rate

        self.noise = nn.Parameter((torch.rand(length) * 2 - 1).unsqueeze(-1))
        self.decay = nn.Parameter(torch.tensor(float(initial_decay)))
        self.wet = nn.Parameter(torch.tensor(float(initial_wet)))

        t = torch.arange(self.length) / self.sampling_rate
        t = t.reshape(1, -1, 1)
        self.register_buffer("t", t)

    def build_impulse(self):
        t = torch.exp(-nn.functional.softplus(-self.decay) * self.t * 500)
        noise = self.noise * t
        impulse = noise * torch.sigmoid(self.wet)
        impulse[:, 0] = 1
        return impulse

    def forward(self, x):
        lenx = x.shape[1]
        impulse = self.build_impulse()
        impulse = nn.functional.pad(impulse, (0, 0, 0, lenx - self.length))

        x = fft_convolve(x.squeeze(-1), impulse.squeeze(-1)).unsqueeze(-1)

        return x

# TODO: replace gru with bi-lstm
class DDSP_Multi_Player(nn.Module):
    def __init__(self, hidden_size, n_harmonic, n_bands, sampling_rate,
                 block_size, n_players):
        super().__init__()
        self.register_buffer("sampling_rate", torch.tensor(sampling_rate))
        self.register_buffer("block_size", torch.tensor(block_size))

        self.in_mlps = nn.ModuleList([mlp(1, hidden_size, 3)] * 2)
        # self.gru = gru(3, hidden_size) # change from 2 to 3 due to 'player embed' incorporation
        # Replace GRU with Bi-LSTM
        self.bi_lstm = nn.LSTM(input_size=hidden_size * 3, hidden_size=hidden_size // 2, num_layers=3, batch_first=True,
                               bidirectional=True)
        self.out_mlp = mlp(hidden_size + 2, hidden_size, 3)

        self.proj_matrices = nn.ModuleList([
            nn.Linear(hidden_size, n_harmonic + 1),
            nn.Linear(hidden_size, n_bands),
        ])

        self.reverb = Reverb(sampling_rate, sampling_rate)

        self.player_embedding = nn.Embedding(n_players, hidden_size)

        # Initializing cache for Bi-LSTM hidden and cell states.
        self.register_buffer("cache_bi_lstm_h", torch.zeros(6, 1, hidden_size // 2))
        self.register_buffer("cache_bi_lstm_c", torch.zeros(6, 1, hidden_size // 2))

        self.register_buffer("cache_gru", torch.zeros(1, 1, hidden_size))
        self.register_buffer("phase", torch.zeros(1))

    # find reference for phase loss
    # experiment faster torch lightning
    def forward(self, pitch, loudness, player):
        pitch_embed = self.in_mlps[0](pitch)
        loudness_embed = self.in_mlps[1](loudness)
        player_embed = self.player_embedding(player)

        # Adjust player_embed dimensions for concatenation
        player_embed = player_embed.unsqueeze(0).unsqueeze(0) # dimension: (1, 1, hidden_size=512)
        player_embed = player_embed.expand(pitch.size(0), pitch.size(1), -1) # dimension: (batch_size=16, sequence_length=400, features=512)

        # Concatenate pitch, loudness, and player embeddings before GRU
        hidden = torch.cat([pitch_embed, loudness_embed, player_embed], -1)

        #hidden = torch.cat([self.gru(hidden)[0], pitch, loudness], -1)
        # Use Bi-LSTM instead of GRU
        bi_lstm_out, (h_n, c_n) = self.bi_lstm(hidden)  # We only care about the output for each time step
        hidden = torch.cat([bi_lstm_out, pitch, loudness], -1)
        hidden = self.out_mlp(hidden)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        harmonic = harmonic_synth(pitch, amplitudes, self.sampling_rate)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        # reverb part
        signal = self.reverb(signal)

        return signal

    def realtime_forward(self, pitch, loudness, player):
        player_embed = self.player_embedding(player)  # Embed player ID

        pitch_embed = self.in_mlps[0](pitch)
        loudness_embed = self.in_mlps[1](loudness)
        hidden = torch.cat([pitch_embed, loudness_embed, player_embed], -1)  # Concatenate player embedding

        # gru_out, cache = self.gru(hidden, self.cache_gru)
        # self.cache_gru.copy_(cache)
        #
        # hidden = torch.cat([gru_out, pitch, loudness], -1)

        # # Use Bi-LSTM instead of GRU, Use cached states
        bi_lstm_out, (h_n, c_n) = self.bi_lstm(hidden, (self.cache_bi_lstm_h, self.cache_bi_lstm_c))
        # Update cached states for next call
        self.cache_bi_lstm_h = h_n.data
        self.cache_bi_lstm_c = c_n.data
        hidden = torch.cat([bi_lstm_out, pitch.unsqueeze(0), loudness.unsqueeze(0)], -1)

        hidden = self.out_mlp(hidden)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        n_harmonic = amplitudes.shape[-1]
        omega = torch.cumsum(2 * math.pi * pitch / self.sampling_rate, 1)

        omega = omega + self.phase
        self.phase.copy_(omega[0, -1, 0] % (2 * math.pi))

        omegas = omega * torch.arange(1, n_harmonic + 1).to(omega)

        harmonic = (torch.sin(omegas) * amplitudes).sum(-1, keepdim=True)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        return signal

class DDSP(nn.Module):
    def __init__(self, hidden_size, n_harmonic, n_bands, sampling_rate,
                 block_size):
        super().__init__()
        self.register_buffer("sampling_rate", torch.tensor(sampling_rate))
        self.register_buffer("block_size", torch.tensor(block_size))

        self.in_mlps = nn.ModuleList([mlp(1, hidden_size, 3)] * 2)
        #self.gru = gru(2, hidden_size)
        # Substitute Bi-LSTM for GRU
        self.bi_lstm = nn.LSTM(input_size=hidden_size * 2, hidden_size=hidden_size // 2, num_layers=3, batch_first=True,
                               bidirectional=True)

        self.out_mlp = mlp(hidden_size + 2, hidden_size, 3)

        self.proj_matrices = nn.ModuleList([
            nn.Linear(hidden_size, n_harmonic + 1),
            nn.Linear(hidden_size, n_bands),
        ])

        self.reverb = Reverb(sampling_rate, sampling_rate)

        #self.register_buffer("cache_gru", torch.zeros(1, 1, hidden_size))
        # Initializing cache for Bi-LSTM hidden and cell states.
        self.register_buffer("cache_bi_lstm_h", torch.zeros(6, 1, hidden_size // 2))
        self.register_buffer("cache_bi_lstm_c", torch.zeros(6, 1, hidden_size // 2))

        self.register_buffer("phase", torch.zeros(1))

    def forward(self, pitch, loudness):
        hidden = torch.cat([
            self.in_mlps[0](pitch),
            self.in_mlps[1](loudness),
        ], -1)
        #hidden = torch.cat([self.gru(hidden)[0], pitch, loudness], -1)
        # Applying Bi-LSTM
        bi_lstm_out, (h_n, c_n) = self.bi_lstm(hidden)  # We only care about the output for each time step

        # Adjusting the concatenation to use Bi-LSTM output
        hidden = torch.cat([bi_lstm_out, pitch, loudness], -1)
        hidden = self.out_mlp(hidden)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        harmonic = harmonic_synth(pitch, amplitudes, self.sampling_rate)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        #reverb part
        signal = self.reverb(signal)

        return signal

    def realtime_forward(self, pitch, loudness):
        hidden = torch.cat([
            self.in_mlps[0](pitch),
            self.in_mlps[1](loudness),
        ], -1)

        #gru_out, cache = self.gru(hidden, self.cache_gru)
        #self.cache_gru.copy_(cache)

        #hidden = torch.cat([gru_out, pitch, loudness], -1)

        # Use cached states
        bi_lstm_out, (h_n, c_n) = self.bi_lstm(hidden, (self.cache_bi_lstm_h, self.cache_bi_lstm_c))
        # Update cached states for next call
        self.cache_bi_lstm_h = h_n.data
        self.cache_bi_lstm_c = c_n.data
        hidden = torch.cat([bi_lstm_out, pitch.unsqueeze(0), loudness.unsqueeze(0)], -1)
        hidden = self.out_mlp(hidden)

        # harmonic part
        param = scale_function(self.proj_matrices[0](hidden))

        total_amp = param[..., :1]
        amplitudes = param[..., 1:]

        amplitudes = remove_above_nyquist(
            amplitudes,
            pitch,
            self.sampling_rate,
        )
        amplitudes /= amplitudes.sum(-1, keepdim=True)
        amplitudes *= total_amp

        amplitudes = upsample(amplitudes, self.block_size)
        pitch = upsample(pitch, self.block_size)

        n_harmonic = amplitudes.shape[-1]
        omega = torch.cumsum(2 * math.pi * pitch / self.sampling_rate, 1)

        omega = omega + self.phase
        self.phase.copy_(omega[0, -1, 0] % (2 * math.pi))

        omegas = omega * torch.arange(1, n_harmonic + 1).to(omega)

        harmonic = (torch.sin(omegas) * amplitudes).sum(-1, keepdim=True)

        # noise part
        param = scale_function(self.proj_matrices[1](hidden) - 5)

        impulse = amp_to_impulse_response(param, self.block_size)
        noise = torch.rand(
            impulse.shape[0],
            impulse.shape[1],
            self.block_size,
        ).to(impulse) * 2 - 1

        noise = fft_convolve(noise, impulse).contiguous()
        noise = noise.reshape(noise.shape[0], -1, 1)

        signal = harmonic + noise

        return signal