import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

# ========================= H-SNIPER NETWORKS =========================

class CNNEncoder(nn.Module):
    """ANN CNN Visual Front-End. Input: (batch, 8, 84, 84). Output: (batch, 1024)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8, 64, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(256 * 5 * 5, 1024),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class PopulationTemporalEncoder(nn.Module):
    """
    Encodes ANN features into a spike-like representation using Bernoulli sampling
    with straight-through gradient estimator.
    
    Forward (training): soft sigmoid with straight-through for sharp 0/1 outputs
    Forward (inference): hard threshold
    Backward: gradients flow through continuous sigmoid
    """
    def __init__(self, input_size: int = 1024):
        super().__init__()
        self.encoder = nn.Linear(input_size, input_size)

    def forward(self, x):
        logits = self.encoder(x)                       # (batch, 1024)
        prob = torch.sigmoid(logits)                   # (batch, 1024) in [0, 1]
        
        if self.training:
            # Straight-through estimator: 
            # Forward: binary spikes (0 or 1)
            # Backward: gradients flow through continuous sigmoid
            binary_spikes = (prob > 0.5).float()       # Hard threshold: 0 or 1
            # Trick: output is binary but gradients flow through prob
            spikes = prob + (binary_spikes - prob).detach()
        else:
            # Inference: clean binary spikes
            spikes = (prob > 0.5).float()
        
        return spikes


class DualTimescaleALIF(nn.Module):
    """
    Dual Timescale LIF Memory Core.
    Fast path (beta=0.9)  → reflexive responses.
    Slow path (beta=0.99) → working memory.
    Output shape: (batch, hidden_size * 2) = (batch, 1024).
    """
    def __init__(self, input_size: int = 1024, hidden_size: int = 512):
        super().__init__()
        self.base_threshold = 1.0
        self.hidden_size    = hidden_size

        self.fast_lif = snn.Leaky(
            beta=0.9,
            threshold=self.base_threshold,
            reset_mechanism="zero",
            spike_grad=surrogate.fast_sigmoid(),
            learn_beta=False,
        )
        self.fast_linear = nn.Linear(input_size, hidden_size)

        self.slow_lif = snn.Leaky(
            beta=0.99,
            threshold=self.base_threshold,
            reset_mechanism="zero",
            spike_grad=surrogate.fast_sigmoid(),
            learn_beta=False,
        )
        self.slow_linear = nn.Linear(input_size, hidden_size)

    def forward(self, x, fast_mem, slow_mem, threat_level=0.0):
        adaptive_threshold = self.base_threshold * (1.0 - float(threat_level) * 0.5)
        thresh = torch.tensor(adaptive_threshold, dtype=torch.float32, device=x.device)
        self.fast_lif.threshold = thresh
        self.slow_lif.threshold = thresh

        fast_spk, fast_mem = self.fast_lif(self.fast_linear(x), fast_mem)
        slow_spk, slow_mem = self.slow_lif(self.slow_linear(x), slow_mem)

        combined = torch.cat([fast_spk, slow_spk], dim=-1)  # (batch, 1024)
        return combined, fast_mem, slow_mem, adaptive_threshold


class DualActionHeads(nn.Module):
    """Movement (3) and aim/fire (3) action heads. Input: (batch, 1024)."""
    def __init__(self, input_size: int = 1024):
        super().__init__()
        self.movement_head = nn.Linear(input_size, 3)   # MOVE_LEFT, MOVE_RIGHT, MOVE_FORWARD
        self.aim_fire_head = nn.Linear(input_size, 3)   # TURN_LEFT, TURN_RIGHT, ATTACK

    def forward(self, x):
        return self.movement_head(x), self.aim_fire_head(x)


class CriticHead(nn.Module):
    """Value estimation. Input: (batch, 1024). Output: (batch,)."""
    def __init__(self, input_size: int = 1024):
        super().__init__()
        self.value_head = nn.Linear(input_size, 1)

    def forward(self, x):
        return self.value_head(x).squeeze(-1)


class HSniper(nn.Module):
    """
    H-SNIPER: Hybrid Spiking Neuromorphic Intelligent Policy for Embodied Response.

    Pipeline:
        (8,84,84) → CNNEncoder → PopulationTemporalEncoder → DualTimescaleALIF
                  → DualActionHeads (logits 6) + CriticHead (value)
    """
    def __init__(self, n_actions: int = 6):
        super().__init__()
        self.cnn_encoder      = CNNEncoder()
        self.temporal_encoder = PopulationTemporalEncoder(input_size=1024)
        self.alif_core        = DualTimescaleALIF(input_size=1024, hidden_size=512)
        self.action_heads     = DualActionHeads(input_size=1024)
        self.critic_head      = CriticHead(input_size=1024)

        self.last_threshold     = None
        self.last_spike_density = None
        self.last_feature_mean  = None
        self.last_feature_std   = None
        self.last_spikes        = None
        self._interp_lock       = __import__("threading").Lock()

    def forward(self, x, threat_level=0.0, fast_mem=None, slow_mem=None):
        """
        Forward pass with recurrent SNN memory.
        
        Args:
            x            : (batch, 8, 84, 84) float32 observations
            threat_level : float [0, 1], adaptive threshold modifier
            fast_mem     : (batch, hidden_size) or None. If None, initialized.
            slow_mem     : (batch, hidden_size) or None. If None, initialized.
        
        Returns:
            logits       : (batch, 6) action logits
            value        : (batch,) value estimates
            fast_mem     : (batch, hidden_size) updated fast LIF membrane
            slow_mem     : (batch, hidden_size) updated slow LIF membrane
        
        Note:
            - Memory state must be preserved across sequential timesteps
            - Reset memory (pass None) at episode boundaries
            - Memory shapes must match batch size of input
        """
        # Validate inputs
        assert x.dim() == 4, f"Expected 4D input, got {x.dim()}D"
        assert x.shape[1:] == (8, 84, 84), f"Unexpected shape: {x.shape}"
        assert 0.0 <= threat_level <= 1.0, f"threat_level out of range: {threat_level}"
        
        batch_size = x.shape[0]
        
        features = self.cnn_encoder(x)
        feat_mean = features.mean().item()
        feat_std  = features.std().item()

        spikes = self.temporal_encoder(features)

        # FIX #5: Initialize memory with explicit batch_size
        if fast_mem is None:
            fast_mem = torch.zeros(batch_size, self.alif_core.hidden_size, device=x.device)
        else:
            assert fast_mem.shape[0] == batch_size, \
                f"Memory batch mismatch: {fast_mem.shape[0]} != {batch_size}"
        
        if slow_mem is None:
            slow_mem = torch.zeros(batch_size, self.alif_core.hidden_size, device=x.device)
        else:
            assert slow_mem.shape[0] == batch_size, \
                f"Memory batch mismatch: {slow_mem.shape[0]} != {batch_size}"

        lif_out, fast_mem, slow_mem, adaptive_threshold = self.alif_core(
            spikes, fast_mem, slow_mem, threat_level
        )

        with self._interp_lock:
            self.last_threshold     = adaptive_threshold
            self.last_spike_density = lif_out.mean().item()
            self.last_feature_mean  = feat_mean
            self.last_feature_std   = feat_std
            self.last_spikes        = spikes.detach().cpu()

        movement_logits, aim_fire_logits = self.action_heads(lif_out)
        logits = torch.cat([movement_logits, aim_fire_logits], dim=-1)
        value  = self.critic_head(lif_out)

        return logits, value, fast_mem, slow_mem

    def get_interpretability(self) -> dict:
        with self._interp_lock:
            return {
                "threshold":     float(self.last_threshold)     if self.last_threshold     is not None else None,
                "spike_density": float(self.last_spike_density) if self.last_spike_density is not None else None,
                "feature_mean":  float(self.last_feature_mean)  if self.last_feature_mean  is not None else None,
                "feature_std":   float(self.last_feature_std)   if self.last_feature_std   is not None else None,
                "spikes_norm":   float(self.last_spikes.float().mean()) if self.last_spikes is not None else None,
            }

    def reset_memory(self):
        """Membrane states are re-initialised automatically in forward when None is passed."""
        pass