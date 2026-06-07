from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch as th
from torch import nn

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule


def _complex_dtype(dtype: th.dtype) -> th.dtype:
    return th.complex128 if dtype == th.float64 else th.complex64


class VariationalQuantumCircuit(nn.Module):
    """Differentiable state-vector simulator for a small variational circuit."""

    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        if n_qubits < 2:
            raise ValueError("n_qubits must be at least 2.")
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1.")

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dim = 2**n_qubits
        self.weights = nn.Parameter(0.01 * th.randn(n_layers, n_qubits, 2))

        self.register_buffer("z_signs", self._make_z_signs(), persistent=False)
        for control in range(n_qubits):
            target = (control + 1) % n_qubits
            self.register_buffer(
                f"cnot_{control}_{target}",
                self._make_cnot_perm(control, target),
                persistent=False,
            )

    def _make_z_signs(self) -> th.Tensor:
        signs = th.empty(self.n_qubits, self.dim, dtype=th.float32)
        for wire in range(self.n_qubits):
            bit_shift = self.n_qubits - 1 - wire
            for basis_index in range(self.dim):
                bit = (basis_index >> bit_shift) & 1
                signs[wire, basis_index] = 1.0 if bit == 0 else -1.0
        return signs

    def _make_cnot_perm(self, control: int, target: int) -> th.Tensor:
        perm = []
        control_shift = self.n_qubits - 1 - control
        target_shift = self.n_qubits - 1 - target
        for basis_index in range(self.dim):
            if (basis_index >> control_shift) & 1:
                basis_index ^= 1 << target_shift
            perm.append(basis_index)
        return th.tensor(perm, dtype=th.long)

    def _wire_first(self, state: th.Tensor, wire: int) -> tuple[th.Tensor, list[int]]:
        wire_axis = wire + 1
        axes = list(range(state.dim()))
        perm = [0, wire_axis] + [axis for axis in axes[1:] if axis != wire_axis]
        inverse = [0] * len(perm)
        for index, axis in enumerate(perm):
            inverse[axis] = index
        return state.permute(perm).contiguous(), inverse

    def _apply_rx(self, state: th.Tensor, wire: int, angle: th.Tensor) -> th.Tensor:
        state_perm, inverse = self._wire_first(state, wire)
        pair = state_perm.reshape(state.shape[0], 2, -1)
        amp0, amp1 = pair[:, 0, :], pair[:, 1, :]

        c = th.cos(angle * 0.5).to(state.dtype).unsqueeze(-1)
        s = th.sin(angle * 0.5)
        minus_i_s = th.complex(th.zeros_like(s), -s).to(state.dtype).unsqueeze(-1)

        new_pair = th.stack(
            (c * amp0 + minus_i_s * amp1, minus_i_s * amp0 + c * amp1),
            dim=1,
        )
        return new_pair.reshape_as(state_perm).permute(inverse).contiguous()

    def _apply_ry(self, state: th.Tensor, wire: int, angle: th.Tensor) -> th.Tensor:
        state_perm, inverse = self._wire_first(state, wire)
        pair = state_perm.reshape(state.shape[0], 2, -1)
        amp0, amp1 = pair[:, 0, :], pair[:, 1, :]

        c = th.cos(angle * 0.5).to(state.dtype).unsqueeze(-1)
        s = th.sin(angle * 0.5).to(state.dtype).unsqueeze(-1)
        new_pair = th.stack((c * amp0 - s * amp1, s * amp0 + c * amp1), dim=1)
        return new_pair.reshape_as(state_perm).permute(inverse).contiguous()

    def _apply_rz(self, state: th.Tensor, wire: int, angle: th.Tensor) -> th.Tensor:
        state_perm, inverse = self._wire_first(state, wire)
        pair = state_perm.reshape(state.shape[0], 2, -1)
        amp0, amp1 = pair[:, 0, :], pair[:, 1, :]

        half = angle * 0.5
        phase0 = th.exp(th.complex(th.zeros_like(half), -half)).to(state.dtype).unsqueeze(-1)
        phase1 = th.exp(th.complex(th.zeros_like(half), half)).to(state.dtype).unsqueeze(-1)
        new_pair = th.stack((phase0 * amp0, phase1 * amp1), dim=1)
        return new_pair.reshape_as(state_perm).permute(inverse).contiguous()

    def _apply_cnot(self, state: th.Tensor, control: int, target: int) -> th.Tensor:
        flat = state.reshape(state.shape[0], -1)
        perm = getattr(self, f"cnot_{control}_{target}")
        return flat.index_select(1, perm).reshape_as(state)

    def forward(self, angles: th.Tensor) -> th.Tensor:
        if angles.dim() == 1:
            angles = angles.unsqueeze(0)

        batch_size = angles.shape[0]
        dtype = angles.dtype
        complex_dtype = _complex_dtype(dtype)
        state = th.zeros(batch_size, self.dim, device=angles.device, dtype=complex_dtype)
        state[:, 0] = th.ones(batch_size, device=angles.device, dtype=complex_dtype)
        state = state.reshape(batch_size, *([2] * self.n_qubits))

        for wire in range(self.n_qubits):
            state = self._apply_rx(state, wire, angles[:, wire])

        for layer in range(self.n_layers):
            for wire in range(self.n_qubits):
                ry_angle = self.weights[layer, wire, 0].to(dtype).expand(batch_size)
                rz_angle = self.weights[layer, wire, 1].to(dtype).expand(batch_size)
                state = self._apply_ry(state, wire, ry_angle)
                state = self._apply_rz(state, wire, rz_angle)

            for control in range(self.n_qubits):
                state = self._apply_cnot(state, control, (control + 1) % self.n_qubits)

        probs = state.reshape(batch_size, -1).abs().pow(2).to(dtype)
        return probs @ self.z_signs.to(device=angles.device, dtype=dtype).t()


class QuantumActorLatent(nn.Module):
    """Maps observations to actor latent features through a simulated VQC."""

    def __init__(
        self,
        features_dim: int,
        n_qubits: int,
        n_quantum_layers: int,
        hidden_dim: int,
        activation_fn: type[nn.Module],
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(features_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, n_qubits),
            nn.Tanh(),
        )
        self.quantum_circuit = VariationalQuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_quantum_layers,
        )
        self.postprocess = nn.Sequential(nn.LayerNorm(n_qubits), nn.Tanh())

    def forward(self, features: th.Tensor) -> th.Tensor:
        angles = math.pi * self.encoder(features)
        expectations = self.quantum_circuit(angles)
        return self.postprocess(expectations)


class HybridQuantumMlpExtractor(nn.Module):
    """SB3-compatible extractor: quantum actor branch, classical critic branch."""

    def __init__(
        self,
        features_dim: int,
        n_qubits: int = 4,
        n_quantum_layers: int = 2,
        actor_hidden_dim: int = 32,
        critic_net_arch: Sequence[int] = (64, 64),
        activation_fn: type[nn.Module] = nn.Tanh,
    ):
        super().__init__()
        self.latent_dim_pi = n_qubits

        value_layers: list[nn.Module] = []
        last_dim = features_dim
        for layer_dim in critic_net_arch:
            value_layers.append(nn.Linear(last_dim, layer_dim))
            value_layers.append(activation_fn())
            last_dim = layer_dim
        self.latent_dim_vf = last_dim

        self.policy_net = QuantumActorLatent(
            features_dim=features_dim,
            n_qubits=n_qubits,
            n_quantum_layers=n_quantum_layers,
            hidden_dim=actor_hidden_dim,
            activation_fn=activation_fn,
        )
        self.value_net = nn.Sequential(*value_layers) if value_layers else nn.Identity()

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class QuantumActorCriticPolicy(ActorCriticPolicy):
    """PPO policy with a variational quantum actor and a classical critic."""

    def __init__(
        self,
        *args: Any,
        n_qubits: int = 4,
        n_quantum_layers: int = 2,
        actor_hidden_dim: int = 32,
        critic_net_arch: Sequence[int] = (64, 64),
        **kwargs: Any,
    ):
        self.n_qubits = n_qubits
        self.n_quantum_layers = n_quantum_layers
        self.actor_hidden_dim = actor_hidden_dim
        self.critic_net_arch = tuple(critic_net_arch)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = HybridQuantumMlpExtractor(
            features_dim=self.features_dim,
            n_qubits=self.n_qubits,
            n_quantum_layers=self.n_quantum_layers,
            actor_hidden_dim=self.actor_hidden_dim,
            critic_net_arch=self.critic_net_arch,
            activation_fn=self.activation_fn,
        )

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data.update(
            dict(
                n_qubits=self.n_qubits,
                n_quantum_layers=self.n_quantum_layers,
                actor_hidden_dim=self.actor_hidden_dim,
                critic_net_arch=self.critic_net_arch,
            )
        )
        return data
