#!/usr/bin/env python3
"""RL optimizer integration template for ICCAD 2026 FloorSet.

Keep my_optimizer.py as the active contest file until your RL model and your
teammate's legalizer are ready. This file shows the intended integration shape.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).parent))

from iccad2026_evaluate import FloorplanOptimizer
from rl_floorset.adapter import build_instance
from rl_floorset.env import SequentialPlacementEnv
from rl_floorset.legalization_interface import legalize
from rl_floorset.model import EdgeGNNPolicy


class RLOptimizer(FloorplanOptimizer):
    def __init__(self, verbose: bool = False):
        super().__init__(verbose)
        self.checkpoint_path = Path(__file__).parent / "rl_floorset" / "checkpoints" / "imitation_policy.pt"

    def _load_model(self, env: SequentialPlacementEnv) -> EdgeGNNPolicy | None:
        if not self.checkpoint_path.exists():
            return None
        ckpt = torch.load(self.checkpoint_path, map_location="cpu")
        observed_dim = int(env.observe()["node_features"].shape[1])
        checkpoint_dim = int(ckpt["node_feature_dim"])
        if checkpoint_dim != observed_dim:
            return None
        grid_cols = int(ckpt.get("grid_cols", env.grid_cols))
        grid_rows = int(ckpt.get("grid_rows", env.grid_rows))
        if grid_cols != env.grid_cols or grid_rows != env.grid_rows:
            return None
        model = EdgeGNNPolicy(
            node_feature_dim=checkpoint_dim,
            grid_size=env.grid_size,
            grid_cols=env.grid_cols,
            grid_rows=env.grid_rows,
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
            message_layers=int(ckpt.get("message_layers", 2)),
        )
        try:
            model.load_state_dict(ckpt["model_state"])
        except RuntimeError:
            return None
        model.eval()
        return model

    def _predict_raw(self, env: SequentialPlacementEnv) -> torch.Tensor:
        model = self._load_model(env)
        env.reset()
        done = False
        while not done:
            obs = env.observe()
            if int(obs["current_block"].item()) < 0:
                break
            if model is None:
                mask = obs["action_mask"]
                action = int(torch.nonzero(mask, as_tuple=False)[0].item())
            else:
                with torch.no_grad():
                    logits, _ = model(obs)
                    action = int(torch.argmax(logits).item())
            _, _, done = env.step(action)
        return env.positions_tensor()

    def solve(
        self,
        block_count: int,
        area_targets: torch.Tensor,
        b2b_connectivity: torch.Tensor,
        p2b_connectivity: torch.Tensor,
        pins_pos: torch.Tensor,
        constraints: torch.Tensor,
        target_positions: torch.Tensor | None = None,
    ) -> List[Tuple[float, float, float, float]]:
        instance = build_instance(
            block_count,
            area_targets,
            b2b_connectivity,
            p2b_connectivity,
            pins_pos,
            constraints,
            target_positions,
        )
        grid_cols, grid_rows = self._checkpoint_grid()
        env = SequentialPlacementEnv(instance, grid_cols=grid_cols, grid_rows=grid_rows)
        raw_positions = self._predict_raw(env)

        return legalize(instance, raw_positions)

    def _checkpoint_grid(self) -> Tuple[int, int]:
        if not self.checkpoint_path.exists():
            return 32, 32
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu")
        except Exception:
            return 32, 32
        return int(ckpt.get("grid_cols", 32)), int(ckpt.get("grid_rows", 32))


MyOptimizer = RLOptimizer
