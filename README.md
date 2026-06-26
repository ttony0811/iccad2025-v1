🏆 ICCAD 2026 Problem C - 專案交接與優化指南

📊 目前戰況 (Current Status)

最佳成績 (Total Score): 2.5077

合法率 (Feasible): 100 / 100

平均時間 (Avg Runtime): ~1.81s

里程碑意義: 目前的架構已經正式突破傳統啟發式演算法 (Heuristic) 的極限 (2.5106)，且具備極高的穩定度。

🏗️ 核心架構解析 (Architecture Overview)

我們目前採用的是「雙核心混合決策系統 (Hybrid System)」。這套系統有三個關鍵元件：

傳統老鳥 (Heuristic Baseline) - my_optimizer.py

作用: 快速、100% 合法的安全牌。單獨跑 100 題的分數為 2.5106。

優勢: 確保我們在極端測資下絕對不會拿 0 分。

AI 新人 (Continuous RL Brain) - rl_floorset/model.py (CoordGNNPolicy)

作用: 透過 Imitation Learning 訓練出來的 GNN 模型。特點是「直接輸出浮點數連續座標」，捨棄了會造成量化誤差的網格 (Grid) 系統。

搭配的 Legalizer: rl_floorset/legalization_interface.py。這支合法化器經過魔改 (包含 Skyline Packing、Compact Anchor、過濾負座標)，是讓 AI 分數大幅下降的幕後功臣。

冷酷經理 (Hybrid Selector) - hybrid_coord_optimizer.py

作用: 主程式入口。每拿到一題，同時派老鳥和新人去解。

邏輯: 只有當新人的內部評分 (Proxy Score) 贏過老鳥，且 Soft Violation (MIB/Boundary 等) 沒有比老鳥嚴重 時，才採用新人的佈局，否則退回老鳥保底。
待解鎖的優化清單 (Next Steps for Optimization)

目前大腦 (coord_policy.pt) 是用 300 題資料做 Imitation Learning 訓練出來的。接下來要將分數壓進 2.0 以下，建議從以下三個方向著手：

優先級 1：大腦升級 (無痛升級 Imitation 榨出極限)

目前的程式碼架構已經預留了升級空間，這兩個改動有望讓 AI 單體分數大幅突破：

A. 相對距離損失 (Relative Distance Loss):

位置: 修改 rl_floorset/train_coord_imitation.py。

原理: 目前的 Loss 是算「絕對座標」的誤差，導致模型容易死背位置。應該加入計算「積木與積木間相對距離向量」的 Smooth L1 Loss，強迫模型學習 Grouping 的形狀。

B. 閘門注意力機制 (Gated Edge Attention):

位置: 修改 rl_floorset/model.py 中的 CoordGNNPolicy._message_pass。

原理: 目前的 GCN 只是把相鄰節點的特徵做 Mean-Pooling (平均)。應引入一個 edge_gate (Sigmoid) 網路，讓模型學會判斷哪一條 Net (連線) 比較重要，動態過濾雜訊。
優先級 2：擴增訓練資料 (Data Augmentation)

在 Dataloader 吐出訓練資料時，加入隨機的「水平翻轉 (Flip X)」、「垂直翻轉 (Flip Y)」。這能免費將 300 題的資料量擴充至 1200 題，增強模型的泛化能力 (需注意 Preplaced Blocks 的相對應轉換)。

優先級 3：進入強化學習階段 (PPO)

當 Imitation 遇到瓶頸時，啟動 PPO 訓練腳本 (train_ppo.py 待建構)。

關鍵: 將官方的 Evaluator 分數 (包含 HPWL, Area Penalty, Soft-violation Exponential Penalty) 直接寫成 Reward 函數，讓模型在連續座標空間中自主微調，找出超越 Heuristic 老師的全新排版。
-----------------------------------------------------------------------------------------------------------------------------------------------------------
# FloorSet RL Training Notes

This workspace keeps the active contest solver (`my_optimizer.py`) separate from
the RL experiment scaffold.

## Paper-to-FloorSet mapping

- State: block graph, block features, current block id, placed mask, available grid cells.
- Action: choose one grid cell for the current block.
- Transition: place that block, then move to the next block.
- Reward: zero during intermediate steps, final reward is a negative proxy cost.
- Proxy cost for FloorSet: HPWL + bbox area + overlap/immutable penalties.
- Legalization: hard-constraint repair in `rl_floorset/legalization_interface.py`.

The Google `circuit_training` repo is cloned for reference at:

`/home/college_lab/lab2026/s113501026/FloorSet/external/circuit_training`

It uses TensorFlow/TF-Agents, a placement cost binary, and DREAMPlace support.
For this contest, the scaffold is FloorSet-native and PyTorch-based because the
official environment already provides PyTorch and FloorSet tensors.

## Files

- `rl_floorset/adapter.py`: converts official tensors into a compact instance.
- `rl_floorset/env.py`: sequential grid-placement environment.
- `rl_floorset/model.py`: small edge-message-passing policy/value network.
- `rl_floorset/train_imitation.py`: imitation pretraining from FloorSet labels.
- `rl_floorset/legalization_interface.py`: RL/raw placement legalizer.
- `rl_floorset/smoke_test_legalization.py`: tiny hard-constraint smoke test.
- `rl_optimizer_template.py`: official `FloorplanOptimizer` integration example.
- `hybrid_optimizer.py`: experimental guardrail that returns the heuristic
  baseline unless the legalized RL candidate has a better proxy score.

## Quick smoke commands

```bash
cd /home/college_lab/lab2026/s113501026/FloorSet/iccad2026contest
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python -m py_compile rl_optimizer_template.py rl_floorset/*.py
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python -m rl_floorset.smoke_test_legalization
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python rl_floorset/train_imitation.py --source validation --num-samples 2 --epochs 1 --checkpoint rl_floorset/checkpoints/validation_smoke.pt
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python iccad2026_evaluate.py --evaluate hybrid_optimizer.py --test-id 0
```

## Imitation Experiments

The current RL path supports configurable grid resolution and GNN depth.  Use
heuristic teacher checkpoints for warm starts:

```bash
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python \
rl_floorset/train_imitation.py \
--source training \
--teacher heuristic \
--num-samples 300 \
--epochs 5 \
--grid-cols 64 \
--grid-rows 64 \
--message-layers 4 \
--hidden-dim 128 \
--label-smoothing 0.02 \
--shuffle \
--checkpoint rl_floorset/checkpoints/v3_grid64_l4_300.pt
```

Then attach and test:

```bash
cp rl_floorset/checkpoints/v3_grid64_l4_300.pt rl_floorset/checkpoints/imitation_policy.pt
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python iccad2026_evaluate.py --evaluate rl_optimizer_template.py --test-id 0
/home/college_lab/lab2026/s113501026/conda-envs/iccad-py313/bin/python iccad2026_evaluate.py --evaluate hybrid_optimizer.py --test-id 0
```

The real training source is selected with `--source training`. It may take much
longer to initialize because the FloorSet training split is large.

## Integration contract

The RL side should output raw positions in official order:

`raw_positions: torch.Tensor` with shape `[block_count, 4] = [x, y, w, h]`

The legalization side must return:

`list[tuple[float, float, float, float]]`

and must satisfy:

- no overlap
- soft block area within 1 percent
- fixed-shape block dimensions equal `target_positions[:, 2:4]`
- preplaced block `(x, y, w, h)` equal `target_positions`
