# real2sim2real

撮影した部屋を Isaac Sim 上のデジタルツインにし、ロボットアーム AgileX PiPER の pick-and-place を学習・評価する実験です。すべてノート PC 1 台（RTX 4060 Laptop 8 GB、RAM 16 GB）で動かしています。

> **English summary.** A digital-twin feasibility study on one laptop (RTX 4060 Laptop, 8 GB). An iPhone RGB-D capture of a room is turned into a 3D Gaussian Splatting scene with 3DGRUT and loaded into Isaac Sim 6.2 / Isaac Lab 3.0 together with an AgileX PiPER arm. A scripted IK expert records pick-and-place demos in LeRobot format. SmolVLA is fine-tuned, a La-JEPA-style policy is reimplemented from the paper, and both are evaluated closed-loop on unseen layouts. Notes under `docs/` are in Japanese.

## 流れ

1. **部屋の再現**：iPhone（Stray Scanner）で写真と LiDAR の深度を撮り、3DGRUT で 3DGS を学習して Isaac Sim の USD に変換します。LiDAR の深度を損失に加えており、3DGS の机の天板は LiDAR の平面と 1 mm 以内で一致します。
2. **仮想の作業台**：Isaac Lab 3.0（PhysX）上に PiPER（6 軸とグリッパー）、固定カメラ、手先カメラ（どちらも RGB 640×480）を置きます。
3. **お手本**：物体の正解位置を使う IK とステートマシンです。つかみ損ねたら開いてつかみ直す動きも記録します。正解位置は方策の入力には入れません。
4. **データ**：LeRobotDataset（v2.1 と v3.0）に変換します。照明とカメラ位置はエピソードごとにランダムに変えます。
5. **学習と評価**：SmolVLA の追加学習と、La-JEPA 方式の自作実装の 2 つです。学習に使っていない配置で、閉ループで評価します。

## 結果（2026-12-01 時点）

課題は、7 種類の物体（立方体・直方体・円柱、6 色）から指示文で指定された 1 個をトレイに置くことです。半分のエピソードには妨害物が 1〜2 個あります。学習データは、何もない背景が 578 本、部屋の 3DGS が 577 本です。

| モデル | 学習するパラメータ（全体） | 何もない背景（100 回） | 部屋の 3DGS（50 回） | 赤い立方体 1 個の課題（50 回） |
|---|---|---|---|---|
| SmolVLA（smolvla_base から追加学習、25k ステップ） | 約 1 億（4.5 億） | 46% | 38% | 82% |
| SmolVLA ＋ 作業域の切り出し画像（物体を選ぶ場面を多めに学習） | 約 1 億（4.5 億） | 54% | 40% | 82% |
| La-JEPA 方式（自作、20k ステップ） | 0.81 億（約 7.3 億） | **78%** | **66%** | **94%** |

- La-JEPA 方式の全体には、凍結した V-JEPA 2.1 ViT-L と FLAN-T5-large のエンコーダを含みます。
- 何もない背景の 100 配置では、La-JEPA 方式が SmolVLA ＋ 切り出し画像を上回りました（La-JEPA だけ成功 32 件、SmolVLA だけ成功 8 件、McNemar 検定 p<0.001）。

**この結果から言えないこと**

- 学習データの半分が部屋の映像なので、部屋での評価は「学習で見た背景」での評価です。何もない背景だけで学習して部屋で評価する比較は、まだしていません。
- 部屋での評価は 50 回なので、成功率の 95% 信頼区間の幅は ±13 ポイントほどあります。
- 実機の PiPER での検証は、まだしていません。
- La-JEPA 方式は公式実装ではありません。論文（arXiv 2611.08156）の記述から自分で実装したものです。

## 構成

| 場所 | 中身 |
|---|---|
| `piper_pickplace/` | 環境（`env_cfg.py`、`mdp.py`）、PiPER の設定（`piper.py`）、お手本（`expert.py`）、物体と配置（`objects.py`）、部屋の配置（`room.py`）、ランダム化（`domain_randomization.py`）、方策サーバーとの通信（`policy_client.py`） |
| `scripts/` | お手本の実行（`run_expert.py`）、記録（`record_cube_demos.py`、`record_multi_object_demos.py`）、再生の確認（`replay_demos.py`）、評価（`eval_cube_policy.py`、`eval_multi_object_policy.py`） |
| `tools/` | 3DGS の作成（`stray_to_polycam.py` → `polycam_fuse.py` → `polycam_photo_mvs.py` → `make_gs_dataset.py` → 3DGRUT → `splat_to_isaac.py`）、LeRobot への変換と検査（`lerobot_dataset.py`）、SmolVLA サーバー（`serve_lerobot_policy.py`）、指示文の入れ替えテスト（`probe_instruction_swap.py`）、図の作成（`make_*_images.py`） |
| `lajepa/` | La-JEPA 方式の実装（特徴量の前計算、モデル、学習、サーバー） |
| `env_checks/` | 環境の確認用スクリプトと、Isaac Sim の venv の `pip freeze` |
| `patches/` | 3DGRUT に LiDAR 深度の損失を加えるパッチ |
| `docs/` | 段階ごとのメモ（日本語） |

## 必要なもの（このリポジトリに含まないもの）

- Isaac Sim 6.2.0 と Isaac Lab（`release/3.0.0`）、Python 3.12。PhysX 経路で動かします。パッケージの版は `env_checks/pip_freeze_isaacsim_env.txt` にあります。
- `third_party/` に置くもの
  - [agilexrobotics/piper_isaac_sim](https://github.com/agilexrobotics/piper_isaac_sim)：PiPER の USD（`piper_description_v100_realsense_camera_v2.usd`）
  - [nv-tlabs/3dgrut](https://github.com/nv-tlabs/3dgrut)：`patches/3dgrut_depth_loss.patch` を当てて使います
  - [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)：La-JEPA 方式のエンコーダ（V-JEPA 2.1 ViT-L）
- 別々の venv
  - `.venv-smolvla`：LeRobot 0.7.0（データセット v3.0、SmolVLA の学習）
  - `.venv-lerobot`：LeRobot `0cf8648`（データセット v2.1、openpi 向け。使わなければ不要）
  - `.venv-lajepa`：torch 2.7.1（cu128）、timm、transformers 4.49
- 撮影した部屋のデータ、データセット、学習済みモデルは含みません。部屋は個人の住まいのため非公開です。

## 動かし方の例

Isaac 側のスクリプトは Isaac Sim の venv の `python` で、リポジトリの直下から実行します。

```bash
# お手本を何もない作業台で 20 回
python scripts/run_expert.py --episodes 20 --out runs/p1_check

# 複数物体の課題のお手本を記録（部屋で記録するときは --room <room.usda> --room_report <report.json> --room_end 1）
python scripts/record_multi_object_demos.py --episodes 600 --seed 0 --out runs/varied/plain --headless

# LeRobot v3.0 に変換して検査
.venv-smolvla/bin/python tools/lerobot_dataset.py convert --raw runs/varied/plain --root runs/varied/lerobot_v30 --size 320 240
.venv-smolvla/bin/python tools/lerobot_dataset.py check --root runs/varied/lerobot_v30

# SmolVLA の追加学習
.venv-smolvla/bin/lerobot-train --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=r2s2r/piper_pickplace --dataset.root=runs/varied/lerobot_v30 \
  --rename_map='{"observation.images.fixed": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
  --policy.empty_cameras=1 --policy.push_to_hub=false --batch_size=16 --steps=25000 \
  --accelerator.mixed_precision=bf16 --output_dir=runs/varied/smolvla

# 評価：方策サーバーを立ててから、学習に使っていない配置（seed 2000）で 100 回
.venv-smolvla/bin/python tools/serve_lerobot_policy.py --ckpt runs/varied/smolvla/checkpoints/last/pretrained_model --n_action_steps 10 &
python scripts/eval_multi_object_policy.py --episodes 100 --seed 2000 --out runs/varied/eval_smolvla --headless

# La-JEPA 方式：特徴量の前計算 → 学習 → サーバー（評価は上と同じ eval_multi_object_policy.py）
.venv-lajepa/bin/python -m lajepa.precompute --root runs/varied/lerobot_v30 --out runs/varied/lajepa/feats
.venv-lajepa/bin/python -m lajepa.train --feats runs/varied/lajepa/feats --out runs/varied/lajepa/run --steps 20000 --batch 64
.venv-lajepa/bin/python -m lajepa.server --ckpt runs/varied/lajepa/run/checkpoints/last_ema.pt --n_action_steps 10 &
```

## ドキュメント

ファイル名の P0〜P4 は、元の計画書での段階の番号です。

| ファイル | 内容 |
|---|---|
| `docs/01_environment_checks.md` | 環境の確認（PiPER の USD の不具合、4060 での描画速度） |
| `docs/02_pickplace_env_and_expert.md` | 作業台と IK のお手本 |
| `docs/03_room_capture_3dgs.md` | 部屋の 3DGS（撮影、学習、Isaac への変換） |
| `docs/04_robot_in_captured_room.md` | 部屋の机に作業台を置いてお手本を動かす |
| `docs/05_demo_dataset.md` | お手本データの記録と検査 |
| `docs/06_smolvla_training.md` | SmolVLA の学習と評価（赤い立方体 1 個の課題） |
| `docs/07_lajepa_reimplementation.md` | La-JEPA 方式の実装メモ |
| `docs/learning_guide.html` | 全体の解説 |

`docs/` のメモは 2026-11-30 時点のもので、複数物体の課題の結果はこの README にだけ載せています。`learning_guide.html` では、部屋の画像と NVIDIA NuRec サンプルの描画画像を「非公開の画像」に置き換えています。

## ライセンス

このリポジトリのコードとドキュメントは MIT ライセンスです（`LICENSE`）。Isaac Sim、Isaac Lab、PiPER のアセット、3DGRUT、V-JEPA 2、FLAN-T5、SmolVLA、LeRobot は、それぞれのライセンスに従ってください。
