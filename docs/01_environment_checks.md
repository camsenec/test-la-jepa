# P0 環境構築メモ（2026-11-26）

対象：RTX 4060 Laptop 8GB / i7-13700HX / RAM 16GB（+swap 16GB）/ Ubuntu 22.04.5
構成：B（π0.5 LoRA をクラウドで学習）。P0〜P3 はこの PC だけで行う。

## 1. 固定したバージョン

| 項目 | バージョン |
|---|---|
| NVIDIA Driver | 595.99.02 |
| Python（Isaac venv） | 3.12.16（`~/dev/isaacsim/env_isaacsim`） |
| Isaac Sim | 6.2.0.0（pip）、Kit 110.x、omni.physx 110.4.4 |
| Isaac Lab | release/3.0.0 @ 3939445（2026-11-19） |
| torch | 2.11.0+cu130 |
| 3DGS 変換 | omni.kit.converter.gsplat 0.1.26（`usd_convert_gsplat`） |
| 3DGS スキーマ | omni.usd.schema.usd_particle_field 1.0.0（ParticleField3DGaussianSplat） |
| NuRec 補助 | isaacsim.replicator.nurec_utils 0.1.3、omni.rtx.spg 0.4.0 |
| piper_isaac_sim | 8e1f88f（2025-12-10） |
| piper_sdk | b847e53（2026-10-14） |
| piper_ros | ac41fcb（2026-03-04） |

全パッケージの一覧：`env_checks/pip_freeze_isaacsim_env.txt`
取得済みリポジトリ：`third_party/`

## 2. PiPER 資産の確認結果

使ったのは `piper_description_v100_realsense_camera_v2.usd`（D435 付きの標準 PiPER）。

- Isaac Sim 6.2 にそのまま読み込める。関節は joint1〜6（回転）と joint7/8（指、直動）。ベースは固定で、自己衝突は無効。
- **P1 で修正が必要な点**
  1. **駆動ゲイン**：物理エンジンに読み込まれた値が不適切だった。
     - グリッパー：剛性 0.19 N/m、減衰 0 で、指が約 2.3 秒周期で振動し、目標に止まらない。
     - アーム：剛性は約 480〜3400 N·m/rad、減衰は 0.2〜1.4 とかなり小さい。
     - グリッパーを剛性 2000、減衰 100 に上書きすると、開閉は正確になった（開 ±0.035 m、閉 0）。
     - Isaac Lab のアクチュエータ設定で、実機の応答に合わせて調整する。
  2. **関節制限が SDK と食い違う**（SDK の値は `piper_sdk/.../arm_motor_angle_limit_max_spd_config.py` より）

     | 関節 | SDK（実機） | Isaac USD（camera_v2） |
     |---|---|---|
     | J1 | ±150° | ±150° |
     | J2 | 0〜180° | 0〜180° |
     | J3 | −170〜0° | **−154.5〜0°** |
     | J4 | ±100° | **±105°** |
     | J5 | ±70° | ±70° |
     | J6 | ±120° | **±180°** |
     | 指（片側） | 0〜35 mm（全幅 70 mm） | **0〜50 mm** |

     行動空間は SDK の値でクリップする。J3 は、USD の −154.5° が手先カメラとの干渉を避けた値かどうかを P1 で確認する。
  3. ゼロ姿勢ではグリッパーが水平前方（+X）を向く。手先カメラの光軸は前方からやや下向きで、指の片側が画面に映り込む。
  4. ベースの質量が 10.2 kg になっている（固定ベースなので動作には影響しない）。
- 手先カメラは `camera_link`（RealSense 規約で +X が前方）の子に置いた。回転は USD カメラの規約（−Z が前方、+Y が上）に合わせている。

## 3. 計測結果（`env_checks/check_piper_cameras_3dgs.py`、`env_checks/render_sweep.sh`）

条件：640×480 RGB × 2 台（固定・手先）、物理 120 Hz、1 回の app.update ごとに物理 1 ステップと描画を実行、300 ステップの平均。
3DGS は合成データ（部屋の壁・床・天井に配置した平らなガウシアン、SH 次数 3）。

| 背景 | FPS | 実時間比 | VRAM ピーク | プロセス RSS | swap 使用量 | 取りこぼし |
|---|---|---|---|---|---|---|
| 3DGS なし | 37.5 | 0.31 | 1.8 GB | 6.3 GB | 1.4 GB | 0 |
| 3DGS 0.5M | 33.7 | 0.28 | 2.1 GB | 6.9 GB | 1.7 GB | 0 |
| 3DGS 1M | 33.5 | 0.28 | 2.4 GB | 7.2 GB | 2.5 GB | 0 |
| 3DGS 2M | 33.3 | 0.28 | 2.9 GB | 8.0 GB | 2.8 GB | 0 |
| 3DGS 4M | 32.6 | 0.27 | 4.0 GB | 8.6 GB | 3.2 GB | 0 |

- 物理（3DGS なし）：
  - 重力下の保持では、最大ドリフトが 0.05° 未満。
  - 既知の関節指令に対する最終誤差は 0.1° 以下、1° 以内に収まるまで 0.03〜0.17 秒。
  - 応答が実機より速すぎる可能性がある（上記のゲインの件）。
- 3DGS 背景は固定カメラにも手先カメラにも正しく映る。メッシュ物体と重ねても問題ない。3DGS 自体には影が落ちない（照明が焼き込まれているため）。
- PLY から USDZ への変換は 4M 個で 8 秒、メモリ 3.8 GB。
- **見立て**
  - VRAM には余裕がある（4M 個でも 4 GB）。
  - 先に詰まるのはメモリで、3DGS の規模に応じて swap が増える。数値の推移から、実シーン 1〜3M 個までは実用範囲と見込む。
  - 方策の周期を 10〜15 Hz にして描画を 8〜12 物理ステップに 1 回へ減らせば、データ収集は実時間以上で回せる見込み。
- **注意**：合成データは重なりの少ない薄い面なので、実際の 3DGS（半透明の重なりが多い）より描画が軽い可能性がある。実シーンで再計測が必要。

画像：`env_checks/runs/<条件>/*.png`、数値：`env_checks/runs/<条件>/result.json`

## 4. NVIDIA 公式 NuRec サンプル（`env_checks/check_nurec_sample.py`）

- データ：`data/nurec/`（HF `nvidia/PhysicalAI-Robotics-NuRec`、要ログインと同意。2026-11-26 に同意済み）。USD と説明書のみ取得し、学習用の画像は未取得。
- 条件：撮影時の 2 視点（training_view.json の姿勢と内部パラメータ）、2 台、各 480×640、Isaac Sim 6.2 の既定リアルタイムレンダラ、物理なし。

| シーン | 形式 | FPS | VRAM | 取りこぼし | 画質 |
|---|---|---|---|---|---|
| bluefield_iphone | ParticleField3DGaussianSplat（約 136 万個、FP16、USDZ） | 17.3 | 2.3 GB | 0 | 公式の参照画像とほぼ一致（天井にわずかなノイズ） |
| zh_lounge | 旧 NuRec Volume（.nurec） | 38.0 | 1.7 GB | 0 | 良好（今回は縦長解像度を指定したため、画角が参照画像と違う） |

- **実際の 3DGS は、合成データ（4M 個で 32.6 FPS）より約 2 倍重い**。予想どおり、半透明の重なりが効いている。
  - 2 台・15 Hz の収録なら、ほぼ実時間で回せる。
  - 例：300 エピソード × 15 秒 × 15 Hz ≒ 6.8 万フレーム → 約 1 時間強。
- bluefield_iphone は「iPhone の手持ち撮影 → COLMAP（dense）→ 3DGUT → USDZ、ChArUco ボードで Sim(3) スケール合わせ」というマニピュレーション向けの作例。P2 の撮影・再構築手順の手本にできる。部屋に机があるので、P2 の予行として PiPER を置く練習にも使える。
- **注意（ハマりどころ）**
  - カメラの露出は `exposure:fStop` などの属性で設定する。公式の `ensure_identity_exposure()` を使えばよい。
  - `fStop`（被写界深度用の属性）に 1 を入れると、画像が真っ黒になった。
  - Replicator の注釈器は、タイムラインを再生していないと空のデータを返す。

## 5. P0 の完了判定

- [x] バージョン固定（§1）
- [x] 4060 での基本動作：PiPER、カメラ 2 台、物理（§2、§3）
- [x] NuRec サンプルの読み込みと描画、VRAM と FPS の記録（§4）
- 持ち越し：P1 で PiPER のゲインと関節制限を修正する（§2）。

## 6. 再現手順

```bash
source ~/dev/isaacsim/env_isaacsim/bin/activate; export OMNI_KIT_ACCEPT_EULA=YES
cd ~/dev/real2sim2real
python env_checks/make_synthetic_splats.py --n 1000000 --out data/synthetic_splats/room_1000k.ply
GS=$(ls -d ~/dev/isaacsim/env_isaacsim/lib/python3.12/site-packages/isaacsim/extscache/omni.kit.converter.gsplat-*/pip_prebundle)
PYTHONPATH=$GS python -m usd_convert_gsplat -i data/synthetic_splats/room_1000k.ply -o data/synthetic_splats/room_1000k.usdz --up-axis Z
cd p0 && ./render_sweep.sh            # TAGS="plain 1000k" ./render_sweep.sh で条件を絞れる
python check_nurec_sample.py --scene bluefield_iphone --out runs/nurec_bluefield
```
