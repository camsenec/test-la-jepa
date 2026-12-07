# お手本を LeRobotDataset に記録する（計画書の P3、2026-11-29）

**完了の確認「データの検査」（計画書のゲート G3）**：ランダムな複数エピソードを再生し、画像・関節・指令の同期と単位を確認する。学習前に、保存した行動を再生して同じタスクが成立することを確認する。

## 結果：合格（単純な作業台 10 本 ＋ 部屋 10 本、同じ配置）

| 確認項目 | 単純な作業台 | 部屋の 3DGS |
|---|---|---|
| 記録：お手本の成功 | 10/10 | 10/10 |
| 記録の速さ | 13.9 steps/s（1 本 7.6 秒） | 6.4 steps/s（1 本 16.6 秒） |
| (a) データセットの検査（`tools/lerobot_dataset.py check`） | 合格（20 本・2,102 フレームまとめて） | 同左 |
| (b) 保存した行動だけで再生 | 10/10 成功 | 10/10 成功 |
| (b) 再生と記録の差（関節・立方体） | 0（完全に一致） | 0（完全に一致） |
| (c) 画像と状態の同期（判定できたフレーム） | 37/37 で「画像 t ＝ 状態 t」 | 28/28 で「画像 t ＝ 状態 t」 |

- (a) の内容：
  - openpi と同じ LeRobot（`0cf8648`、codebase v2.1）で読み込める。
  - `timestamp = frame_index / 15`。インデックスは連続している。
  - 行動は関節制限とグリッパーの範囲（0〜0.07 m）に収まる。
  - 状態は行動に 2 ステップ遅れて追従する（グリッパーは 1 ステップ）。開始直後の 10 フレームを除いた相関は 0.998 以上で、関節の順番・符号・単位の取り違えがない。
  - 学習器が読む `__getitem__` の画像と数値が、元の記録とビット単位で一致する。
  - 行動チャンク（10 ステップ）を読み出すと、エピソード末尾が正しく埋められる（`action_is_pad`）。
- (c) の方法：
  - 記録した状態 t と物体の姿勢 t にロボットと物体を置いて描画し、記録画像 t−1、t、t+1 と比べる。
  - 腕が動いているフレームだけを使う。
  - 上位 2 つの差が 1 dB 未満のフレームは「判定不能」として数えない。例えば立方体を握った手首カメラは、前後のフレームがほぼ同じ絵になる。判定不能は単純な作業台で 3、部屋で 12。
- 同じ配置なら、単純な作業台と部屋でエピソードの長さが全く同じになる。
  - 関節角の差は最大 0.0024 rad。
  - 立方体の位置の差は、ほとんどの回で 1 mm 未満、最大 7 mm（トレイに置く瞬間）。
  - 机の当たり判定の形が違う（単純な作業台は大きな箱、部屋は LiDAR の平面から作った薄い板）ので、ビット単位では一致しない。
  - あとの評価で背景だけを入れ替えて比べる条件は、実質的にそろう。

## 実行方法

```bash
P=~/dev/isaacsim/env_isaacsim/bin/python
L=.venv-lerobot/bin/python
M=runs/3dgrut/231d_3dgut_mcmc_depth_m1/231d19a661_gs-2711_214831
R="--room $M/usd/room.usda --room_report data/stray/231d19a661_pc/derived/report.json --room_end 1"
# 記録（同じ配置を 2 つの背景で）
$P scripts/record_cube_demos.py --episodes 10 --seed 0 --out runs/p3/g3_plain_raw --headless
$P scripts/record_cube_demos.py --placements runs/p3/g3_plain_raw/placements.json --out runs/p3/g3_room_raw --headless $R
# LeRobotDataset に変換して検査（検査）
$L tools/lerobot_dataset.py convert --raw runs/p3/g3_plain_raw runs/p3/g3_room_raw --root runs/p3/g3_lerobot
$L tools/lerobot_dataset.py check --root runs/p3/g3_lerobot
# データセットから読み戻した行動で再生（再生と同期の確認）。背景ごとに 1 回ずつ
$L tools/lerobot_dataset.py export --root runs/p3/g3_lerobot --out runs/p3/g3_lerobot_replay
$P scripts/replay_demos.py --export runs/p3/g3_lerobot_replay --out runs/p3/g3_replay_plain --sync_episodes 4 --headless
$P scripts/replay_demos.py --export runs/p3/g3_lerobot_replay --out runs/p3/g3_replay_room --sync_episodes 4 --headless $R
```

`.venv-lerobot` の作り方：

```bash
uv venv --python 3.11 .venv-lerobot
uv pip install --python .venv-lerobot/bin/python "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5" \
    torch==2.7.1 torchvision==0.22.1 huggingface-hub==0.32.3 datasets==3.6.0 pyarrow==20.0.0 av==17.0.0 \
    numpy==1.26.4 pandas==2.2.3 pillow==11.2.1 \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
```

- LeRobot のコミットは openpi の `pyproject.toml` に、依存パッケージの版は openpi の `uv.lock` に合わせている。
- 版を固定しないと `datasets` 5.x、`huggingface-hub` 2.x などが入り、openpi で読めない形式になるおそれがある。
- Isaac の venv（Python 3.12、torch 2.11）には LeRobot を入れない。依存関係が衝突するため、記録は自前の生データ形式で書き、別の venv で変換する。

## データの形

**生データ**（`scripts/record_cube_demos.py`、`runs/p3/<name>/`）
- `meta.json`：fps、指示文、関節の順番と単位、カメラの内部・外部パラメータ、背景、git のコミット。
- `placements.json`：配置。既定の位置からのずれ（dx, dy, dyaw）と、env 座標での絶対値。
- `episodes.jsonl`：成功・失敗、フレーム数、配置の誤差。
- `ep_NNNNNN/data.npz`：
  - `timestamp`、`state`、`action`、`expert_state`。
  - 正解の姿勢 `tcp` / `cube` / `tray`（評価専用）。
- `ep_NNNNNN/{fixed,wrist}/NNNNNN.png`：640×480 の可逆 PNG。

**LeRobotDataset**（`tools/lerobot_dataset.py convert`）

| キー | 型 | 中身 |
|---|---|---|
| `observation.images.fixed` / `.wrist` | image 480×640×3 | 固定カメラ / 手首カメラ |
| `observation.state` | float32[7] | joint1〜6 [rad] ＋ グリッパー開度 [m]（実測） |
| `action` | float32[7] | joint1〜6 の目標角 [rad] ＋ 目標開度 [m] |
| `task` | 文字列 | "Put the red cube in the yellow tray." |

- 正解の姿勢、成功の判定、配置は、フレームに入れない（方策の入力に漏れないように）。
  - `meta/r2s2r_episodes.jsonl` に、元の生データ・背景・配置を記録する。
  - `meta/r2s2r_schema.json` に、関節の順番・単位・カメラを記録する。
- フレーム t ＝「ステップ t の前の観測」＋「ステップ t で送った行動」。

## 作る途中で直したこと

- **リセット直後の画像が前のエピソードのまま。**
  - Isaac Lab は既定ではリセット後に描画しない。このため、最初の観測画像が前のエピソードの最後の画像になる。
  - `num_rerenders_on_reset = 1` で解決した（`PickPlaceEnvCfg.use_fixed_placements()`）。
- **シードに頼らず、配置を明示する。**
  - 部屋での動作確認で、同じシードでも単純な作業台のときと配置が一致しない問題があった。
  - 配置を numpy の乱数で先に作って保存し、リセットのイベントでその値を置くようにした（`mdp.reset_from_placement`）。配置の誤差は 1e−8 m。
- **行動が関節制限を超えていた。**
  - お手本の IK が、開始直後の数ステップで joint5 に 1.72 rad（制限 1.22）を出していた。環境側で切り詰めてから適用していたので、動きは同じ。
  - しかし記録される値が「実際に送った目標」と違っていた。お手本の出力の時点で制限内に切り詰めるようにした。動き、成功率、フレーム数は変わらない。

## 本番の収録（300 本 ＋ 300 本、2026-11-29）

### 最初の検査のあとで決めて変えたこと

| 項目 | 最初の検査の時点 | 本番 |
|---|---|---|
| 学習用の画像 | 640×480 | **320×240**（PIL の bilinear で縮小）。生データは 640×480 の PNG のまま残す |
| お手本の目標角 | 制限なし（開始直後に今の姿勢から最大 1.22 rad 離れる） | **1 ステップの変化を 1.5 rad/s × 1/15 s = 0.1 rad までに制限**（`PiperIKExpert(max_joint_speed=1.5)`） |
| 照明とカメラ | 固定 | **エピソードごとにランダム**（`piper_pickplace/domain_randomization.py`、下の表） |
| LeRobot の形式 | v2.1（openpi 用） | **v3.0**（LeRobot 0.7.0、SmolVLA の学習用）。v2.1 にも同じ変換で書ける |

立方体の色（赤のみ）と指示文（1 種類）は、まだ変えていない。色と指示文のばらつきは次の段階で加える。

**ばらつきの範囲**（`DOMAIN_RANGES`）

| 対象 | 範囲 |
|---|---|
| ドームライトの強さ | 既定 × U(0.5, 1.5) |
| 太陽光（DistantLight）の強さ | 既定 × U(0.3, 1.5) |
| 太陽光の向き | 真下からの傾き U(10°, 55°)、方位 U(−180°, 180°)（単純な作業台の既定は 42°、130°） |
| 固定カメラ | 視点と注視点を各軸 ±2 cm（視線の向きで約 ±2°） |
| 手首カメラの取り付け | 位置を各軸 ±4 mm、カメラの各軸まわりに ±2° |

- 値は numpy の乱数で配置と一緒に作り、`placements.json` に保存する。
  - 配置の乱数とは別の系列なので、`--domain none` にしても配置は変わらない。
  - 記録、再生（`replay_demos.py`）、評価（`eval_cube_policy.py`）で、同じ値を `apply_domain` で設定してから `env.reset()` する。
  - 実際に設定した値は `episodes.jsonl` の `domain_applied` に残す。
- 3DGS の部屋は照明の影響を受けない（色が焼き込まれている）。照明が変わるのはロボット、立方体、トレイだけ。

### 小さな試し（6 本 ＋ 6 本、seed 100）で確かめたこと

| 確認項目 | 結果 |
|---|---|
| お手本の成功 | 単純な作業台 6/6、部屋 6/6（1 本約 111 フレーム） |
| 目標角の変化の最大 | 0.100 rad/ステップ（制限どおり） |
| 開始直後の目標と状態の差 | 0.213 rad（最初の検査の時点では 1.22 rad） |
| 単純な作業台と部屋の差（同じ配置・同じばらつき） | 関節 ≤ 0.0029 rad、立方体 ≤ 6.7 mm |
| データセットの検査（v2.1 と v3.0） | どちらも合格。状態の遅れは 2 ステップ（joint4 は 3、グリッパーは 1）、相関の最小は 0.9896（joint4） |
| 保存した行動だけで再生 | 6/6 ずつ成功、記録との差 0 |
| 画像と状態の同期 | 判定できたフレームはすべて「画像 t ＝ 状態 t」（単純な作業台 24、部屋 21） |
| 描き直した画像と記録の一致（PSNR の中央値/最小） | 単純な作業台 39.8/30.2 dB、部屋 30.2/26.3 dB（最初の検査では 39.5/30.9、29.9/26.0） |

- 最後の行から、`apply_domain` で照明とカメラを同じ値に戻せば、記録と同じ絵が描けることがわかる。
- 相関の最小は最初の検査（0.998 以上）より少し下がった（joint4 の 0.9896）。理由は確かめていない。遅れと符号は最初の検査と同じで、関節の取り違えはない。
- v3.0 では、既存のデータセットに後から追加できる（`convert --append`）。fps、指示文、画像の大きさが同じことを確かめてから追加する。

### 結果

| | 単純な作業台 | 部屋の 3DGS |
|---|---|---|
| お手本の成功 | **300/300** | **300/300** |
| フレーム数 | 33,152 | 33,152（同じ配置なので一致） |
| 時間 | 2,376 秒（1 本 7.9 秒、13.95 steps/s） | 5,125 秒（1 本 17.1 秒、6.47 steps/s） |
| 生データ（640×480 PNG） | 11 GB | 31 GB |
| プロセスのメモリ（RSS） | 6.9 GB | 7.4 GB |

- 学習用の v3.0 データセット（`runs/p3/bulk_v30`、320×240）：
  - 単純な作業台の 300 本で 2.2 GB（変換 623 秒）。部屋の 300 本を追加して 600 本・66,304 フレーム・8.5 GB（追加 903 秒）。
  - 3DGS の部屋は細かい模様が多く PNG で縮みにくいので、同じ本数でも単純な作業台の約 3 倍の大きさになる。
- **検査で直したこと：状態が行動に追従するかの判定を、開始から 20 フレーム後からにした（以前は 10）。**
  - 最初の検査では、joint4 で「状態の揺れ ÷ 目標角の揺れ」が 1.4 を超え、600 本のうち 106 本（53 配置 × 2 背景）が不合格になった。
  - joint4 が大きく動くのは開始直後だけで、目標角が −0.31 → +0.21 → 0 rad と振れたあとは、ほぼ 0 で止まる。目標角の変化を制限したので、この最初の動きが最長 17 フレーム（中央値 15）まで延びた。10 フレーム目からの判定では、その終わりの部分だけが入って比が大きくなっていた。
  - 不合格だった回の joint4 の追従の誤差は最大 0.052 rad（3°）で、他の関節（0.03〜0.09 rad）と同じ程度。単位や順番の取り違えではない。
  - 20 フレーム目からの判定では不合格 0 本、判定した関節の相関の最小は 0.9948。joint4 はこの範囲ではほとんど動かないので判定から外れる（joint4 の向きと単位は最初の検査で確認済み）。
  - 最初の検査の結果は `runs/p3/bulk_v30_check_skip10.json` に残してある。
  - お手本が開始直後に joint4 を往復させる動きは、学習には問題ないが不自然なので、実機の前に見直す。

### 実行方法

```bash
# 記録（seed 0 の 300 配置、照明とカメラはランダム、目標角の変化は 1.5 rad/s まで）
$P scripts/record_cube_demos.py --episodes 300 --seed 0 --out runs/p3/bulk_plain_raw --headless
$P scripts/record_cube_demos.py --placements runs/p3/bulk_plain_raw/placements.json --out runs/p3/bulk_room_raw --headless $R
# v3.0 に変換（320×240）。部屋は後から追加し、最後にまとめて検査
S=.venv-smolvla/bin/python
$S tools/lerobot_dataset.py convert --raw runs/p3/bulk_plain_raw --root runs/p3/bulk_v30 --size 320 240
$S tools/lerobot_dataset.py convert --raw runs/p3/bulk_room_raw --root runs/p3/bulk_v30 --append
$S tools/lerobot_dataset.py check --root runs/p3/bulk_v30
```

`.venv-smolvla` の作り方（LeRobot 0.7.0、Python 3.12。入った版は torch 2.15.0+cu132、transformers 5.22.2、numpy 2.2.6、datasets 5.2.0）：

```bash
uv venv --python 3.12 .venv-smolvla
uv pip install --python .venv-smolvla/bin/python "lerobot[smolvla,training]==0.7.0" torch torchvision \
    --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
```

- `.venv-lerobot`（v2.1、openpi 用）とは分けている。v3.0 のデータセットは openpi（v2.1）では読めない。
- π0.5 に使うときは、同じ生データから `.venv-lerobot` で v2.1 に変換し直す。

### 残っていること

- 立方体の色（赤・黄）と指示文のばらつき。
- 部屋の照明と合っていない問題は、照明のランダム化で吸収できているかを SmolVLA の評価で見る。
