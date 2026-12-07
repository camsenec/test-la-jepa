# P2 3DGS：iPhone 撮影 → 3DGRUT → Isaac Sim（2026-11-27）

対象：Stray Scanner の 2 回目の撮影（`data/stray/231d19a661`：ローテーブルの周り、39 秒、2321 フレーム）。

## 手順

```bash
P=~/dev/isaacsim/env_isaacsim/bin/python
$P tools/room_capture/stray_to_polycam.py data/stray/231d19a661            # フレームを切り出し（edit list 対策済み）→ キーフレーム 197 枚
$P tools/room_capture/polycam_fuse.py data/stray/231d19a661_pc              # LiDAR の TSDF メッシュ、床・天板の検出、T_arkit_to_sim
$P tools/room_capture/polycam_photo_mvs.py data/stray/231d19a661_pc --steps features,match,known,tri   # ARKit 姿勢を固定して三角測量
$P tools/room_capture/make_gs_dataset.py data/stray/231d19a661_pc           # → data/stray/231d19a661_gs（COLMAP 形式＋images_2＋depths_2）
cd third_party/3dgrut && git apply ../../patches/3dgrut_depth_loss.patch   # 初回のみ（LiDAR 深度ロス）
source .venv/bin/activate
python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=$PWD/../../data/stray/231d19a661_gs \
    out_dir=$PWD/../../runs/3dgrut experiment_name=231d_3dgut_mcmc_depth_m1 dataset.downsample_factor=2 \
    num_workers=4 export_ply.enabled=true \
    loss.use_depth=true loss.lambda_depth=0.2 render.splat.ut_in_image_margin_factor=1.0
cd ../..
$P tools/room_capture/splat_to_isaac.py runs/3dgrut/231d_3dgut_mcmc_depth_m1/<run>/export_last.ply data/stray/231d19a661_pc --check
```

- GUI で見るとき：
  - コマンド：`DISPLAY=:1 $P tools/room_capture/open_room.py <run>/usd/room.usda [--cube]`
  - ノート PC の画面に Isaac Sim が開く。
  - 素の `isaacsim` で File > Open しても、スプラットのスキーマ（`omni.usd.schema.usd_particle_field`）が読み込まれず何も描画されない。このスクリプトは、スキーマを有効にしてから開く。
- 推奨は上の設定（LiDAR 深度ロス＋UT マージン 1.0）。理由は「LiDAR 深度による教師あり学習」の節を参照。
  - 深度ロスなしのベースラインは、最後の行の 3 つの指定（`loss.use_depth`、`loss.lambda_depth`、`render.splat.ut_in_image_margin_factor`）を外して学習する。

- 3DGRUT は `third_party/3dgrut`（dfd3d54）にある。`.venv` には CUDA 12.8.1 と torch 2.8.0 が入っている。
  - RTX 4060 向けに `TORCH_CUDA_ARCH_LIST=8.9`、`TCNN_CUDA_ARCHITECTURES=89`、`MAX_JOBS=4` でビルドした。
- データセットのカメラは中央値の内部パラメータ 1 台にまとめた（`make_gs_dataset.py` の既定）。
  - 3DGRUT はカメラごとに光線グリッドを前計算するため、197 台に分けると RAM を約 4.4 GB 使う。
  - 三角測量の誤差は、カメラ 1 台にまとめても変わらなかった（1.354 px）。

## 学習結果（3DGUT＋MCMC、960×720、3 万イテレーション）

| 項目 | 値 |
|---|---|
| 学習時間 | 61 分（8.2 it/s、RTX 4060 Laptop） |
| ガウシアン数 | 1,000,000（MCMC の上限） |
| テスト分割（8 枚に 1 枚、25 枚） | PSNR 29.74 / SSIM 0.872 / LPIPS 0.247 |
| 出力 | `export_last.ply` 248 MB、`ckpt_last.pt` 708 MB |

- ほとんどのビューは 30〜34 dB。悪いのはテスト 14・15（21〜24 dB）。
  - テスト 14：テーブルの下を覗き込むビューで、撮影の密度が低い。
  - テスト 15：窓際の床で、自動露出による明るさの差と反射がある。

## Isaac Sim への配置（`tools/room_capture/splat_to_isaac.py`）

- `usd/splat.usdc`：`usd_convert_gsplat` で変換したもの。中身は ARKit 座標（Y-up）のまま。
- `usd/room.usda`：Z-up のステージ。`/World/room` の Xform に `report.json` の `T_arkit_to_sim` を入れている。
  - 床が z=0 になり、`mesh_zup.ply` や `table_tops` と同じ座標系になる。
- `--check` の確認結果（`usd/check/`）：
  - 天板中心（0.155, 1.106, 0.313）に置いた 5 cm の立方体が、天板の上に正しく乗っている。
  - 撮影範囲の上方 1.3 m からの新しい視点でも、部屋全体がきれいに描画される。床に紫色のムラが 1 か所ある。

| テストビュー | 3DGRUT vs 写真 | Isaac vs 写真 | Isaac vs 3DGRUT |
|---|---|---|---|
| 4 | 33.05 | 27.08 | 28.14 |
| 12 | 33.72 | 28.73 | 30.38 |
| 24 | 26.77 | 25.17 | 27.72 |

- 描画速度：960×720 のカメラ 3 台で 3.9 FPS（RealTimePathTracing）。
  - プロセスの RSS は 6.9 GB、VRAM は 2.4 GB、swap は 2.1 GB。
- Isaac の描画は、3DGRUT 自身の描画より 3〜6 dB 低い。
  - 主な差は床の鏡面反射（視線依存の成分）が弱いことと、細かい粒状ノイズ。
  - 次のことは確認済み：
    - **SH は使われている。** SH0 だけにすると 26 dB まで下がる。
    - **座標変換の回転は関係ない。** ARKit 座標のまま描画しても同じ値になる。
    - **次の設定はどれも効果がなかった。** 描画の待ちを 60→400、`maxGaussiansToAccumulate=-1`、`maxIntersections`（既定 500）→512。
  - 残る差は、3DGUT のラスタライズと RTX のガウシアン・レイトレースの違いと考えている。
  - 3DGRT で学習すれば Isaac の描画に近づく可能性がある。未検証。

### つまずいた点

- **`room.usda` で参照を `def Xform "splat"` と書くと、型が Xform に上書きされる。** 何も描画されず、`setup_for_rendering` も NuRec と判定しない。型なしの `def "splat"` か `over` で参照する。
- **USD カメラに主点オフセットを入れないと、0.5〜0.9 px ずれる**（cx 959.07 / cy 721.76、1920×1440）。
  - 入れると PSNR が約 1 dB 上がった。
  - `horizontalApertureOffset = (W/2 − cx)·HA/W`、`verticalApertureOffset = (cy − H/2)·VA/H`。
- **`sortingModeHint` は zDepth（変換ツールの既定）が最良。**
  - 3DGUT を `global_z_order` で学習したモデルなので、3DGRUT の README の推奨とも一致する。
  - Isaac vs 3DGRUT の PSNR：zDepth 28.1 / 30.4 / 27.7、cameraDistance 26.2 / 28.6 / 25.4、rayHitDistance 23.7 / 27.8 / 26.1。
- 3DGRUT 公式のエクスポート（`threedgrut.export.scripts.export_usd`）も、配列は `usd_convert_gsplat` とまったく同じになる。違いは SH の `colorSpace` メタデータだけ。

## LiDAR 深度による教師あり学習

### 仕組み

- **深度画像：** `make_gs_dataset.py` が `depths_2/<stem>.png` を書き出す。
  - 形式は uint16 の mm で、images_2 と同じ解像度。0 の画素は教師なし。
  - Stray の LiDAR（256×192）のうち、信頼度が最高の画素だけを使う。
  - 深度の段差（3×3 の範囲が深度の 5% 超）は除き、さらに 1 px 収縮してから拡大する。
  - 教師ありの画素は平均 72%、最小 42%。RGB との位置合わせは目視で確認した。
- **3DGRUT への変更**（`patches/3dgrut_depth_loss.patch`）：
  - データセットが深度を読み込む。
  - `get_losses` に L1 深度ロスを追加した：`|pred_dist·ray_dir.z − z_LiDAR|`。
  - `loss.use_depth=true` のときだけ有効。重みは `loss.lambda_depth`（0.2）。
  - TensorBoard に `loss/depth_l1_m` を出す。
- **評価：** `tools/room_capture/eval_gs_depth.py`。
  - テスト 25 枚で、画像の PSNR と LiDAR に対する深度誤差を出す。
  - 写真｜描画｜LiDAR 深度｜描画深度を並べたパネルも保存する。

### 結果（テスト 25 枚）

| | ベースライン | 深度あり | 深度あり＋マージン 1.0（推奨） |
|---|---|---|---|
| 3DGRUT PSNR（写真に対して） | 29.75 | 29.21 | 29.12 |
| 深度誤差（中央値） | 10.8 cm | 0.6 cm | 0.6 cm |
| 2 cm 以内の画素 | 18% | 91% | 91% |
| 5 cm 以内の画素 | 38% | 99% | 99% |
| 表面より手前の浮遊物（5 cm または 5% 超） | 11% | 0.3% | 0.3% |
| Isaac PSNR（写真に対して）：平均 / 最低 | 25.75 / 21.4 | 24.12 / **11.3** | 24.84 / 20.7 |
| Isaac PSNR（3DGRUT に対して）：平均 | 28.15 | 26.62 | 27.15 |
| 学習時間 | 61 分 | 59 分 | 61 分 |

- **ベースラインの形状は大きく崩れている。** 床の鏡面反射を、床の下にある物体として表現していた。
- **撮影軌道から離れた視点（`overview_table_cube.jpg`、1.3 m 上方）では、深度ありのほうがきれい。**
  - ベースラインは床に大きな紫のムラが出て、天板にも緑の染みが出る。深度ありでは出ない。
  - テストビューは撮影軌道の途中から取っているので、PSNR の比較ではベースラインが有利になる。
  - ロボットのカメラは撮影軌道の外に出る。このため深度ありを推奨する。
- **残る差は Isaac 上で約 0.9 dB（写真に対して）。** 内訳はおおよそ次のとおり。
  - 約 0.6 dB：3DGRUT 自体の差。
  - 約 0.5 dB：Isaac に移したときの差が広がった分（深度ありはガウシアンが表面に沿って平たくなるためと推測、未検証）。

### フル解像度（1920×1440）で学習しても改善しない（2026-11-28）

- **条件：** `dataset.downsample_factor=1`（`depths/` は `make_gs_dataset.py` が書き出す）。
- **学習時間：** 2 時間 6 分（3.96 it/s）。
- **メモリ：** 学習中は VRAM 2.7 GB・RAM 5.5 GB に収まる。
  - 最後の LPIPS 評価だけは VRAM 不足で落ちる。チェックポイントと PLY は保存済み。
  - 評価は `tools/room_capture/eval_gs_depth.py --downsample N` で行う。
- **結果（テスト 25 枚）：**

| 評価解像度 | 半分の解像度で学習 | フル解像度で学習 |
|---|---|---|
| 960×720 | 29.16 dB | 29.23 dB |
| 1920×1440 | 28.86 dB | 28.95 dB |

- 1:1 で拡大して比べると、写真には天板の細かい木目が写っているが、どちらのモデルも同じ程度にぼける。
  - 入力の写真に細部はあるので、律速は動画の画質ではない。
  - 候補は 2 つ（未検証）：
    - カメラ姿勢・内部パラメータの誤差（再投影誤差 1.35 px、オートフォーカスによる fx の揺れ）。
    - ガウシアン数の上限（100 万個）。
- 当面は半分の解像度で学習する（速度は 2 倍、品質は同等）。

### つまずいた点：深度ありのモデルだけ Isaac でモヤが出る（`ut_in_image_margin_factor`）

- **症状：** マージン 0.1（既定）で学習した深度ありのモデルは、Isaac のテスト 10・11 で白いモヤが画面を覆った（18.5 / 11.3 dB）。3DGRUT の描画は正常だった。
- **原因：** 3DGUT と Isaac で、描画するガウシアンの範囲が違う。
  - 3DGUT は、7 つのシグマ点がすべて「画像±マージン」の外に投影されるガウシアンを描画しない。中心が画面外にある大きなガウシアンは、裾が画面にかかっていても描画されない。
    - このため、そのビューでは学習されない。
  - Isaac のレイトレースは、同じガウシアンも描画する。
  - 該当する大きなガウシアン 7,117 個を消すと、24.35 / 26.62 dB まで戻った。
  - 次の候補は試して無関係と確かめた：カメラを包むガウシアン、カメラ付近や背後のガウシアン。
- **対策：** `render.splat.ut_in_image_margin_factor=1.0` で学習する。
  - 取りこぼす大きなガウシアンは、約 1,080 個から 11〜26 個に減る。
  - 学習時間は変わらなかった。
  - この値はコンパイル時の定数なので、変えるとプラグインが再ビルドされる（数分）。
  - 評価スクリプトは、最初に読み込んだチェックポイントの値でビルドする。
- **Isaac に持っていくモデルは、深度の有無にかかわらずマージン 1.0 で学習する。**

## 次

- **G1（物理層）**：`mesh_zup.ply`（LiDAR の TSDF メッシュ）を非表示の衝突メッシュとして `room.usda` に重ねる。そのうえで P1 の PiPER セルを天板の上に配置する。
  - 深度ありのスプラットなら、メッシュとスプラットの表面が 1 cm 以内で一致する。
- Isaac に移したときの残りの差について、3DGRT（レイトレースで学習）＋深度を試す。
- 窓際の露出差を抑えるため、PPISP（3DGRUT の後処理）を試す。
- 撮影：テーブルの下と窓際をもっと丁寧に撮る。
