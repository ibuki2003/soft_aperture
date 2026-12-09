# 撮影データの形式

Android アプリ（`android/`）が 1 回の撮影ごとに書き出すデータの形式。
実装は `android/app/src/main/java/dev/fuwa/softaperture/SessionRecorder.kt`。

## 配置

```
Android/data/dev.fuwa.softaperture/files/<yyyyMMdd_HHmmss>/
├── session.json   セッション全体のメタデータ
├── frames.csv     撮影フレームごとのメタデータ
├── imu.csv        IMU の生値
├── vo.csv         映像による位置推定の各ステップ
└── NNNNN.dng      撮影画像（保存形式が JPEG なら NNNNN.jpg。下記「保存形式」）
```

取得例: `adb pull /sdcard/Android/data/dev.fuwa.softaperture/files/<dir>`

## 時刻

`*_timestamp_ns` / `timestamp_ns` はすべて `SystemClock.elapsedRealtimeNanos` 系（起動からの経過 ns）。
カメラ側がこの時刻系かは `session.json` の `timestamp_source` が `REALTIME` であることで確認する。
IMU（`SensorEvent.timestamp`）も同じ時刻系なので、そのまま突き合わせられる。

## 座標系

| 名前 | 軸 | 使う場所 |
|---|---|---|
| 端末座標系 | 縦持ちで x: 右, y: 上, z: 画面から手前 | `imu.csv`, 推定位置 |
| カメラ座標系 | 画像で x: 右, y: 下, z: 前方（被写体方向） | `vo.csv` の `residual_*` |
| 解析画像 | 解析用 YUV ストリーム（640 幅以下、4:3 に近いもの）のピクセル、センサ向きのまま | `vo.csv` の `*_px` |

推定位置は、撮影開始時点の端末座標系で表した、開始位置からのカメラの平行移動 [mm]。

## 保存形式

設定で選ぶ。RAW 非対応の端末では常に `JPEG_TONEMAP` になる。

- `RAW`: RAW_SENSOR を DngCreator でそのまま DNG にする（レンズシェーディングの GainMap を含む）。
- `RAW_BINNED`: RAW_SENSOR の同色 2×2 画素の**和**で縦横 1/2 のベイヤー配列にした DNG。値は線形のままで、BlackLevel・WhiteLevel も 4 倍で記録する。CFA 配置・色変換行列・AsShotNeutral・Orientation は記録するが、レンズシェーディングの GainMap は含まない。縮小後の画素 (x, y) は元の列 4⌊x/2⌋ + (x mod 2) + {0, 2}、行も同様の 4 画素の和で、その重心は元の座標で列 2x + 1（x 偶数）/ 2x（x 奇数）になる（行も同じ）。
- `JPEG_TONEMAP`: ISP で現像した JPEG（品質 95）。トーンカーブを `tonemap_curve` の折れ線（y = x^(1/2.2)、y 等間隔 65 点）に固定し、エッジ強調・ノイズ除去を切る。y→x の折れ線補間で線形値に戻せる。ホワイトバランスと色補正は撮影開始時の AWB ロック値で全画像共通。ISP のレンズシェーディング補正は掛かっている。8bit で白レベルの余裕はない。

## session.json

| キー | 内容 |
|---|---|
| `device` | メーカー名 + 機種名 |
| `start_wall_ms` / `start_elapsed_ns` | 開始時刻（UNIX ms / elapsedRealtime ns） |
| `camera_id`, `format` | 使用カメラと保存形式（`RAW` / `RAW_BINNED` / `JPEG_TONEMAP`） |
| `tonemap_curve` | `JPEG_TONEMAP` で使ったトーンカーブ `[[x, y], ...]`（R/G/B 共通）。指定できなかった端末では無し |
| `capture_size` | 撮影画像サイズ `[w, h]` |
| `sensor_orientation` | センサの向き [deg]。DNG の Orientation にも反映済み |
| `timestamp_source` | `REALTIME` / `UNKNOWN` |
| `focal_lengths_mm`, `apertures` | レンズの焦点距離・F 値の候補 |
| `sensor_physical_size_mm`, `pixel_array_size`, `active_array` | センサ寸法、画素配列、有効領域 `[l, t, r, b]` |
| `lens_intrinsic_calibration` | `[fx, fy, cx, cy, s]`（active array の画素単位） |
| `lens_distortion`, `lens_pose_translation`, `lens_pose_rotation` | Camera2 の値そのまま（端末が出す場合のみ） |
| `focus_distance_calibration` | AF 距離の精度区分（`UNCALIBRATED` / `APPROXIMATE` / `CALIBRATED`） |
| `physical_aperture_mm` | ガイド計算に使った物理開口径 |
| `settings` | `required_aperture_mm`, `physical_aperture_override_mm`（null 可）, `trigger_mode`, `interval_ms`, `spacing_percent`（撮影済みの最も近い位置からの距離）, `auto_stop_coverage_percent`, `max_exposure_ms`（0 で無効）, `limit_to_circle`, `boundary_margin_percent` |
| `focus` | `mode`（`continuous_locked` / `tap_af`）、タップ時は `point_normalized`（センサ正規化座標） |

Camera2 由来の値で端末が提供しないものはキーごと省略される。

## frames.csv

撮影 1 枚につき 1 行。保存が終わった順に書かれるので、`index` 順とは限らない。

| 列 | 内容 |
|---|---|
| `index`, `file` | 連番と画像ファイル名 |
| `sensor_timestamp_ns` | 露光開始時刻（`SENSOR_TIMESTAMP`） |
| `trigger_elapsed_ns` | アプリが撮影を要求した時刻 |
| `exposure_ns`, `frame_duration_ns`, `iso` | 露出時間、フレーム時間、感度 |
| `focus_distance_diopter` | 合焦距離 [1/m]。0 は ∞ |
| `focal_length_mm`, `aperture` | 焦点距離、F 値 |
| `af_state` | `CONTROL_AF_STATE` の整数値 |
| `rolling_shutter_skew_ns` | 先頭行と最終行の露光開始の差（`SENSOR_ROLLING_SHUTTER_SKEW`） |
| `ois_mode` | `LENS_OPTICAL_STABILIZATION_MODE`（0: OFF, 1: ON）。アプリは OFF を要求する |
| `est_x_mm`, `est_y_mm`, `est_z_mm` | 撮影要求時点の推定位置。`limit_to_circle` が true なら、視点中心が半径 (D − a)/2 + a·`boundary_margin_percent`/100（D: 要求開口径, a: 物理開口径）の外では撮影しない。`est_z_mm` は推定していないので常に 0 |

## imu.csv

`sensor,timestamp_ns,v0..v4`。値の個数はセンサによって異なり、余る列は空。

| `sensor` | 値 | 単位 |
|---|---|---|
| `accel` | x, y, z（重力込み） | m/s² |
| `linear_accel` | x, y, z（重力除去） | m/s² |
| `gyro` | x, y, z 軸まわりの角速度 | rad/s |
| `game_rot` | 回転ベクトル x, y, z, w（+ 端末により精度） | 無次元 |

いずれも端末座標系で、Android の `SensorEvent.values` をそのまま記録している。

## vo.csv

解析用ストリームの連続 2 フレームごとに 1 行。

| 列 | 内容 |
|---|---|
| `timestamp_ns` | フレームの時刻 |
| `points` | キーフレームから追跡できている特徴点数（上限 200） |
| `af_points` | うち AF 領域内の点数 |
| `depth_points` | うち AF 領域外で、逆距離の推定が済んだ点数 |
| `inliers` | 平行移動の推定に使った点数。0 ならこのフレームでは位置を更新していない |
| `rotation_px` | キーフレームからの回転だけで画像中心が動いた量（解析画像 px） |
| `depth_mm` | 合焦距離 Z。不明（∞ 含む）なら NaN |
| `keyframe` | 1 ならこのフレームを新しいキーフレームにした |
| `pos_x_mm`, `pos_y_mm` | このフレームでの推定位置 |

推定の手順（`VisualOdometry.kt`）:

1. 各フレームをキーフレームと直接照合する（LK）。ジャイロの相対回転から、回転だけで動いた場合の各点の位置を射影変換で予測し、実際の位置との差 `r` を平行移動による視差とする。
2. 逆距離 ρ の点では `r ≈ -ρ (fx·tx, fy·ty)` となる。AF 領域（AF 点を中心とする、解析画像短辺の 25% の正方形。連続 AF なら中央）の点は ρ = 1/Z とし、これが長さの基準になる。
3. AF 領域外の点の ρ は、求めた平行移動と観測 `r` から最小二乗で推定する。合焦面換算で 3px 分の視差を経たら推定に加える。
4. 外れ値（モデルとの差 1px 以上）を除いて t を最小二乗で求め、キーフレームの位置と姿勢（ジャイロで積算）を使って開始時点の端末座標系に直す。
5. 追跡点またはAF 領域の点がキーフレーム時の半分を切ったとき、または 3 秒経ったとき、キーフレームを取り直す。生き残った点は ρ を引き継ぐ。
