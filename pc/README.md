# soft-aperture (PC)

Android アプリで撮影したセッション（[docs/capture-format.md](../docs/capture-format.md)）から、
多視点の画像を合焦面で位置合わせして重み付き加算し、大きな開口のボケを合成する CLI / 簡易 GUI。

## 使い方

```sh
uv run soft-aperture align  <session_dir>            # 姿勢推定（重い。結果を保存）
uv run soft-aperture render <session_dir> -D 12.5    # 合成（直径などを変えて何度でも）
uv run soft-aperture gui    <session_dir>            # 対話的なプレビュー（align の後）
uv run soft-aperture stack  <session_dir>            # 比較用: 姿勢推定なしで AF 付近を相似変換で合わせて全フレーム平均
uv run soft-aperture animate <session_dir>           # D と合焦距離を動かした動画 2 本（ffmpeg が必要）
```

`gui` は開口径 D・apodize・合焦距離・露出をスライダで変えながら低解像度で合成を確認する。
画像をクリックするとその付近の特徴点に再合焦し、瞳の図をクリックすると目標の瞳の中心が移る。
「Export」で `render` と同じフル解像度の合成を `synth_D<D>_gui.*` に書き出す。
初回は全フレームを現像して `preview_cache.npz` に保存する（2 回目以降は数秒で起動）。

出力は既定で `<session_dir>/soft_aperture/`。

| ファイル | 内容 |
|---|---|
| `alignment.npz` | 各フレームの姿勢・特徴点の逆深度・合焦面。`render` の入力 |
| `alignment.png` | 特徴点の深度、カメラ位置、フレームごとの品質、ジャイロとの比較 |
| `synth_<tag>.png` / `.json` | 合成画像（16bit sRGB、表示向き、歪み補正済み）と使った重み |
| `pupil_<tag>.png` | 視点の配置と重み、合成された瞳と目標との差 |
| `reference.png` | 基準フレーム単体（同じ現像・歪み補正） |
| `anim_D.mp4` / `anim_focus.mp4` | 標準設定（セッションの D、AF の合焦面）から D だけ・合焦距離だけを動かした往復動画（低解像度） |
| `stack.png` | `stack` の結果（等重み・全フレーム・歪み補正なし） |
| `preview_cache.npz` | `gui` / `animate` 用の低解像度キャッシュ（消してよい） |

主なオプション: `render --apodize 0.4`（瞳の縁をなだらかに）、`--focus-point u,v` / `--focus-depth mm`（再合焦）、
`align --gyro-sigma`（ジャイロの信頼度）、`--focus-distance`（AF 距離を上書きして絶対スケールを決める）。

## 処理の流れ

1. **姿勢推定**（`align.py`）: 1 枚目を基準に、各フレームの SIFT 特徴を基準と照合する。
   カメラの回転・並進と特徴点ごとの逆深度を、まとめて Levenberg–Marquardt 法で解く（逆深度は Schur 補完で消去）。
   画像だけでは「回転」と「並進」の区別が弱い（シーンの奥行き幅が狭いとき）ので、
   連続フレーム間のジャイロ積分回転を事前分布として加え、ジャイロのバイアスも同時に推定する。
   ジャイロは短期の回転、画像は長期の基準を担う。
2. **合焦面とスケール**: AF 点の近くで鮮鋭な特徴点の逆深度を合焦面とする。
   並進のスケールは画像からは決まらないので、合焦面が AF 距離（`focus_distance_diopter`）にあるとして mm に換算する。
3. **重み**（`weights.py`）: 各視点の瞳（直径 a の一様な円）を各カメラ中心に置き、その重み付き和が
   目標の瞳（直径 D）に近づくように NNLS で重みを解く。口径食は無視している。
   比較は両者をガウシアン（σ、既定 a/3、`--pupil-smooth`）でぼかしてから行う。視点どうしの隙間は重みでは埋められず、
   広がった背景のボケには低周波成分だけが効くため。隙間そのものは細い・明るい被写体の多重像として現れる。
4. **合成**（`render.py`）: 合焦面の平面ホモグラフィで各フレームを基準視点へワープし（レンズ歪みも同時に補正）、重み付きで平均する。

## 座標系

- `alignment.png` / `pupil_*.png` の画像とカメラ位置は、センサ向き（x 右・y 下）。出力画像だけ表示向きに回している。
- `--focus-point` の u,v もセンサ向きの正規化座標（`session.json` の `focus.point_normalized` と同じ）。

## 制約・未解決

- 絶対スケール（mm）は AF 距離に依存する。`focus_distance_calibration` が `APPROXIMATE` の端末では D の mm 値はその精度まで。
- 前面カメラ、`lens_distortion` の解釈（OpenCV と同じ「理想座標 → 歪んだ座標」の向きとした。逆向きより残差が小さかった）は、手元の 1 機種でしか確かめていない。
- ローリングシャッター、口径食、フォーカスブリージングは扱っていない。
