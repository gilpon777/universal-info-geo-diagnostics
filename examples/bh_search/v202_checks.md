# v202 v201ブートストラップ対応修正・平滑化ペア比較・残り117件（探索的・事後、2026-12-24）

凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。
設計 `v202_design.md` sha256 `6f7b9237d9af17d8c1a702ad8aeb48d4a5f191ab310c87b1adda60d433b21f90` を計算前に単独先行共有（Drive id 1LSZPvJ20jQvm457-X2GPFHg0j4akecfs）。

## 修正点
v201は実測側のみ再標本化し対照マップ固定。v202はボイド別対照グリッド（150スタック平均）を実測と同一idxsで再集計するペア方式。旧方式も同一seed・同一抽選で併記。

## 平面fit const とブートストラップ（14件、1°格子）

- base const: 旧方式 67.3 / ペア 67.1（残差RMS ペア 135）
- ブロック・ブートストラップ sd: 旧 26.5 (p5–p95 32–118) → ペア 29.3 (p5–p95 24–121)
- ボイド・ブートストラップ sd: 旧 21.7 → ペア 23.1
- leave-one-block-out const（旧→ペア）: 51→53, 72→74, 64→54, 89→91, 63→62, 68→69, 75→78, 61→62, 66→66
- 対照スタック不確かさ（実測固定）: スタック別const sd 25.1、平均の尺度 sd/√150 2.05、対照スタック・ブートストラップ sd 1.98
- joint（ブロックペア＋対照スタック）sd 29.3

## 14 / 残り117 / 131 比較（同一演算子）

| 標本 | 中心ピクセルd | 平面fit const(1°) | θ中心帯d |
|---|---:|---:|---:|
| 14 | 335.1 | 67.1 | 205.1 |
| 残り117 | 70.7 | 16.2 | 34.4 |
| 131 | 99.0 | 21.7 | 52.7 |

格子間隔別 const（ペア）: grid_step0.5deg: 14件59.8/117件16.1/131件20.8; grid_step1.0deg: 14件67.1/117件16.2/131件21.7; grid_step2.0deg: 14件30.2/117件24.0/131件24.6

## 平滑化感度（ペア、中心ピクセル）

| FWHM | 14実測 | 14対照 | 14差 | 14対照スタックsd | 117差 | 131差 | 14アパーチャ0–0.25°d |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0° | 1036 | 198 | 839 | 547 | 273 | 333 | 167 |
| 0.25° | 726 | 201 | 525 | 294 | 158 | 198 | 161 |
| 0.5° | 557 | 222 | 335 | 151 | 71 | 99 | 181 |
| 1.0° | 438 | 236 | 202 | 67 | 38 | 56 | 181 |

## 銀河カタログ可用性

手元にBOSS銀河カタログなし（ランダムのみ）。2026-12-24確認: NERSCミラー `portal.nersc.gov/project/cosmo/data/sdss/dr12/boss/lss/` に galaxy_DR12v5_LOWZ_North.fits.gz 等10件が一覧に存在（HTTP200、未ダウンロード）。z分割は未実行。

## 留保

- exploratory/post-hoc; 14-void subset selected after seeing results
- 117 is remainder of same 131, not independent pre-registered validation
- descriptive only; no significance conversion
- plane fit resid RMS large; const is not a confirmed uniform component
- block definition (single-linkage <3deg) is descriptive
- control stacks treated as independent for stack-uncertainty scale
- galaxy z-split not executed; availability only, nothing downloaded
