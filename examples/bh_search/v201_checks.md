# v201 LOWZ14空間独立性・2D平面fit安定性（探索的・事後、2026-12-23）

凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。
設計 `v201_design.md` sha256 `9220a0e38d688be14f4d747fd8c518e75b16b60981e9d978b7cabf95a2e6441d` を計算前に単独先行共有（Drive id 1WmgHkO0Bf84ypawdlNfiMtzUa1X2yBAl）。

## 空間独立性

| 標本 | n | 中心ピクセルunique (256/64/32/16) | 最近接中央値° | 対<3° | N_eff(0.5°核) |
|---|---:|---|---:|---:|---:|
| 14 | 14 | 14/14/14/12 | 2.79 | 6 | 14.00 |
| 131 | 131 | 131/123/109/78 | 1.28 | 177 | 122.94 |
| 542 | 542 | 542/512/457/312 | 1.56 | 689 | 511.49 |

14件: 対距離 min 1.26° median 34.3°、<1°対 0、<2°対 2、<5°対 9（全91対）。
N_eff感度（ガウス尺度1/2/3°）: 12.43/9.20/7.42

## 空間ブロック（single-linkage）

- thresh2.0deg: 12ブロック、サイズ [3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
- thresh3.0deg: 9ブロック、サイズ [3, 3, 2, 1, 1, 1, 1, 1, 1]
- thresh5.0deg: 6ブロック、サイズ [4, 3, 3, 2, 1, 1]

ブロック別 d中心帯（0–0.125θ）: n=1:747, n=1:-321, n=3:301, n=3:159, n=1:908, n=1:-208, n=2:245, n=1:-325, n=1:199
14件 d中心 ボイド等重み 205.1 / ブロック等重み 189.5。

## 2D平面fit安定性（dマップ）

- 格子grid_step0.5deg: 14件 const 59.9 勾配RA -10.7/° Dec -3.4/° / 131件 const 20.7
- 格子grid_step1.0deg: 14件 const 67.3 勾配RA -16.1/° Dec -1.2/° / 131件 const 21.6
- 格子grid_step2.0deg: 14件 const 30.4 勾配RA -38.1/° Dec +1.7/° / 131件 const 24.5
- 中心ピクセル除外: const 61.7
- r≤1°除外: const 55.1
- leave-one-block-out const: 51, 72, 64, 89, 63, 68, 75, 61, 66
- ブロック・ブートストラップ const sd 26.5 (p5–p95 32–118); ボイド・ブートストラップ sd 21.7
- 542件（realのみ）平面fit const 205.2

## 中心ピクセル vs 円形アパーチャ

- lowz_north_inside14: 中心ピクセルreal平均 557.4、中心ピクセルd 335.1、0–0.25°d 180.6、0.25–0.5°d 199.7
- inside131: 中心ピクセルreal平均 314.7、中心ピクセルd 99.0、0–0.25°d 77.1、0.25–0.5°d 45.9
- outside542: 中心ピクセルreal平均 187.7、0–0.25°d -14.2、0.25–0.5°d -25.0

平滑化感度（中心ピクセルreal平均、14件）: FWHM0.0°:1036, FWHM0.25°:726, FWHM0.5°:557, FWHM1.0°:438

## 銀河z分割（可用性のみ）

BOSS galaxy catalogue (DR12 combined, with z) not on disk; only randoms (position+z of random points, for selection function) and Mao void catalogue. NSA galaxy file is low-z (z~0.02-0.11), not BOSS sightlines. z-split design: fetch BOSS DR12 galaxy sample (e.g. SDSS SAS / NERSC mirror as v184), split galaxies along each void sightline into foreground (z < z_void-0.05), same-z (|dz|<=0.05), background (z > z_void+0.05) within fixed angular radius, density vs randoms, correlate with per-void d centre; fix bins/radius/weights before measuring; unobserved z ranges left unobserved, no interpolation. Not executed in v201 (availability + design only, per design).

## 留保

- exploratory/post-hoc; 14-void subset selected after seeing results
- descriptive only; no significance conversion
- N_eff is a smoothing-kernel proxy, not a formal error
- block definition (single-linkage <3deg) is descriptive
- bootstrap holds control grid fixed; control uncertainty excluded
- 542 plane fit is real-side only (no control d)
- galaxy z-split not executed; availability/design only
- v201 opens index band v201-v250
