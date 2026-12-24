# v206 v205修正＋演算子統一＋ノイズ規格化（探索的・事後、2026-12-24）

凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有（id 1WYeUsMZEqAbF1KduiAe7ntOPYINAnPnj、sha256 `633052051e3d1763115422749b0d99b96cfb35742b7623f949a60c3321231123`）。

## Claudeノイズ規格化の検証（v199 per-void）

- z=d0/sd 範囲 -0.70〜+1.82、Σz²=12.4（14件、単位雑音期待14）
- 平均d0 +205.1、独立仮定SE 122.4、比 1.68。Claude主張（−0.7〜+1.8、12.4、205/122≈1.7）と一致。

## ACT/Planck統一演算子（帯0 d、×10⁻⁴）

| マップ | 14件 | 残り117件 | 131件 | 14件開口0–0.5° |
|---|---:|---:|---:|---:|
| planck_unified | +144.8 | +29.0 | +41.3 | +142.5 |
| act_unified | -11.8 | +32.5 | +27.8 | +10.7 |
| planck_v205style_l01kept | +145.1 | +29.1 | +41.5 | +142.8 |
| planck_actfilter | +144.8 | +29.0 | +41.3 | +142.5 |
| planck_no_mf | +137.0 | +21.2 | +33.6 | +133.8 |
| act_nofilter | -11.8 | +32.5 | +27.8 | +10.7 |

## 対照150スタック零分布（14件、記述のみ）

| マップ | 統計量 | 観測 | 零分布sd | (観測−零平均)/sd | 零≥観測割合 |
|---|---|---:|---:|---:|---:|
| planck_unified | band0 | +144.8 | 134.4 | +1.08 | 0.140 |
| planck_unified | aperture0p5deg | +142.5 | 103.0 | +1.38 | 0.067 |
| planck_unified | plane_const | +21.1 | 20.5 | +1.03 | 0.153 |
| act_unified | band0 | -11.8 | 83.4 | -0.14 | 0.553 |
| act_unified | aperture0p5deg | +10.7 | 69.6 | +0.15 | 0.487 |
| act_unified | plane_const | +4.9 | 14.9 | +0.33 | 0.373 |

## 境界値許容誤差再集計（cum1θ、14件）

| 幅 | tol | 銀河件数 | 銀河重み | ランダム件数 |
|---|---|---:|---:|---:|
| 0.01 | 0 | 0 | 0.00 | 0 |
| 0.01 | 1e-09 | 0 | 0.00 | 0 |
| 0.01 | 1e-06 | 0 | 0.00 | 7 |
| 0.01 | 0.0001 | 22 | 22.00 | 925 |
| 0.02 | 0 | 0 | 0.00 | 0 |
| 0.02 | 1e-09 | 0 | 0.00 | 0 |
| 0.02 | 1e-06 | 0 | 0.00 | 7 |
| 0.02 | 0.0001 | 28 | 28.00 | 872 |
| 0.03 | 0 | 0 | 0.00 | 0 |
| 0.03 | 1e-09 | 0 | 0.00 | 0 |
| 0.03 | 1e-06 | 0 | 0.00 | 13 |
| 0.03 | 0.0001 | 17 | 18.98 | 868 |
| 0.05 | 0 | 0 | 0.00 | 0 |
| 0.05 | 1e-09 | 0 | 0.00 | 0 |
| 0.05 | 1e-06 | 0 | 0.00 | 6 |
| 0.05 | 0.0001 | 17 | 17.06 | 953 |

狭同zは |Δz|<0.02 に統一。直接集計−ビン合算（件数・重み・期待数）はJSON参照。

## 留保

- exploratory/post-hoc; 14 post-selected, 117 remainder not independent
- descriptive only; null ranks/sd ratios are not significance/p
- control stacks treated as exchangeable draws; independence not proven
- ACT absence of centre excess is not proof of no signal; operator sensitivities remain
- boundary recount cum1theta angle-inclusive; v205 annulus cum1 = ann0+ann1 boundary-angle convention differs negligibly
