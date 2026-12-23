# v203 joint bootstrap厳密版・銀河カタログ品質確認（探索的・事後、2026-12-24）

凍結v191無判定は不変。記述のみ、有意度に換算しない。単位 ×10⁻⁴。
設計 `v203_design.md` sha256 `9ef5cbb3b697d4299052b68c5905879a304c213e928a1bda52c743f140cde1b1` を計算前に単独先行共有（Drive id 1y0Pm4fLUQ-m6tgGO98-u2z-cRmgZXClo）。

## 修正点
v202のjointは近似方式（ブロック抽選後のペア差分に14件全体の対照スタック変動を加減）。v203は `stack_grids[stack,void,y,x]` を保持し、同一ブロックidxs・同一スタックpick_sで対照を直接再集計する厳密版。近似版も同一抽選で併記。抽選列はv202と同一（rng_ctrl=20261225、対照スタック・ブートストラップ消費後にjoint）。

## joint bootstrap（14件、1°格子、平面fit const）

- base const（ペア、ボイド別150平均→ボイド平均） 67.15（残差RMS 135）。厳密版の恒等抽選const 67.27 はスタック内ボイド平均→スタック平均（v201方式）のbaseと一致。差 +0.13 は対照グリッドのNaNセルの平均順序のみによる。
- ブロックjoint sd: 近似 29.29（mean 68.5, p5–p95 24–120） → 厳密 29.46（mean 68.6, p5–p95 24–120）
- 反復ごとの厳密−近似: mean +0.07、sd 2.01、範囲 -8.9〜+8.0、近似–厳密相関 0.998
- ボイドjoint（感度）sd: 近似 23.54 → 厳密 23.62
- 対照スタック・ブートストラップ（実測固定）sd 1.98（v202照合用）

## 銀河カタログ品質（z分割は未実行）

| ファイル | 件数 | z中央値 | 標準z範囲内 | z負/1超 | 重み組合せ有限 |
|---|---:|---:|---:|---|---|
| galaxy_DR12v5_LOWZ_North | 317,780 | 0.308 | 248,237 (78.1%) | 2/0 | yes |
| galaxy_DR12v5_LOWZ_South | 145,264 | 0.305 | 113,525 (78.2%) | 4/0 | yes |
| galaxy_DR12v5_CMASS_North | 618,806 | 0.541 | 568,776 (91.9%) | 60/7 | yes |
| galaxy_DR12v5_CMASS_South | 230,831 | 0.540 | 208,426 (90.3%) | 55/2 | yes |

合計 1,312,681 件。宣言行数=実読込行数、inventory.jsonの件数・列・z中央値と一致（JSON参照）。
ランダム4系統のZ列有無: random0_DR12v5_LOWZ_North=あり, random0_DR12v5_LOWZ_South=あり, random0_DR12v5_CMASS_North=あり, random0_DR12v5_CMASS_South=あり。

設計で固定すべき点（測定前に）:
- fix z handling before measuring: standard range cut (LOWZ 0.15-0.43 / CMASS 0.43-0.70) vs relative split only; raw z has negative and >1 outliers
- fix weight: WEIGHT_SYSTOT*(WEIGHT_CP+WEIGHT_NOZ) is the usual combination; WEIGHT_FKP usually excluded from density estimation
- foreground z<z_void-0.05 / same |dz|<=0.05 / background z>z_void+0.05 widths, angular radius, target sample (14 / remaining 117 / 131) fixed before measuring; 14 is post-hoc subset, 117 is not independent validation
- random catalogue correction for selection function; random Z column presence recorded above
- do not interpolate unobserved z ranges; frozen v191 unchanged

## 留保

- exploratory/post-hoc; 14-void subset selected after seeing results
- descriptive only; no significance conversion
- plane fit resid RMS large; const is not a confirmed uniform component
- block definition (single-linkage <3deg) is descriptive
- control stacks treated as independent draws
- galaxy z-split not executed; quality/design readiness only
