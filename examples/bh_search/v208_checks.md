# v208 対照間相関 pairwise Pearson 修正（探索的・事後、2026-12-24）

凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有（id 1jba8PDnidZ8VZwfgiVljlr1Ht2LH0zWc、sha256 `99e11ba933bbebf3dc08d0fbe5c336f3ac0b2b452a10484f97891c44db978f6f`）。
ACT/Planckは「共通の後段測定条件での比較」であり、同一マップ演算子ではない。
v206再現 d14帯0: Planck +144.8 / ACT -11.8 ×10⁻⁴。
pairwise式の直接計算との最大差: 5.62e-16。

## pairwise Pearson vs ゼロ埋め指標（v207、Pearsonではない）

| マップ | 統計量 | 範囲 | pairwise平均/中央値 | ゼロ埋め平均/中央値 | 差平均 | 最大|差| | 共通スロット中央値/最小 |
|---|---|---|---:|---:|---:|---:|---:|
| planck_unified | band0 | across131 | +0.0087/+0.0086 | +0.0083/+0.0083 | +0.0004 | 0.0329 | 122/112 |
| planck_unified | band0 | across14 | +0.0327/+0.0335 | +0.0323/+0.0331 | +0.0004 | 0.2532 | 14/12 |
| planck_unified | aperture0p5deg | across131 | +0.0127/+0.0138 | +0.0125/+0.0136 | +0.0002 | 0.0196 | 128/121 |
| planck_unified | aperture0p5deg | across14 | +0.0376/+0.0433 | +0.0375/+0.0428 | +0.0002 | 0.1806 | 14/12 |
| act_unified | band0 | across131 | +0.0045/+0.0051 | +0.0042/+0.0049 | +0.0002 | 0.0323 | 122/112 |
| act_unified | band0 | across14 | +0.0031/+0.0037 | +0.0030/+0.0036 | +0.0001 | 0.2224 | 14/12 |
| act_unified | aperture0p5deg | across131 | +0.0067/+0.0070 | +0.0066/+0.0070 | +0.0001 | 0.0165 | 128/121 |
| act_unified | aperture0p5deg | across14 | +0.0028/+0.0038 | +0.0027/+0.0038 | +0.0000 | 0.1955 | 14/12 |

## 重複数の区別（14件分）

- 完全一致した中心座標ペア数: 614
- 完全一致を1件以上含むスタックペア数: 597 / 11175（v207の597はこれ）
- 0.01°未満の中心座標ペア数: 620、0.1°未満: 841、同スロット完全一致: 169

## 被覆率

- 帯0被覆率平均/最小: 実14件 1.000/1.000、対照14件分 0.968/0.000（被覆0の割合 0.0114）
- v188 controls are drawn per centre (per system, geometric footprint draw with MANGLE acceptance/exclusion rejection, |b|x|beta| strata, theta pair-assigned per slot, bands0-6 coverage>=90% rejection at generation, post-jitter recheck; draw_act253 rejects=108391, reject_rate=0.741). Selection/rejection acts on individual centres, not whole stacks. The generation-time bands0-6 >=90% condition is not the v206/v207/v208 common-mask (PR3 cap PR4 cap ACT) band0/aperture coverage reported here, so common-mask coverage below 0.9, including 0, can occur. Real14 are LOWZ North voids inside ACT coverage, post-selected; exchangeability with control centres is not established.

## ボイドz精度の表現

- +-0.0005 is the representation width implied by 3-decimal text under nearest rounding; it is not the physical redshift measurement error of the void. Galaxy/random spacing values are from v207 (not recomputed here). v206 tol=1e-4 counts are boundary-neighbourhood counts, not boundary-equality counts.

## 留保

- exploratory/post-hoc; 14 post-selected, 117 remainder not independent
- descriptive only; correlations are not significance/p
- zero-filled metric is not Pearson; pairwise Pearson is the v208 main metric
- control independence/exchangeability not proven by this round
- ACT absence of centre excess is not proof of no signal
- void z +-0.0005 is representation width, not physical measurement error
- tol=1e-4 counts are boundary-neighbourhood, not boundary-equality
