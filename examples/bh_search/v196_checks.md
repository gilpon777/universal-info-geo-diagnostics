# v196 v195監査・修正（探索的・事後、2026-12-22）

修正: Sample対照平均のNaN伝播バグ（下記監査節）。seed・抽選はv195と同一。
# v195 内外分割の校正と4層分解（修正版）

凍結v191無判定は不変。順位は記述のみ、有意度に換算しない。
設計 `v195_design.md` sha256 `f5da6f7fccb8ab48037e59fbef2a81bfe3370ff03807b69934328ef1254c7fa7` を計算前に単独先行共有（Drive）。
表記訂正: v193/v194 md表のSE列混在は設計§0のとおり。JSONが正。

## 観測値（Planck673、内131対外542）

| 標本 | n | A current | SE current | A separated | SE separated | c current | d中心 | t中心 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 内側 | 131 | -0.790 | 0.785 | -0.745 | 0.655 | 31.76 | 52.67 | -7.08 |
| 外側 | 542 | 0.706 | 0.229 | 0.706 | 0.250 | 4.03 | -27.76 | -30.15 |

ΔA current = -1.496、標準化 = -1.83、Δc = 27.73、Δd0 = 80.43（×10⁻⁴）。

## 校正アンサンブル（各1000回、current）

| アンサンブル | 観測ΔA | 抽選平均 | 抽選sd | 符号付%ile | 絶対値%ile | 観測標準化ΔA | 抽選sd | 符号付%ile | 絶対値%ile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 無作為131 | -1.496 | -0.010 | 0.585 | 0.4 | 98.9 | -1.83 | 0.99 | 3.6 | 93.0 |
| 連続領域131 | -1.496 | 0.101 | 0.768 | 0.7 | 97.7 | -1.83 | 1.28 | 6.5 | 80.8 |
| ACTマスク回転 | -1.496 | -0.143 | 0.701 | 2.4 | 97.4 | -1.83 | 1.11 | 6.5 | 89.3 |
| 4層構成一致131 | -1.496 | -0.210 | 0.533 | 0.9 | 99.0 | -1.83 | 0.89 | 5.0 | 94.0 |

回転版: 試行7128回・採用1000回（採用率0.140）、無回転選択137件・内側131との重なり131件。
構成一致: 内側件数{'CMASS North': 46, 'CMASS South': 42, 'LOWZ North': 14, 'LOWZ South': 29}、プール{'CMASS North': 362, 'CMASS South': 75, 'LOWZ North': 188, 'LOWZ South': 48}、抽選間平均重複率0.366。

## ACT253内 131対122（Planck側と標本共有、独立でない）

| アンサンブル | 観測ΔA | 抽選平均 | 抽選sd | 符号付%ile | 絶対値%ile | 観測標準化ΔA | 抽選sd | 符号付%ile | 絶対値%ile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 無作為131 | -1.908 | -0.005 | 0.776 | 0.9 | 98.3 | -2.62 | 1.03 | 0.9 | 98.5 |
| 4層構成一致131 | -1.908 | -0.321 | 0.737 | 1.8 | 98.1 | -2.62 | 0.98 | 1.7 | 98.3 |

## 4層分解（Planck673）

| 層 | 内n | 内A cur±SE | 外n | 外A cur±SE | 内z中央 | 外z中央 | 内θ中央 | 外θ中央 |
|---|---:|---|---:|---|---:|---:|---:|---:|
| CMASS North | 46 | -0.446±1.698 | 316 | 0.570±0.349 | 0.522 | 0.533 | 1.84 | 2.19 |
| CMASS South | 42 | -0.078±0.959 | 33 | 0.220±0.810 | 0.560 | 0.524 | 2.05 | 2.47 |
| LOWZ North | 14 | -4.373±2.925 | 174 | 0.938±0.249 | 0.370 | 0.337 | 2.52 | 4.07 |
| LOWZ South | 29 | 0.165±1.170 | 19 | -0.170±1.448 | 0.326 | 0.354 | 3.06 | 4.15 |

外側を内側構成比に再重み付けしたA current = 0.699（ESS 163）、再重み付け後ΔA = -1.489。層内z・θ分布差はJSON参照。

## 対照側分解

内側: ボイド平均中心 268.16、対照平均中心 215.49、d中心 52.67。
外側: ボイド平均中心 180.72、対照平均中心 208.47、d中心 -27.76（×10⁻⁴）。帯別はJSON。

## 感度解析

マスク侵食: 共通fsky 0.1981→0.1937、Planck A -0.981→-1.063、ACT A -0.693→-0.757（current）。
差分マップA空間ブロック再標本化: ブロック26個、sd 0.804。
空間ブロック部分集合ΔA: 抽選500回、符号付%ile 3.4、絶対値%ile 93.6。

## 留保

- 探索的・事後、多重性未補正。順位は記述のみで有意度・p値に換算しない
- 「端」=両側5%以内、「中央付近」=25–75%ile（設計で事前固定）
- 標準化ΔAの分母は形式SEの二乗和平方根。部分集合と補集合は独立でない
- 回転版は円盤被覆率によるACT253所属条件の近似
- 構成一致は4層件数のみ除去し、層内z・θ分布差は残る

## 監査（ChatGPT v195査読への回答）

- 差分マップ不一致の原因: Sample.ctrl_k_mean/ctrl_i_mean used np.mean over 150 stacks (NaN-propagating); nanmean over voids then dropped voids with any NaN control band. Overlap131: control NaN 1276/137550 per kappa channel, band0 678, voids dropped band0 103/131, band1 81, band2 64, band3 42. d0 12.77->18.23, t0 -16.87->-10.93 (x1e4); covariance identical (stack_means already nanmean); A -0.1103 (v194 stack_stats) -> -0.2961 (v195 Sample). Fix in v196: per-stack nanmean then mean over stacks, identical to stack_stats; corrected diff A in sensitivity.diff_map_block_bootstrap.
- 連続領域包含半径: 中央値28.8°、q90 86.3°、>45° 171/1000、>90° 84/1000。局所連続領域とは言えず、形状一致校正はACTマスク回転版が担う。
- 回転版n変動: 件数別percentileはJSON audit_v196.rotation_n_variation。n固定版は回転版が判定に効く場合に再実行。
- 標準化ΔA: hypot formal SE assumes subset/complement independent; they partition 673 and share the same 150 control stacks, so covariance is ignored. Standardized dA is a reference scale only; ensemble ranks of the same statistic remain descriptive calibration.
- ブロック: v195 'block swap' was random spatial-block subset selection (110-150 voids), not an explicit inside/outside block swap; renamed spatial_block_subset in v196. No swap claim stands.
- 影響範囲: All v195 Sample-based values (observed pairs, ensembles, layers, ACT253, block subset, diff bootstrap) used the buggy control mean wherever control bands had NaNs; v196 recomputes all with fix, same seed and draw sequence. v194 stack_stats values unaffected. Frozen v191 judgement unchanged (separate estimator).
