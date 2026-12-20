# v188: 設計固定（別系統対照+MANGLE）— ACT sims前

ACT κ未開封、ACT sims未取得、Planck再測定なし（注入・幾何のみ）。凍結規則v4・13件不変。有意度・共通振幅は保留。凍結記録 `boss_design_v188_freeze.json` は単独で先に共有する。

## ⚠ .ply切断の裁定（最重要）

v187で使った .ply 8件のうち**3件が取得時に切断されていた**。原URLのHEADで正サイズを確認し、ローカル分がリモート先頭部とハッシュ一致を確かめてレジューム取得し、8件すべて完全化した（サイズ＝Content-Length、多角形行数＝ヘッダ件数）。

| ファイル | v187ローカル | 正サイズ | ヘッダ多角形 | v187実在行 |
|---|---:|---:|---:|---:|
| allsky_bright_star_mask_pix.ply | 29659136 | 423410444 | 2340757 | 切断 |
| badfield_mask_postprocess_pixs8.ply | 1830912 | 58570872 | 113334 | 切断 |
| badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply | 473778577 | 473778577 | 1292937 | 完全 |
| boss_geometry_2014_05_28.ply | 18147135 | 18147135 | 33072 | 完全 |
| boss_survey.ply | 6661 | 6661 | 19 | 完全 |
| bright_object_mask_rykoff_pix.ply | 112899 | 112899 | 425 | 完全 |
| centerpost_mask_dr12.ply | 787265 | 787265 | 3003 | 完全 |
| collision_priority_mask_dr12.ply | 30347264 | 46030141 | 191269 | 切断 |

したがって v187 のMANGLE棄却値（Δ_inj中心−19.15、受入率97.87%）は**切断マスクによる値**であり、本v188で完全ファイルにより再生成した。badfield unphot はファイル完全だが未解析のため、除外は部分集合・受入率は上限のまま。

## 対照生成（主対照）

- 候補 278609 → MANGLE後 264550（受入率 0.9495、部分除外）
- ACT253 棄却率 0.741（系統別 CMASS North 0.842, CMASS South 0.561, LOWZ North 0.877, LOWZ South 0.479）
- Planck673 棄却率 0.442
- 対照中心一覧 `boss_controls_v188.json`（各150スタック）

## 注入期待差 Δ_inj（実−対照、×10⁻⁴、検定統計量ではない）

- ACT253 Δ_inj 直接プール [-19.23, -18.44, -16.87, -14.42, -0.94, 8.47, 4.09]
- ACT253 Δ_inj 構成重み合算（設計の主値） [-19.58, -18.83, -17.23, -14.67, -1.13, 8.40, 4.05]
- 両者の差は測定valid集合（Planck共通マスク、v187慣行）外のNaN帯値によるnanmean分母の系統差。Planck673では一致する。
- ACT253 対照スタック（漏れ） [-1.68, -1.64, -1.64, -1.59, -1.48, -1.28, -1.23]
- Planck673 Δ_inj [-25.66, -24.84, -22.87, -19.93, -4.43, 7.25, 3.62]（注入参照のみ）
- 被覆率重み代替（公式ランダム画素数）ACT253 Δ_inj [-19.26, -18.41, -16.86, -14.42, -0.90, 8.54, 4.15]

### 系統別（ACT253）

| 系統 | n | 重み | Δ_inj中心 | 寄与（重み×Δ中心） | LOSO Δ中心 |
|---|---:|---:|---:|---:|---:|
| CMASS North | 72 | 0.285 | -13.88 | -3.95 | -21.85 |
| CMASS South | 99 | 0.391 | -27.72 | -10.85 | -14.35 |
| LOWZ North | 22 | 0.087 | -3.36 | -0.29 | -21.12 |
| LOWZ South | 60 | 0.237 | -18.94 | -4.49 | -19.78 |

### 系統別（Planck673、注入参照）

| 系統 | n | 重み | Δ_inj中心 | 寄与 | LOSO Δ中心 |
|---|---:|---:|---:|---:|---:|
| CMASS North | 362 | 0.538 | -24.44 | -13.15 | -27.07 |
| CMASS South | 75 | 0.111 | -28.58 | -3.19 | -25.29 |
| LOWZ North | 188 | 0.279 | -29.42 | -8.22 | -24.20 |
| LOWZ South | 48 | 0.071 | -15.53 | -1.11 | -26.44 |

## v187との比較（中心帯）

- v187 別系統（MANGLEなし） -19.19
- v187 和集合+MANGLE棄却（切断マスク） -19.15
- v188 別系統+MANGLE棄却（完全マスク） -19.23
- seedが異なるため差にはスタックのモンテカルロ誤差を含む。

## ゲート

- ply_all_complete_size_and_count: True
- acceptance_void_centre_inside_frac_1: True
- no_empty_needed_pools_act: True
- no_empty_needed_pools_planck: True
- fallback_cell_zero: True
- delta_inj_centre_negative_act: True
- delta_inj_wall_positive_act_band5: True
- composition_weighted_vs_direct_act_centre_diff_x1e4: -0.3471553978036326
- composition_weighted_equals_direct_planck: True
- act_kappa_opened: False
- act_sims_downloaded: False

## 注意

- TRUNCATION: 3 .ply files in v187 were truncated; v188 uses complete refetched files (see ply_truncation_verdict)
- MANGLE exclusion partial: badfield unphot complete but unparsed; acceptance upper bound
- occupancy-pixel footprint is not exact MANGLE acceptance geometry
- delta_inj = injection expected diff (real-control), not a test statistic; do not call it t
- wall bands 4-6 not judgement-primary; leakage footprint-sensitive
- ACT forward verification, not independent confirmation; Planck exploratory A not re-measured here
- coverage-weighted alternative weights by official random counts per NSIDE256 pixel (completeness-weighted sensitivity, not main)

実行時間 452秒。
