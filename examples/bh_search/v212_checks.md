# v212 正準順序B再計算（探索的・事後、2026-12-27）

凍結v191無判定不変。記述のみ（超過割合・sd比を有意度・p値・σへ変換しない）。主条件はB（中心先行）、A・平坦平均・感度は併記で置き換えに使わない。既存ローカル地図・対照のみ、取得・simなし。仕様 `v212_design_memo.md` §3（sha256 `837df742d8588209aab66629c2a91d47f0385e82d06ec57474c25c49aaaaf0a1`）。

G2a旧値再現: **合格**（許容差 観測/null 0.01、const 0.05、単位×10⁻⁴）。

| マップ | 対象 | 新値 | 旧v206値 | 差 |
|---|---|---:|---:|---:|
| planck_unified | band0_observed_B | +144.829 | +144.829 | -0.0000 |
| planck_unified | aperture_observed_B | +142.496 | +142.496 | -0.0000 |
| planck_unified | plane_const_observed | +21.129 | +21.129 | +0.0000 |
| planck_unified | band0_null_A (150件) | max|差| 0.0000 | — | 平均差 +0.0000 |
| planck_unified | aperture_null_A (150件) | max|差| 0.0000 | — | 平均差 +0.0000 |
| planck_unified | plane_const_null (150件) | max|差| 0.0000 | — | 平均差 +0.0000 |
| act_unified | band0_observed_B | -11.843 | -11.843 | +0.0000 |
| act_unified | aperture_observed_B | +10.726 | +10.726 | -0.0000 |
| act_unified | plane_const_observed | +4.925 | +4.925 | +0.0000 |
| act_unified | band0_null_A (150件) | max|差| 0.0000 | — | 平均差 +0.0000 |
| act_unified | aperture_null_A (150件) | max|差| 0.0000 | — | 平均差 -0.0000 |
| act_unified | plane_const_null (150件) | max|差| 0.0000 | — | 平均差 +0.0000 |

## 14件 主表（×10⁻⁴）

| マップ | 統計量 | d_B（主） | d_A | d_flat | null_B sd | null_B≥d_B | null_A sd | null_A≥d_A | 欠損セル |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| planck_unified | band0 | +144.8 | +144.7 | +144.7 | 134.3 | 21/150 | 134.4 | 21/150 | 24 |
| planck_unified | aperture0p5deg | +142.5 | +142.5 | +142.4 | 103.0 | 10/150 | 103.0 | 10/150 | 11 |
| planck_unified | band0_minus_band2 | +42.5 | +42.2 | +42.3 | 127.7 | 53/150 | 127.6 | 53/150 | 24 |
| planck_unified | band1 | +145.7 | +145.8 | +145.7 | 81.5 | 5/150 | 81.6 | 5/150 | 10 |
| planck_unified | band2 | +102.8 | +102.9 | +102.9 | 59.4 | 4/150 | 59.4 | 4/150 | 5 |
| planck_unified | band3 | +103.3 | +103.4 | +103.4 | 44.8 | 1/150 | 44.8 | 1/150 | 3 |
| planck_unified | band4 | -2.4 | -2.4 | -2.4 | 24.6 | 74/150 | 24.6 | 74/150 | 0 |
| planck_unified | band5 | +7.1 | +7.1 | +7.1 | 20.2 | 52/150 | 20.2 | 52/150 | 0 |
| planck_unified | band6 | +6.1 | +6.1 | +6.1 | 18.0 | 56/150 | 18.0 | 56/150 | 0 |
| planck_unified | plane_const（凍結演算子） | +21.1 | — | — | 20.5 | 23/150 | — | — | — |
| act_unified | band0 | -11.8 | -12.0 | -11.9 | 83.5 | 83/150 | 83.4 | 83/150 | 24 |
| act_unified | aperture0p5deg | +10.7 | +10.7 | +10.7 | 69.6 | 73/150 | 69.6 | 73/150 | 11 |
| act_unified | band0_minus_band2 | +3.0 | +3.0 | +3.1 | 73.6 | 74/150 | 73.5 | 74/150 | 24 |
| act_unified | band1 | +42.8 | +42.7 | +42.7 | 63.0 | 38/150 | 63.0 | 38/150 | 10 |
| act_unified | band2 | -15.1 | -15.1 | -15.1 | 41.8 | 102/150 | 41.8 | 102/150 | 5 |
| act_unified | band3 | -4.4 | -4.5 | -4.5 | 30.5 | 89/150 | 30.6 | 89/150 | 3 |
| act_unified | band4 | +27.8 | +27.8 | +27.8 | 17.8 | 9/150 | 17.8 | 9/150 | 0 |
| act_unified | band5 | -5.7 | -5.7 | -5.7 | 13.9 | 94/150 | 13.9 | 94/150 | 0 |
| act_unified | band6 | -5.5 | -5.5 | -5.5 | 12.5 | 99/150 | 12.5 | 99/150 | 0 |
| act_unified | plane_const（凍結演算子） | +4.9 | — | — | 14.9 | 56/150 | — | — | — |

## 14件 欠損感度（帯0・開口、×10⁻⁴、記述限定）

| マップ | 統計量 | 感度 | 使用数 | d_B | null_B sd | null_B≥d_B |
|---|---|---|---:|---:|---:|---:|
| planck_unified | band0 | 完全スタックのみ | 126 stacks | +144.3 | 130.0 | 17/126 |
| planck_unified | band0 | 欠損スロット全除外 | 7 slots | +167.0 | 165.1 | 22/150 |
| planck_unified | aperture0p5deg | 完全スタックのみ | 139 stacks | +141.2 | 103.1 | 10/139 |
| planck_unified | aperture0p5deg | 欠損スロット全除外 | 12 slots | +111.2 | 105.2 | 20/150 |
| act_unified | band0 | 完全スタックのみ | 126 stacks | -10.0 | 81.6 | 68/126 |
| act_unified | band0 | 欠損スロット全除外 | 7 slots | +72.2 | 114.1 | 46/150 |
| act_unified | aperture0p5deg | 完全スタックのみ | 139 stacks | +10.2 | 69.4 | 67/139 |
| act_unified | aperture0p5deg | 欠損スロット全除外 | 12 slots | +20.0 | 75.9 | 63/150 |

## 117件・131件（帯0・開口、d_B、×10⁻⁴）

| マップ | 部分集合 | 帯0 d_B | 帯0 null_B sd | 開口 d_B | 開口 null_B sd |
|---|---|---:|---:|---:|---:|
| planck_unified | remaining117 | +29.0 | 43.9 | +25.4 | 29.8 |
| planck_unified | overlap131 | +41.3 | 41.1 | +37.9 | 28.3 |
| act_unified | remaining117 | +32.5 | 32.3 | +25.5 | 22.8 |
| act_unified | overlap131 | +27.8 | 30.6 | +23.9 | 22.5 |

## 欠損・被覆（14件）

- 対照欠損セル: 帯0 24/2100、開口 11/2100、実14件欠損 帯0 0・開口 0。
- 完全スタック: 帯0 126、開口 139（/150）。欠損のあるスロット: 帯0 7、開口 2（/14）。
- 対照被覆（帯0）平均 0.968、部分被覆割合 0.060。部分被覆セルは被覆率によらず等重み（主条件）。

## 読み方と留保

- 主記述はB。旧観測値はもともとBであり、作り直したのはnull側。A・感度との差は順序・欠損処理への依存の記述であり、結果を見て主条件を切り替えない。
- 表A（実地図・位置方向）の分布であり、将来の表B（sim方向）と合算しない。対照150スタックは独立標本ではない（v207/v208）。
- 共通の後段測定条件での比較であり、Planck/ACTの伝達関数は同一ではない。
- exploratory/post-hoc; 14 post-selected, 117 remainder not independent
- descriptive only; exceedance fractions/sd ratios are not significance/p/sigma; common amplitude withheld
- control stacks are not independent (centre reuse, pixel overlap v207/v208); null width is descriptive under dependence
- partial-coverage cells enter with equal weight when coverage>0; missing (coverage 0) is the extreme case of that weighting
- B null slot composition varies by stack when cells are missing; finite-slot counts saved per null value; complete-stack and missing-slot sensitivities alongside, not replacements
- common downstream conditions comparison; Planck/ACT upstream transfer functions differ
- main condition B fixed in advance; do not switch to A/flat/sensitivity after seeing values
