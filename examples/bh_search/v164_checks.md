# v164: PR3/PR4 共通マスクによる固定設計の再測定

共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。形式誤差は参考値のみ（p値・σ換算なし）。PR4 は 2018-like MV で PR3 と雑音独立ではない。

## 修正内容

v162 では PR4 マスクの被覆率を計算しながら、固定設計の測定は有限画素のみ（マスク外含む）だった。本版では PR3・PR4 共通有効マスクを両マップ・実測・全対照・注入形状に同じく適用し、マスク適用前後で帯別差分と A を比較する。主解析 common_t0p99（NSIDE256 被覆率≥0.99、すなわち64サブ画素すべて有効）、感度 t0.90/t0.50、補助 pr3_only/pr4_only。

- マスク: PR3/PR4 とも二値 NSIDE2048、fsky 0.671/0.670。2048 で PR3 のみ 0.00046、PR4 のみ 0.00000（PR4 マスクは PR3 マスクの部分集合）。被覆率256 相関 0.9992。
- unmasked_finite: fsky 1.0000、中心有効 441/441、全11帯被覆≥90% 441/441、空帯のあるボイド 0/441、帯平均被覆 1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000
- common_t0p99: fsky 0.6512、中心有効 404/441、全11帯被覆≥90% 128/441、空帯のあるボイド 18/441、帯平均被覆 0.924/0.927/0.930/0.933/0.938/0.939/0.941/0.937/0.927/0.895/0.843
- common_t0p90: fsky 0.6583、中心有効 405/441、全11帯被覆≥90% 148/441、空帯のあるボイド 18/441、帯平均被覆 0.932/0.935/0.938/0.940/0.946/0.947/0.949/0.945/0.935/0.903/0.851
- common_t0p50: fsky 0.6718、中心有効 414/441、全11帯被覆≥90% 190/441、空帯のあるボイド 17/441、帯平均被覆 0.943/0.948/0.953/0.955/0.961/0.962/0.963/0.960/0.949/0.917/0.865
- pr3_only_t0p99: fsky 0.6517、中心有効 404/441、全11帯被覆≥90% 128/441、空帯のあるボイド 18/441、帯平均被覆 0.924/0.927/0.930/0.933/0.939/0.940/0.942/0.938/0.928/0.896/0.844
- pr4_only_t0p99: fsky 0.6512、中心有効 404/441、全11帯被覆≥90% 128/441、空帯のあるボイド 18/441、帯平均被覆 0.924/0.927/0.930/0.933/0.938/0.939/0.941/0.937/0.927/0.895/0.843

## ゲート（マスクなし = v162 再現）

- planck_pr3_mv|abs_b_x_abs_beta_2d_stratified: diff 最大差 8.53e-14×10⁻⁴、A current 4.2882 (v162 4.2882)、A separated 3.9018 (v162 3.9018)、形状再計算−原版 最大差 1.78e-15×10⁻⁴
- planck_pr3_mv|position_theta_pair_preserving: diff 最大差 2.84e-14×10⁻⁴、A current 4.8150 (v162 4.8150)、A separated 3.8700 (v162 3.8700)、形状再計算−原版 最大差 3.55e-15×10⁻⁴
- planck_pr4_2018like_mv|abs_b_x_abs_beta_2d_stratified: diff 最大差 8.53e-14×10⁻⁴、A current 3.8117 (v162 3.8117)、A separated 3.3772 (v162 3.3772)、形状再計算−原版 最大差 1.78e-15×10⁻⁴
- planck_pr4_2018like_mv|position_theta_pair_preserving: diff 最大差 5.68e-14×10⁻⁴、A current 4.2619 (v162 4.2619)、A separated 3.4366 (v162 3.4366)、形状再計算−原版 最大差 3.55e-15×10⁻⁴

## 主解析 common_t0p99: マスク前後

### planck_pr3_mv
- abs_b_x_abs_beta_2d_stratified
  - diff 前 ×10⁻⁴ -31.55/-12.86/-14.81/-12.19/2.09/3.25/3.38/-1.01/2.24/2.41/2.32
  - diff 後 ×10⁻⁴ -22.09/-4.76/-6.39/-8.96/1.66/2.07/1.40/-3.19/-1.34/-0.49/-0.24
  - Δdiff ×10⁻⁴ 9.46/8.10/8.41/3.23/-0.42/-1.18/-1.98/-2.18/-3.58/-2.91/-2.56
  - 形状(マスク再計算−原版) ×10⁻⁴ 0.010/0.013/-0.007/-0.008/0.024/0.019/0.012/0.005/-0.003/0.006/0.009
  - A+const all11 [original_v158/current]: 4.29±1.50 → 2.59±1.38 (Δ-1.70, 形式SE参考)
  - A+const all11 [original_v158/separated]: 3.90±1.53 → 2.64±1.45 (Δ-1.26, 形式SE参考)
  - A+const all11 [masked_recomputed/current]: 4.29±1.50 → 2.62±1.37 (Δ-1.67, 形式SE参考)
  - A+const all11 [masked_recomputed/separated]: 3.90±1.53 → 2.66±1.44 (Δ-1.24, 形式SE参考)
  - joint A_centre/A_outer/const [original_v158/current]: 6.47/1.83/1.89 → 2.78/2.38/-0.47 (centre−outer 4.64 → 0.39)
  - 対照帯平均被覆 0.931/0.935/0.937/0.937/0.938/0.938/0.937/0.934/0.921/0.890/0.839、空帯割合 0.025/0.013/0.007/0.005/0.001/0.000/0.000/0.000/0.000/0.000/0.000
- position_theta_pair_preserving
  - diff 前 ×10⁻⁴ -29.95/-14.07/-16.02/-11.99/2.14/3.17/3.60/-0.85/2.37/2.38/2.05
  - diff 後 ×10⁻⁴ -20.22/-5.81/-6.93/-8.30/1.96/2.15/1.66/-3.11/-1.37/-0.44/-0.30
  - Δdiff ×10⁻⁴ 9.73/8.26/9.09/3.68/-0.18/-1.02/-1.94/-2.26/-3.74/-2.82/-2.35
  - 形状(マスク再計算−原版) ×10⁻⁴ 0.011/0.018/-0.003/-0.004/0.027/0.020/0.013/0.006/-0.002/0.006/0.010
  - A+const all11 [original_v158/current]: 4.81±1.51 → 3.47±1.41 (Δ-1.34, 形式SE参考)
  - A+const all11 [original_v158/separated]: 3.87±1.52 → 2.60±1.44 (Δ-1.27, 形式SE参考)
  - A+const all11 [masked_recomputed/current]: 4.81±1.51 → 3.50±1.40 (Δ-1.31, 形式SE参考)
  - A+const all11 [masked_recomputed/separated]: 3.87±1.52 → 2.63±1.43 (Δ-1.24, 形式SE参考)
  - joint A_centre/A_outer/const [original_v158/current]: 7.27/1.76/2.07 → 4.13/2.62/-0.36 (centre−outer 5.51 → 1.51)
  - 対照帯平均被覆 0.932/0.936/0.937/0.938/0.938/0.938/0.937/0.934/0.921/0.890/0.839、空帯割合 0.025/0.012/0.007/0.004/0.001/0.000/0.000/0.000/0.000/0.000/0.000
### planck_pr4_2018like_mv
- abs_b_x_abs_beta_2d_stratified
  - diff 前 ×10⁻⁴ -25.01/-9.70/-11.49/-11.26/2.51/3.26/3.22/-1.12/2.20/2.39/2.14
  - diff 後 ×10⁻⁴ -16.75/-2.58/-3.64/-9.18/1.92/2.29/1.34/-3.26/-1.08/-0.30/-0.27
  - Δdiff ×10⁻⁴ 8.26/7.12/7.85/2.07/-0.59/-0.97/-1.88/-2.14/-3.28/-2.69/-2.42
  - 形状(マスク再計算−原版) ×10⁻⁴ 0.010/0.013/-0.007/-0.008/0.024/0.019/0.012/0.005/-0.003/0.006/0.009
  - A+const all11 [original_v158/current]: 3.81±1.44 → 2.45±1.33 (Δ-1.36, 形式SE参考)
  - A+const all11 [original_v158/separated]: 3.38±1.47 → 2.25±1.38 (Δ-1.13, 形式SE参考)
  - A+const all11 [masked_recomputed/current]: 3.81±1.44 → 2.47±1.32 (Δ-1.34, 形式SE参考)
  - A+const all11 [masked_recomputed/separated]: 3.38±1.47 → 2.28±1.37 (Δ-1.10, 形式SE参考)
  - joint A_centre/A_outer/const [original_v158/current]: 5.52/1.80/1.68 → 2.20/2.74/-0.51 (centre−outer 3.72 → -0.53)
  - 対照帯平均被覆 0.931/0.935/0.937/0.937/0.938/0.938/0.937/0.934/0.921/0.890/0.839、空帯割合 0.025/0.013/0.007/0.005/0.001/0.000/0.000/0.000/0.000/0.000/0.000
- position_theta_pair_preserving
  - diff 前 ×10⁻⁴ -23.48/-10.74/-12.78/-11.12/2.31/3.34/3.37/-1.00/2.34/2.33/1.91
  - diff 後 ×10⁻⁴ -15.05/-3.36/-4.27/-8.64/1.96/2.54/1.51/-3.18/-1.10/-0.27/-0.31
  - Δdiff ×10⁻⁴ 8.43/7.38/8.50/2.48/-0.35/-0.80/-1.86/-2.19/-3.44/-2.61/-2.22
  - 形状(マスク再計算−原版) ×10⁻⁴ 0.011/0.018/-0.003/-0.004/0.027/0.020/0.013/0.006/-0.002/0.006/0.010
  - A+const all11 [original_v158/current]: 4.26±1.46 → 2.99±1.39 (Δ-1.27, 形式SE参考)
  - A+const all11 [original_v158/separated]: 3.44±1.46 → 2.31±1.37 (Δ-1.13, 形式SE参考)
  - A+const all11 [masked_recomputed/current]: 4.26±1.46 → 3.02±1.38 (Δ-1.24, 形式SE参考)
  - A+const all11 [masked_recomputed/separated]: 3.44±1.46 → 2.33±1.36 (Δ-1.10, 形式SE参考)
  - joint A_centre/A_outer/const [original_v158/current]: 6.10/2.04/2.03 → 3.05/2.92/-0.34 (centre−outer 4.06 → 0.14)
  - 対照帯平均被覆 0.932/0.936/0.937/0.938/0.938/0.938/0.937/0.934/0.921/0.890/0.839、空帯割合 0.025/0.012/0.007/0.004/0.001/0.000/0.000/0.000/0.000/0.000/0.000

## マスク内外のκ対比（主解析マスク、機構の確認）

- planck_pr3_mv: 内 mean 192.9×10⁻⁴ (sd 548.7)、外 mean -360.2×10⁻⁴ (sd 203.7)。内外平均差が約550×10⁻⁴あるため、実測と対照の帯被覆率の1%級の差でも diff が数×10⁻⁴動く。マスク外画素を含めたv162 以前の diff/A はこの漏れを含む。
- planck_pr4_2018like_mv: 内 mean 182.0×10⁻⁴ (sd 531.4)、外 mean -339.8×10⁻⁴ (sd 191.7)。内外平均差が約550×10⁻⁴あるため、実測と対照の帯被覆率の1%級の差でも diff が数×10⁻⁴動く。マスク外画素を含めたv162 以前の diff/A はこの漏れを含む。

## 感度・補助（A+const all11、原版形状）

| variant | map | control | A current | A separated |
|---|---|---|---|---|
| unmasked_finite | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 4.29 | 3.90 |
| unmasked_finite | planck_pr3_mv | position_theta_pair_preserving | 4.81 | 3.87 |
| unmasked_finite | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 3.81 | 3.38 |
| unmasked_finite | planck_pr4_2018like_mv | position_theta_pair_preserving | 4.26 | 3.44 |
| common_t0p99 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.59 | 2.64 |
| common_t0p99 | planck_pr3_mv | position_theta_pair_preserving | 3.47 | 2.60 |
| common_t0p99 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.45 | 2.25 |
| common_t0p99 | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.99 | 2.31 |
| common_t0p90 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.52 | 2.62 |
| common_t0p90 | planck_pr3_mv | position_theta_pair_preserving | 3.45 | 2.58 |
| common_t0p90 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.37 | 2.18 |
| common_t0p90 | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.95 | 2.24 |
| common_t0p50 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.90 | 2.84 |
| common_t0p50 | planck_pr3_mv | position_theta_pair_preserving | 3.69 | 2.81 |
| common_t0p50 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.55 | 2.21 |
| common_t0p50 | planck_pr4_2018like_mv | position_theta_pair_preserving | 3.09 | 2.27 |
| pr3_only_t0p99 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.61 | 2.66 |
| pr3_only_t0p99 | planck_pr3_mv | position_theta_pair_preserving | 3.50 | 2.62 |
| pr3_only_t0p99 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.43 | 2.25 |
| pr3_only_t0p99 | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.98 | 2.30 |
| pr4_only_t0p99 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.59 | 2.64 |
| pr4_only_t0p99 | planck_pr3_mv | position_theta_pair_preserving | 3.47 | 2.60 |
| pr4_only_t0p99 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.45 | 2.25 |
| pr4_only_t0p99 | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.99 | 2.31 |

## 注意

- 空帯のあるボイドは帯ごとに nanmean から落ちる（主解析で最内帯の有限数等は JSON real_coverage）。分離共分散の実測側は pairwise-complete 定義（complete-case 補助も JSON に記録）。
- 共通マスクは PR4 マスクの部分集合性により、t0.99 では pr4_only と一致するかどうかを JSON mask_info に記録。
- マスク適用後も PR4 は PR3 と同系統・雑音非独立であり、独立再現とは言えない。ACT フィルター応答・空間ブロック共分散は本版の範囲外（v162-A 修正2・3、未実施）。
