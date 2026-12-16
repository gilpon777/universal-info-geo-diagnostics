# v165: ACTサブセット96ボイド — κ絶対値相関と差ベクトル共有構造の起源

共有なし。κ有意度は出さない（p値・σ換算なし、分布は記述のみ）。凍結規則v4・13件ラベル不変。v162探索的サブセット設計をそのまま再現（中心ACT有効96ボイド、対照は同じ方式・seedで引き直し、赤道座標、ACT有効画素のみ、3マップ同一条件）。

## ゲート（abs_b_x_abs_beta_2d_stratified）

- diffベクトル v162との最大差 ×10⁻⁴: act_dr6_baseline 1.95e-14 / planck_pr3_mv_equatorial 2.56e-13 / planck_pr4_2018like_mv_equatorial 2.27e-13
- diff相関: act_vs_pr3 r=0.88, act_vs_pr4 r=0.77, pr3_vs_pr4 r=0.96（傾き ACT/PR3 0.65、ACT/PR4 0.66）

## ゲート（position_theta_pair_preserving）

- diffベクトル v162との最大差 ×10⁻⁴: act_dr6_baseline 1.78e-14 / planck_pr3_mv_equatorial 2.27e-13 / planck_pr4_2018like_mv_equatorial 2.27e-13
- diff相関: act_vs_pr3 r=0.89, act_vs_pr4 r=0.76, pr3_vs_pr4 r=0.96（傾き ACT/PR3 0.68、ACT/PR4 0.67）

## 1. 絶対値の平均プロファイル（11帯、×10⁻⁴）

### abs_b_x_abs_beta_2d_stratified
- act_dr6_baseline 実測 -7.99/20.70/28.14/7.25/20.65/19.39/10.01/8.87/13.14/10.94/10.82、対照中心 17.86/15.00/14.65/14.35/13.91/12.64/13.21/12.28/11.96/12.16/10.72
- planck_pr3_mv_equatorial 実測 216.40/245.67/259.16/223.08/255.10/247.22/232.96/223.86/223.97/233.85/222.37、対照中心 236.21/233.64/234.42/236.71/236.80/235.38/234.70/231.94/229.23/227.45/225.93
- planck_pr4_2018like_mv_equatorial 実測 217.03/233.57/243.77/206.41/240.74/234.32/219.03/212.40/214.41/220.86/211.18、対照中心 226.43/223.83/223.39/224.33/224.19/223.02/222.57/219.67/217.71/215.76/213.36
- real プロファイル相関: act_vs_pr3 r=0.88（detrend 0.93、中心4 0.96、外側7 0.88）, act_vs_pr4 r=0.75（detrend 0.85、中心4 0.79、外側7 0.92）, pr3_vs_pr4 r=0.95（detrend 0.96、中心4 0.92、外側7 1.00）
- control_centre プロファイル相関: act_vs_pr3 r=0.72（detrend -0.07、中心4 0.30、外側7 0.90）, act_vs_pr4 r=0.85（detrend -0.03、中心4 0.92、外側7 0.91）, pr3_vs_pr4 r=0.97（detrend 0.98、中心4 0.61、外側7 1.00）
- diff プロファイル相関: act_vs_pr3 r=0.88（detrend 0.92、中心4 0.94、外側7 0.81）, act_vs_pr4 r=0.77（detrend 0.83、中心4 0.79、外側7 0.87）, pr3_vs_pr4 r=0.96（detrend 0.97、中心4 0.95、外側7 0.99）
- detrend後RMS ×10⁻⁴: real 8.94/13.77/11.53; control_centre 0.45/2.41/1.87; diff 9.25/13.20/11.24

### position_theta_pair_preserving
- act_dr6_baseline 実測 -7.99/20.70/28.14/7.25/20.65/19.39/10.01/8.87/13.14/10.94/10.82、対照中心 20.39/16.81/15.11/14.86/13.97/12.77/13.54/12.02/11.82/12.43/10.57
- planck_pr3_mv_equatorial 実測 216.40/245.67/259.16/223.08/255.10/247.22/232.96/223.86/223.97/233.85/222.37、対照中心 240.14/236.46/237.64/239.22/236.88/236.02/234.98/231.67/229.15/227.59/225.75
- planck_pr4_2018like_mv_equatorial 実測 217.03/233.57/243.77/206.41/240.74/234.32/219.03/212.40/214.41/220.86/211.18、対照中心 228.92/225.04/225.15/226.78/224.03/223.23/222.77/219.50/217.66/216.01/213.16
- real プロファイル相関: act_vs_pr3 r=0.88（detrend 0.93、中心4 0.96、外側7 0.88）, act_vs_pr4 r=0.75（detrend 0.85、中心4 0.79、外側7 0.92）, pr3_vs_pr4 r=0.95（detrend 0.96、中心4 0.92、外側7 1.00）
- control_centre プロファイル相関: act_vs_pr3 r=0.79（detrend -0.47、中心4 0.47、外側7 0.86）, act_vs_pr4 r=0.85（detrend -0.35、中心4 0.75、外側7 0.89）, pr3_vs_pr4 r=0.99（detrend 0.98、中心4 0.93、外側7 0.99）
- diff プロファイル相関: act_vs_pr3 r=0.89（detrend 0.91、中心4 0.94、外側7 0.79）, act_vs_pr4 r=0.76（detrend 0.81、中心4 0.77、外側7 0.86）, pr3_vs_pr4 r=0.96（detrend 0.96、中心4 0.94、外側7 0.99）
- detrend後RMS ×10⁻⁴: real 8.94/13.77/11.53; control_centre 0.75/2.13/1.79; diff 9.50/13.26/11.55

## 2. 中心ごとのκ絶対値相関（マップ間）

- 画素レベル（ACT有効画素）: act_vs_pr3 r=0.48, act_vs_pr4 r=0.49, pr3_vs_pr4 r=0.92
- real_96: act_vs_pr3 帯別中央値 r=0.52、帯平均除去pooled r=0.53、中心平均除去pooled r=0.53, act_vs_pr4 帯別中央値 r=0.57、帯平均除去pooled r=0.57、中心平均除去pooled r=0.57, pr3_vs_pr4 帯別中央値 r=0.97、帯平均除去pooled r=0.95、中心平均除去pooled r=0.95
- control_positions_abs_b_x_abs_beta_2d_stratified: act_vs_pr3 帯別中央値 r=0.50、帯平均除去pooled r=0.52、中心平均除去pooled r=0.52, act_vs_pr4 帯別中央値 r=0.52、帯平均除去pooled r=0.54、中心平均除去pooled r=0.54, pr3_vs_pr4 帯別中央値 r=0.96、帯平均除去pooled r=0.93、中心平均除去pooled r=0.93
- control_positions_position_theta_pair_preserving: act_vs_pr3 帯別中央値 r=0.50、帯平均除去pooled r=0.51、中心平均除去pooled r=0.52, act_vs_pr4 帯別中央値 r=0.52、帯平均除去pooled r=0.54、中心平均除去pooled r=0.54, pr3_vs_pr4 帯別中央値 r=0.96、帯平均除去pooled r=0.93、中心平均除去pooled r=0.93

## 3. diff共分散の分解（帯空間、×10⁻⁸）

### abs_b_x_abs_beta_2d_stratified
- act_vs_pr3: Cov(diff)=113.3 = 実測×実測 0.98 − 実測×対照 0.01 − 対照×実測 0.01 + 対照×対照 0.04（割合）
- act_vs_pr4: Cov(diff)=84.2 = 実測×実測 0.98 − 実測×対照 -0.01 − 対照×実測 0.06 + 対照×対照 0.07（割合）
- pr3_vs_pr4: Cov(diff)=143.1 = 実測×実測 1.14 − 実測×対照 0.12 − 対照×実測 0.12 + 対照×対照 0.10（割合）

### position_theta_pair_preserving
- act_vs_pr3: Cov(diff)=121.1 = 実測×実測 0.91 − 実測×対照 -0.01 − 対照×実測 0.00 + 対照×対照 0.08（割合）
- act_vs_pr4: Cov(diff)=89.9 = 実測×実測 0.92 − 実測×対照 -0.04 − 対照×実測 0.07 + 対照×対照 0.11（割合）
- pr3_vs_pr4: Cov(diff)=147.9 = 実測×実測 1.10 − 実測×対照 0.11 − 対照×実測 0.14 + 対照×対照 0.14（割合）

## 4. 対照スタックのプロファイル振動

### abs_b_x_abs_beta_2d_stratified
- act_dr6_baseline detrend RMS ×10⁻⁴: 実測平均 8.94、diff 9.25、対照スタック平均プロファイル 中央値 5.71（IQR 4.42–7.37、最大 12.85）、スタック−中心 中央値 5.67
- planck_pr3_mv_equatorial detrend RMS ×10⁻⁴: 実測平均 13.77、diff 13.20、対照スタック平均プロファイル 中央値 10.78（IQR 7.95–12.98、最大 20.03）、スタック−中心 中央値 10.16
- planck_pr4_2018like_mv_equatorial detrend RMS ×10⁻⁴: 実測平均 11.53、diff 11.24、対照スタック平均プロファイル 中央値 9.73（IQR 7.61–12.39、最大 23.04）、スタック−中心 中央値 9.66
- act_vs_pr3 スタックごとプロファイル相関 中央値: 生 0.59、detrend 0.59、中心からの偏差 0.57（IQR 0.26–0.78）；偏差共分散の行列相関 0.47
- act_vs_pr4 スタックごとプロファイル相関 中央値: 生 0.58、detrend 0.54、中心からの偏差 0.58（IQR 0.23–0.83）；偏差共分散の行列相関 0.48
- pr3_vs_pr4 スタックごとプロファイル相関 中央値: 生 0.96、detrend 0.94、中心からの偏差 0.95（IQR 0.89–0.98）；偏差共分散の行列相関 0.97

### position_theta_pair_preserving
- act_dr6_baseline detrend RMS ×10⁻⁴: 実測平均 8.94、diff 9.50、対照スタック平均プロファイル 中央値 5.70（IQR 4.30–7.40、最大 14.14）、スタック−中心 中央値 5.69
- planck_pr3_mv_equatorial detrend RMS ×10⁻⁴: 実測平均 13.77、diff 13.26、対照スタック平均プロファイル 中央値 9.98（IQR 7.80–12.90、最大 25.00）、スタック−中心 中央値 9.71
- planck_pr4_2018like_mv_equatorial detrend RMS ×10⁻⁴: 実測平均 11.53、diff 11.55、対照スタック平均プロファイル 中央値 9.53（IQR 7.42–12.24、最大 23.13）、スタック−中心 中央値 9.33
- act_vs_pr3 スタックごとプロファイル相関 中央値: 生 0.64、detrend 0.52、中心からの偏差 0.59（IQR 0.22–0.80）；偏差共分散の行列相関 0.47
- act_vs_pr4 スタックごとプロファイル相関 中央値: 生 0.64、detrend 0.53、中心からの偏差 0.58（IQR 0.20–0.83）；偏差共分散の行列相関 0.45
- pr3_vs_pr4 スタックごとプロファイル相関 中央値: 生 0.96、detrend 0.95、中心からの偏差 0.95（IQR 0.91–0.98）；偏差共分散の行列相関 0.97

## 5. 分割半分（96ボイド、200回ランダム分割、diff相関中央値）

### abs_b_x_abs_beta_2d_stratified
- act 半分vs半分 r=0.31（IQR -0.06–0.57）、detrend r=0.48
- pr3 半分vs半分 r=0.02（IQR -0.27–0.30）、detrend r=0.22
- pr4 半分vs半分 r=-0.13（IQR -0.36–0.22）、detrend r=0.09
- act_pr3 同じ半分 r=0.73、反対の半分 r=0.25；detrend 同じ 0.77、反対 0.41
- act_pr4 同じ半分 r=0.68、反対の半分 r=0.15；detrend 同じ 0.72、反対 0.31
- pr3_pr4 同じ半分 r=0.96、反対の半分 r=-0.04；detrend 同じ 0.96、反対 0.15

### position_theta_pair_preserving
- act 半分vs半分 r=0.41（IQR 0.00–0.63）、detrend r=0.51
- pr3 半分vs半分 r=-0.00（IQR -0.22–0.23）、detrend r=0.21
- pr4 半分vs半分 r=-0.07（IQR -0.33–0.14）、detrend r=0.12
- act_pr3 同じ半分 r=0.72、反対の半分 r=0.30；detrend 同じ 0.78、反対 0.44
- act_pr4 同じ半分 r=0.66、反対の半分 r=0.21；detrend 同じ 0.72、反対 0.36
- pr3_pr4 同じ半分 r=0.96、反対の半分 r=-0.03；detrend 同じ 0.96、反対 0.16

## 6. 幾何（カバー率・平均Dec・重心z）の回帰

### abs_b_x_abs_beta_2d_stratified
- カバー率差（実測−対照）: 0.02/0.03/0.04/0.04/0.02/0.01/0.01/0.01/-0.00/-0.00/0.00
- 平均Dec差（度）: -0.13/-0.12/-0.12/-0.11/-0.07/0.03/0.01/-0.04/0.04/-0.03/0.03
- act_dr6_baseline diffと幾何差の相関: カバー 0.04、平均Dec 0.20、重心z 0.20
- planck_pr3_mv_equatorial diffと幾何差の相関: カバー 0.21、平均Dec -0.06、重心z -0.06
- planck_pr4_2018like_mv_equatorial diffと幾何差の相関: カバー 0.14、平均Dec -0.06、重心z -0.06
- const_plus_coverage_diff: act_dr6_baseline R²=0.00, planck_pr3_mv_equatorial R²=0.04, planck_pr4_2018like_mv_equatorial R²=0.02、残差相関 act_vs_pr3 r=0.89, act_vs_pr4 r=0.77, pr3_vs_pr4 r=0.96
- const_plus_coverage_and_dec_diff: act_dr6_baseline R²=0.24, planck_pr3_mv_equatorial R²=0.11, planck_pr4_2018like_mv_equatorial R²=0.04、残差相関 act_vs_pr3 r=0.91, act_vs_pr4 r=0.81, pr3_vs_pr4 r=0.97

### position_theta_pair_preserving
- カバー率差（実測−対照）: 0.02/0.04/0.04/0.04/0.03/0.02/0.02/0.01/-0.00/0.00/0.00
- 平均Dec差（度）: -0.11/-0.11/-0.11/-0.10/-0.05/0.05/0.02/-0.02/0.04/-0.04/-0.01
- act_dr6_baseline diffと幾何差の相関: カバー 0.05、平均Dec 0.26、重心z 0.25
- planck_pr3_mv_equatorial diffと幾何差の相関: カバー 0.15、平均Dec 0.07、重心z 0.07
- planck_pr4_2018like_mv_equatorial diffと幾何差の相関: カバー 0.09、平均Dec 0.04、重心z 0.04
- const_plus_coverage_diff: act_dr6_baseline R²=0.00, planck_pr3_mv_equatorial R²=0.02, planck_pr4_2018like_mv_equatorial R²=0.01、残差相関 act_vs_pr3 r=0.89, act_vs_pr4 r=0.76, pr3_vs_pr4 r=0.96
- const_plus_coverage_and_dec_diff: act_dr6_baseline R²=0.19, planck_pr3_mv_equatorial R²=0.10, planck_pr4_2018like_mv_equatorial R²=0.04、残差相関 act_vs_pr3 r=0.89, act_vs_pr4 r=0.78, pr3_vs_pr4 r=0.96

## 7. 影響・テンプレート残差・有効自由度

### abs_b_x_abs_beta_2d_stratified
- leave-one-out diff相関の範囲: act_vs_pr3 0.79–0.92, act_vs_pr4 0.65–0.87, pr3_vs_pr4 0.94–0.99
- テンプレート+定数OLS残差相関: act_vs_pr3 r=0.89, act_vs_pr4 r=0.78, pr3_vs_pr4 r=0.96；diffと形状の相関 act_dr6_baseline 0.27, planck_pr3_mv_equatorial 0.09, planck_pr4_2018like_mv_equatorial 0.08
- スタック共分散の有効自由度（participation ratio）: act_dr6_baseline 2.37, planck_pr3_mv_equatorial 2.48, planck_pr4_2018like_mv_equatorial 2.41

### position_theta_pair_preserving
- leave-one-out diff相関の範囲: act_vs_pr3 0.81–0.92, act_vs_pr4 0.65–0.87, pr3_vs_pr4 0.94–0.98
- テンプレート+定数OLS残差相関: act_vs_pr3 r=0.89, act_vs_pr4 r=0.76, pr3_vs_pr4 r=0.96；diffと形状の相関 act_dr6_baseline 0.32, planck_pr3_mv_equatorial 0.20, planck_pr4_2018like_mv_equatorial 0.15
- スタック共分散の有効自由度（participation ratio）: act_dr6_baseline 2.49, planck_pr3_mv_equatorial 2.88, planck_pr4_2018like_mv_equatorial 2.80

## 8. 位置の集中度

- 実測96: RA 121.9–246.7°、Dec 1.7–14.4°（sd 3.46°）、θ中央値 4.44°、ペア角距離中央値 36.49°、平均合成長 0.817
- abs_b_x_abs_beta_2d_stratified（先頭30スタック中央値）: Dec sd 3.76°、θ中央値 4.39°、ペア角距離中央値 37.24°、平均合成長 0.808；pooled Dec 1.4–14.8°
- position_theta_pair_preserving（先頭30スタック中央値）: Dec sd 3.75°、θ中央値 4.44°、ペア角距離中央値 37.18°、平均合成長 0.810；pooled Dec 1.4–14.8°

## 読み方（数値の要約はJSON参照）

- 解釈は本文報告に置き、ここでは数値のみを記録する。κ有意度・共通振幅の確定は出さない。
