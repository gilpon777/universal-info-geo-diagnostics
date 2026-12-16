# v169: マスク境界の平滑化漏れ検査 + BOSS全件4096被覆率

共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。形式誤差は参考値のみ。PR4は2018-like MVでPR3と雑音独立ではない。

## A. マスク縮小（erosion）感度

共通マスクを境界から0.5/0.75/1.0°内側に縮小し、実測・対照・注入に同じ有効集合を適用。0.5°平滑化がマスク外の値を内側へ漏らすなら、縮小でA/diffが系統的に動くはず。

- unmasked_finite: fsky 1.0000、中心有効 441/441、空帯あり 0/441、実測帯平均被覆 1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000/1.000
- common_t0p99: fsky 0.6512、中心有効 404/441、空帯あり 18/441、実測帯平均被覆 0.924/0.927/0.930/0.933/0.938/0.939/0.941/0.937/0.927/0.895/0.843
- common_erode0p5deg: fsky 0.5639、中心有効 376/441、空帯あり 33/441、実測帯平均被覆 0.841/0.824/0.826/0.826/0.832/0.832/0.836/0.830/0.822/0.793/0.744
- common_erode0p75deg: fsky 0.4867、中心有効 342/441、空帯あり 45/441、実測帯平均被覆 0.752/0.731/0.725/0.723/0.732/0.731/0.736/0.730/0.724/0.697/0.652
- common_erode1p0deg: fsky 0.4046、中心有効 278/441、空帯あり 73/441、実測帯平均被覆 0.640/0.630/0.614/0.616/0.621/0.621/0.625/0.620/0.616/0.592/0.552

ゲート（v164再現）: diff最大差 1.71e-13×10⁻⁴。

| variant | map | control | A7 current | A7 separated | A11 current | A11 separated | joint centre−outer (cur) |
|---|---|---|---|---|---|---|---|
| unmasked_finite | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 3.75 | 3.68 | 4.29 | 3.90 | 4.64 |
| unmasked_finite | planck_pr3_mv | position_theta_pair_preserving | 4.10 | 3.65 | 4.81 | 3.87 | 5.51 |
| unmasked_finite | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 3.41 | 3.21 | 3.81 | 3.38 | 3.72 |
| unmasked_finite | planck_pr4_2018like_mv | position_theta_pair_preserving | 3.62 | 3.27 | 4.26 | 3.44 | 4.06 |
| common_t0p99 | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.14 | 2.19 | 2.59 | 2.64 | 0.39 |
| common_t0p99 | planck_pr3_mv | position_theta_pair_preserving | 2.45 | 2.17 | 3.47 | 2.60 | 1.51 |
| common_t0p99 | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 2.12 | 1.98 | 2.45 | 2.25 | -0.53 |
| common_t0p99 | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.20 | 2.05 | 2.99 | 2.31 | 0.14 |
| common_erode0p5deg | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 1.90 | 2.05 | 2.45 | 2.70 | 0.78 |
| common_erode0p5deg | planck_pr3_mv | position_theta_pair_preserving | 2.31 | 1.99 | 3.35 | 2.66 | 1.83 |
| common_erode0p5deg | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 1.85 | 1.88 | 2.32 | 2.46 | -0.21 |
| common_erode0p5deg | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.05 | 1.94 | 2.89 | 2.52 | -0.03 |
| common_erode0p75deg | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.46 | 2.72 | 2.90 | 3.41 | 1.98 |
| common_erode0p75deg | planck_pr3_mv | position_theta_pair_preserving | 3.15 | 2.57 | 3.93 | 3.29 | 3.09 |
| common_erode0p75deg | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 1.91 | 2.18 | 2.27 | 2.82 | 0.38 |
| common_erode0p75deg | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.47 | 2.18 | 3.23 | 2.82 | 0.33 |
| common_erode1p0deg | planck_pr3_mv | abs_b_x_abs_beta_2d_stratified | 2.96 | 2.79 | 3.57 | 3.42 | 1.75 |
| common_erode1p0deg | planck_pr3_mv | position_theta_pair_preserving | 2.93 | 2.58 | 3.76 | 3.21 | 3.10 |
| common_erode1p0deg | planck_pr4_2018like_mv | abs_b_x_abs_beta_2d_stratified | 1.94 | 1.82 | 2.44 | 2.40 | 0.88 |
| common_erode1p0deg | planck_pr4_2018like_mv | position_theta_pair_preserving | 2.11 | 1.75 | 2.98 | 2.32 | 0.05 |

帯別diff（×10⁻⁴、原版形状とは無関係の実測−対照）:
- unmasked_finite planck_pr3_mv abs_b_x_abs_beta_2d_stratified: -31.55/-12.86/-14.81/-12.19/2.09/3.25/3.38/-1.01/2.24/2.41/2.32
- common_t0p99 planck_pr3_mv abs_b_x_abs_beta_2d_stratified: -22.09/-4.76/-6.39/-8.96/1.66/2.07/1.40/-3.19/-1.34/-0.49/-0.24
- common_erode0p5deg planck_pr3_mv abs_b_x_abs_beta_2d_stratified: -30.34/-9.95/-7.21/-4.31/3.18/1.98/1.75/-3.04/-1.35/-0.57/-0.18
- common_erode0p75deg planck_pr3_mv abs_b_x_abs_beta_2d_stratified: -37.08/-9.31/-12.18/-7.58/2.72/1.82/1.97/-2.65/-1.35/-0.50/-0.20
- common_erode1p0deg planck_pr3_mv abs_b_x_abs_beta_2d_stratified: -37.15/-13.15/-13.84/-5.18/1.92/1.46/1.90/-2.71/-1.39/-0.27/-0.27

κ平均 vs マスク境界からの距離（共通マスク内、×10⁻⁴）:
- planck_pr3_mv: 0–0.25°: 183.1(n=18393), 0.25–0.5°: 216.5(n=50300), 0.5–0.75°: 196.3(n=60721), 0.75–1.0°: 188.1(n=64497), 1.0–1.5°: 190.0(n=120301), 1.5–2.5°: 189.7(n=148583), 2.5–5.0°: 191.4(n=49154), 5.0–180.0°: 271.3(n=188); 外: -360.2
- planck_pr4_2018like_mv: 0–0.25°: 164.7(n=18393), 0.25–0.5°: 202.9(n=50300), 0.5–0.75°: 188.0(n=60721), 0.75–1.0°: 181.3(n=64497), 1.0–1.5°: 180.8(n=120301), 1.5–2.5°: 177.3(n=148583), 2.5–5.0°: 177.5(n=49154), 5.0–180.0°: 219.2(n=188); 外: -339.8

## B. BOSS 1,228件全件 NSIDE4096被覆率（κ未参照）

- 中心有効 410/1228、中心帯0–3各≥90% 370、帯0–6各≥90% **253**、全11帯各≥90% **56**、全11帯各≥50% 200。
- v166比較: 1024で252/56/200、4096候補評価で253/56。本版は全件を4096元マスクで直接評価（候補制限なし）。
- 帯平均被覆 0.333/0.333/0.333/0.334/0.337/0.337/0.335/0.326/0.306/0.285/0.264
- 採用ID一覧と per-void 被覆率はJSONに保存。標本の最終固定は本人の判断（κを見る前に固定すること）。

## 注意
- erosionは画素中心距離による定義（256画素中心 vs 2048無効画素中心）。縮小で被覆率が下がり空帯が増えるため、Aの変化には標本構成の変化も混ざる。
- BOSS被覆率は画素中心方式。4096では二値有効のため面積重みと一致する。
- 実測−対照の帯被覆率差（2D層別、pp）: common最内帯−0.68、erode0.5°で+2.18、0.75°で+3.30、1.0°で+3.03と符号が反転する。erosionで中心が深くなる動きは、境界漏れの除去だけでなく被覆率不整合・空帯増加（18→33→45→73件）による構成変化と分離できていない。A7は0.5°でやや低下（PR3 2D current 2.14→1.90）後0.75/1.0°で上昇（2.46/2.96）し単調でないため、平滑化漏れが主因とは言えず、漏れが無いとも言えない。
