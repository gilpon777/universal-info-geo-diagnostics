# v162: ACT DR6 / Planck PR4 レンズマップ — 入手可能性・フットプリント重なり・固定設計A

共有なし。κ有意度は出さない。凍結規則v4・13件ラベル不変。形式誤差は参考値のみ（p値・σ換算なし）。

## 入手可能性

- ACT DR6 baseline: alm・mask(NSIDE4096, 赤道座標)・filter は NERSC portal で認証なし公開（HEAD 200）。400シミュレーション alm (0001–0400, 各約153MB) も同所に公開（今回は未取得）。LAMBDA tarball はデータマップのみでシミュレーションなし。
- Planck PR4: 認証なしで取得できたのは GitHub release の PR4 (2018-like) MV/TT/PP dat+mf klm (lmax=2048) + mask NSIDE2048 (tar 252MB)。主解析の GMV マップ＋シミュレーションは NERSC $CFS 上（アカウント要）で、portal 経路は 404 のため**未取得**。以下の PR4 は 2018-like MV（NPIPE データ、PR3 と同系統パイプライン）であり、PR3 と雑音独立ではない。
- 現行 PR3 マップの来歴を照合: planck_kappa_mv_512.fits は alm2map(dat−mf, lmax=1024, NSIDE512) と完全一致（最大差 0.0e+00）。全マップこの作り方に統一（alm を lmax=1024 で切り、NSIDE512 化、0.5°平滑化、ud_grade 256）。

## フットプリント重なり（441ボイド）

- PR4 mask: fsky=0.670。中心が有効 404/441、全11帯カバー≥90% 128/441、帯平均カバー 0.924/0.927/0.930/0.933/0.938/0.939/0.941/0.937/0.927/0.895/0.843。（固定設計では PR3 同様 mask は κ に適用せず有限画素で測る。）
- ACT mask: 有効面積（mask≥0.99, NSIDE256換算）8715 deg²、有効 Dec 範囲 -54.9/14.6°（ボイド Dec -0.9/66.7°）。中心が有効 96/441、中心帯(0–0.5θ)カバー≥90% 72/441、全11帯カバー≥50% 0/441、帯平均カバー 0.223/0.224/0.224/0.223/0.220/0.211/0.205/0.191/0.168/0.148/0.123。
- 固定設計対照中心の有効割合 abs_b_x_abs_beta_2d_stratified: ACT 0.220、PR4 0.927。
- 固定設計対照中心の有効割合 position_theta_pair_preserving: ACT 0.217、PR4 0.928。

**ACT では固定設計Aは定義できない。** 帯平均カバー12–22%、全帯カバー≥50%のボイドは0件、対照も大半がフットプリント外。全天 alm のまま測る A はフットプリント外の再構成アーティファクトを測ることになるため出さない。

## 固定設計A（Planck PR3 ゲート / PR4 2018-like MV）

### planck_pr3_mv
- abs_b_x_abs_beta_2d_stratified: diff×10⁻⁴ -31.55/-12.86/-14.81/-12.19/2.09/3.25/3.38/-1.01/2.24/2.41/2.32
  - A+const all11: current 4.29±1.50, separated 3.90±1.53 (formal SE, reference only)
- position_theta_pair_preserving: diff×10⁻⁴ -29.95/-14.07/-16.02/-11.99/2.14/3.17/3.60/-0.85/2.37/2.38/2.05
  - A+const all11: current 4.81±1.51, separated 3.87±1.52 (formal SE, reference only)
### planck_pr4_2018like_mv
- abs_b_x_abs_beta_2d_stratified: diff×10⁻⁴ -25.01/-9.70/-11.49/-11.26/2.51/3.26/3.22/-1.12/2.20/2.39/2.14
  - A+const all11: current 3.81±1.44, separated 3.38±1.47 (formal SE, reference only)
- position_theta_pair_preserving: diff×10⁻⁴ -23.48/-10.74/-12.78/-11.12/2.31/3.34/3.37/-1.00/2.34/2.33/1.91
  - A+const all11: current 4.26±1.46, separated 3.44±1.46 (formal SE, reference only)
- NSIDE256 マップ相関 PR3–PR4 0.937、RMS PR3 0.0529 / PR4 0.0508 / 差 0.0185。
- PR3 ゲート: v161 の A と一致（JSON gates）。

## 探索的 ACT サブセット（設計変更、参考）

中心が ACT 有効な 96 ボイドに限定し、対照も ACT 有効な NSA pool から同じ方式・seed で引き直し、3マップとも赤道座標・ACT有効画素のみで測った同一条件比較。形状は v158 のまま切り取った近似（漏れ・カバー未再計算）。固定設計の A と直接比べないこと。

### act_dr6_baseline
- abs_b_x_abs_beta_2d_stratified: diff×10⁻⁴ -25.85/5.70/13.50/-7.10/6.74/6.75/-3.20/-3.41/1.18/-1.22/0.10
  - A+const bands0_6_0_1p8theta: current 1.67±2.32, separated 2.31±2.18 (formal SE, reference only)
  - A+const all11: current 1.81±2.29, separated 2.36±2.14 (formal SE, reference only)
  - 実測帯カバー平均 0.976/0.946/0.913/0.881/0.791/0.680/0.587/0.472/0.329/0.214/0.138（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）
- position_theta_pair_preserving: diff×10⁻⁴ -28.38/3.89/13.03/-7.61/6.68/6.61/-3.52/-3.15/1.33/-1.50/0.25
  - A+const bands0_6_0_1p8theta: current 2.95±2.36, separated 2.48±2.16 (formal SE, reference only)
  - A+const all11: current 3.39±2.30, separated 2.59±2.11 (formal SE, reference only)
  - 実測帯カバー平均 0.975/0.942/0.909/0.876/0.786/0.675/0.583/0.468/0.327/0.213/0.137（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）
### planck_pr3_mv_equatorial
- abs_b_x_abs_beta_2d_stratified: diff×10⁻⁴ -19.81/12.04/24.74/-13.63/18.30/11.84/-1.74/-8.08/-5.26/6.40/-3.56
  - A+const bands0_6_0_1p8theta: current 4.38±3.87, separated 5.59±4.00 (formal SE, reference only)
  - A+const all11: current 4.75±3.83, separated 6.52±3.82 (formal SE, reference only)
  - 実測帯カバー平均 0.976/0.946/0.913/0.881/0.791/0.680/0.587/0.472/0.329/0.214/0.138（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）
- position_theta_pair_preserving: diff×10⁻⁴ -23.74/9.22/21.53/-16.14/18.22/11.20/-2.02/-7.80/-5.18/6.25/-3.37
  - A+const bands0_6_0_1p8theta: current 4.28±3.57, separated 6.02±3.96 (formal SE, reference only)
  - A+const all11: current 4.84±3.46, separated 6.79±3.78 (formal SE, reference only)
  - 実測帯カバー平均 0.975/0.942/0.909/0.876/0.786/0.675/0.583/0.468/0.327/0.213/0.137（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）
### planck_pr4_2018like_mv_equatorial
- abs_b_x_abs_beta_2d_stratified: diff×10⁻⁴ -9.40/9.74/20.38/-17.92/16.55/11.30/-3.54/-7.27/-3.30/5.10/-2.18
  - A+const bands0_6_0_1p8theta: current 4.77±3.52, separated 6.32±3.40 (formal SE, reference only)
  - A+const all11: current 4.98±3.51, separated 6.45±3.28 (formal SE, reference only)
  - 実測帯カバー平均 0.976/0.946/0.913/0.881/0.791/0.680/0.587/0.472/0.329/0.214/0.138（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）
- position_theta_pair_preserving: diff×10⁻⁴ -11.88/8.53/18.62/-20.37/16.71/11.08/-3.74/-7.10/-3.25/4.84/-1.99
  - A+const bands0_6_0_1p8theta: current 4.35±3.19, separated 6.73±3.37 (formal SE, reference only)
  - A+const all11: current 5.27±3.05, separated 6.79±3.24 (formal SE, reference only)
  - 実測帯カバー平均 0.975/0.942/0.909/0.876/0.786/0.675/0.583/0.468/0.327/0.213/0.137（対照）/ 1.000/0.979/0.949/0.918/0.814/0.691/0.601/0.481/0.325/0.214/0.139（実測）

## 結論

- PR4 (2018-like MV) では固定設計のまま A を出せた。中心負・壁正の形は残り、A は PR3 よりやや小さい側。ただし PR3 と雑音独立ではないので、独立な再現とは言えない。
- ACT DR6 は雑音独立だが、441ボイドとの重なりが小さく（中心有効96/441、全帯カバー皆無）、固定設計の決定的テストにはならない。サブセット比較は探索的参考に留める。
- サブセット diff の形は3マップともテンプレートに似ず、帯ごとに ±20×10⁻⁴ 級の振動がある（Planck 側でも同様）。カバー端・対照構成の系統が支配的と見られ、サブセット A を再現の証拠として読まないこと。
- 次に独立性を取るなら、GMV PR4（NERSC アカウント経由）か、ACT フットプリント内のボイド標本を最初から設計し直す必要がある。
