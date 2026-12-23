# v198 層別c合成・共通t回転校正・LOWZ North分解（探索的・事後、2026-12-23）

凍結v191無判定は不変。順位は記述のみ、有意度に換算しない。
設計 `v198_design.md` sha256 `7d5ec35475950732cd86bf59f5fa89c0b83ddec71356353ce09ea1a4c5f0c573` を計算前に単独先行共有（Drive id 12H8uVR-hfCKopLHdLcG-eVA8YK8BUnBG）。
高速統計のv197照合: 部分集合d最大差 0.00e+00、共分散最大差 0.00e+00。

## 観測値（Planck673 内131対外542、current）

| 推定 | ΔA | SE（参考尺度） | 標準化 |
|---|---:|---:|---:|
| プール（単一c、各自t） | -1.496 | 0.818 | -1.83 |
| 共通t_all（単一c） | -1.439 | 0.703 | -2.05 |
| 層別c合成（各自t） | -0.763 | 0.854 | -0.89 |
| 層別c合成（separated） | -0.671 | 0.628 | -1.07 |
| 層別c合成（共通t） | -1.492 | 0.738 | -2.02 |

層別c合成はClaudeの −0.76±0.85 を再現。プール版と層別c版は併記する。

| 層 | n内/外 | A内 | c内 | A外 | c外 | ΔA_l | 重み |
|---|---|---:|---:|---:|---:|---:|---:|
| CMASS North | 46/316 | -0.446 | 55.5 | 0.570 | 2.9 | -1.016 | 0.242 |
| CMASS South | 42/33 | -0.078 | 4.5 | 0.220 | -9.6 | -0.298 | 0.463 |
| LOWZ North | 14/174 | -4.373 | 130.0 | 0.938 | 5.1 | -5.310 | 0.085 |
| LOWZ South | 29/19 | 0.165 | -13.7 | -0.170 | 19.9 | 0.335 | 0.210 |

## 校正アンサンブル（各1000回、符号付き%ile、current）

| アンサンブル | プールΔA | 共通t ΔA | 層別c ΔA | 層別c標準化 | 層別c抽選sd |
|---|---|---|---|---|---:|
| random131 | 0.3 (edge) | 0.7 (edge) | 5.9 (intermediate_edge_side) | 16.2 (intermediate_edge_side) | 0.549 |
| system | 1.1 (edge) | 1.7 (edge) | 10.3 (intermediate_edge_side) | 19.5 (intermediate_edge_side) | 0.660 |
| theta_tercile | 2.7 (edge) | 2.2 (edge) | 21.7 (intermediate_edge_side) | 25.5 (centre) | 0.726 |
| act_mask_rotation | 2.5 (edge) | 3.3 (edge) | 17.3 (intermediate_edge_side) | 17.4 (intermediate_edge_side) | 1.053 |

回転版: 試行7109・採用1000（14.1%）、無回転選択137件（内側131との重なり131件）。件数110–150で大きさと形状が混ざる留保付き。層別c未定義抽選数: random131=0, system=0, theta_tercile=0, act_mask_rotation=8（全層で片側2件未満、順位は残り抽選で計算）。

## v197標準化 −4.71 の訂正

共通共分散を件数スケール（C×673/n）すると標準化は -2.64（本計算再現 -2.64）。A・cは不変、SEのみの訂正。

## LOWZ North内側14件

d中心 内 205.1×10⁻⁴、内側全体d中心への寄与割合 41.6%。除外すると dd0 80.4→62.2×10⁻⁴、プールΔA -1.258。事後の感度であり主結果の置き換えではない。

## 留保

- exploratory/post-hoc, multiplicity uncorrected, ranks descriptive only
- layer-c synthesis SE assumes layer independence and ignores subset/complement covariance (reference scale)
- standardized dA hypot SE ignores subset/complement covariance
- rotation ensemble subset size varies 110-150 (size/shape mixed); disc-coverage approximation to ACT253 membership
- LOWZ North exclusion is post-hoc sensitivity only
- layer-c synthesis undefined (null) for draws where every layer has <2 voids on one side; ranks use remaining draws (count in each ensemble)
- pooled (single-c) and layer-c estimates must be reported together
