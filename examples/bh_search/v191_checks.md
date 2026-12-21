# v191 ACT κ開封測定（2026-12-21、本⼈承認20:21 JST）

凍結設計v188/v189/v190どおり。ACT253、帯0–6、ACT演算子、系統別+MANGLE対照150スタック構成重み合算。

- 実スタック×10⁻⁴: [-3.77, 3.94, 5.98, 7.91, 5.15, 8.87, 10.12]
- 対照スタック×10⁻⁴: [9.22, 8.77, 9.06, 9.53, 8.91, 8.9, 9.4]
- d×10⁻⁴: [-13.0, -4.82, -3.07, -1.62, -3.76, -0.03, 0.72]
- Δ_inj凍結×10⁻⁴: [-19.75, -18.64, -17.12, -14.38, -1.15, 8.29, 4.08]
- 符号: 中心負=True、帯5正=False

| 共分散 | A | c | 形式SE | chi2/dof | 記述的幅 | 分岐 |
|---|---:|---:|---:|---:|---|---|
| current | 0.197 | -0.94 | 0.358 | 0.81/5 | [-0.361, 0.755] | no_judgement_width |
| separated | 0.132 | -1.16 | 0.376 | 0.85/5 | [-0.426, 0.690] | no_judgement_width |
| sims_cov | 0.151 | -1.00 | 0.421 | 0.73/5 | [-0.407, 0.709] | no_judgement_width |

s_max設計=0.558（形式0.376/回転0.186/ブロック0.558/l≥10解析0.417）、R=3.23。v189代理s_max=0.417ではR=4.31、分岐はno_judgement_width。

## 系統別（記述）

| 系統 | n | A | sims sd | R | 分岐 |
|---|---:|---:|---:|---:|---|
| CMASS North | 72 | -0.346 | 0.773 | 2.33 | no_judgement_width |
| CMASS South | 99 | 0.816 | 0.603 | 2.99 | theory |
| LOWZ North | 22 | -2.854 | 1.926 | 0.93 | no_judgement_R |
| LOWZ South | 60 | 0.541 | 0.878 | 2.05 | no_judgement_width |

## LOSO（記述）

- without_CMASS North: A=0.439, R=3.60, no_judgement_width
- without_CMASS South: A=-0.351, R=3.16, no_judgement_width
- without_LOWZ North: A=0.279, R=4.18, no_judgement_width
- without_LOWZ South: A=0.105, R=3.99, no_judgement_width

## テンプレート変種（sims共分散）

- width_x0.8: A=-0.003, no_judgement_width
- width_x1.25: A=0.166, no_judgement_width
- wall_x0.5: A=0.170, no_judgement_width
- wall_x1.5: A=0.130, no_judgement_width
- centre_0.20: A=0.132, no_judgement_width
- centre_0.40: A=0.176, no_judgement_width
- b_1.5: A=0.113, no_judgement_width
- b_1.8: A=0.136, no_judgement_width
- b_2.2: A=0.166, no_judgement_width
- b_2.5: A=0.189, no_judgement_width

## 留保

- Aは仮定プロファイル（中心密度0.30）・b=2.0条件付き振幅比
- 前向き検証であり独立確認ではない。Planckと131/253重複
- badfield unphotは対照で部分除外（内側率1.87%）
- transfer応答0.996（v190）。壁帯は判定主役にしない
- 記述的幅は信頼区間ではない。有意度換算なし
