# v192 感度解析（開封後、凍結判定は変更しない）

v191参照: A(sims_cov)=0.151, s_max=0.558, 無判定。

## 1. ブロック誤差（両側）

| NSIDE | real-only | corresponding独立 | paired | control-only | JK paired |
|---|---:|---:|---:|---:|---:|
| 2 | 0.593 | 0.602 | 0.607 | 0.128 | 0.658 |
| 4 | 0.479 | 0.498 | 0.512 | 0.135 | 0.537 |

| 方式 | block sd(max) | s_max | R | 分岐 |
|---|---:|---:|---:|---|
| real_only_v191 | 0.593 | 0.593 | 3.04 | no_judgement_width |
| corresponding_independent | 0.602 | 0.602 | 2.99 | no_judgement_width |
| paired_same_multiplicity | 0.607 | 0.607 | 2.97 | no_judgement_width |

## 2. badfield unphot完全除外

- 候補受入率: 部分除外 0.9495 → 完全除外 0.9229
- A(sims_cov) seed平均 0.147 ± seed sd 0.049（v191 0.151）

| seed | d中心 | d帯5 | A(sims) | A(凍結t) | 分岐 |
|---|---:|---:|---:|---:|---|
| 2026122102 | -11.30 | 1.47 | 0.185 | 0.185 | no_judgement_width |
| 2026122201 | -14.09 | 0.40 | 0.164 | 0.163 | no_judgement_width |
| 2026122202 | -9.54 | -0.28 | 0.091 | 0.092 | no_judgement_width |

## 3. ACT122（Planck重複131除外）

- 構成 {'CMASS North': 26, 'CMASS South': 57, 'LOWZ North': 8, 'LOWZ South': 31}
- d×10⁻⁴ [-58.77, -38.65, -24.28, -8.93, -12.15, 3.93, 7.12]
- A separated 0.859 (形式SE 0.540), current 1.145, sims_cov比較 0.953
- paired block sd 0.699, s感度 0.699, R 2.58, 分岐 theory

## 4. Transfer不確かさ（20組）

- Aスケール pooled正規化 0.979 (v190 0.979), bootstrap sd 0.003, per-pair sd 0.016
- A補正 0.151/0.979 = 0.154 ± 0.001（scale誤差のみ）
- checkpoint 20組のid/hash/slopeはJSONに収録。

## 留保

- 感度解析のみ。凍結v191無判定は変更しない
- ブロックsdは空間誤差proxyであり完全共分散ではない
- ACT122は構成が異なり独立確認ではない
- 有意度換算なし
