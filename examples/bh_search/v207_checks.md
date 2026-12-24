# v207 対照150スタック依存性＋Z精度（探索的・事後、2026-12-24）

凍結v191無判定不変。記述のみ。設計を計算前にDrive単独先行共有（id 1vKyMMLIJBTJ-cK-ZtTAoJ7v06lC5-RmN、sha256 `0630d02b44daaa4658ebb3107d729e02703557f3a229386dec392a89336309a1`）。
ACT/Planckは「共通の後段測定条件での比較」であり、同一マップ演算子ではない。
v206再現 d14帯0: Planck +144.8 / ACT -11.8 ×10⁻⁴。

## 空間的重なり（14件分）

- スタック内ペア距離中央値: 実14件 34.3° / 対照 33.2°
- <3°ペア: 実14件 6 / 対照1スタック平均 4.68
- 最近接距離中央値: 実14件 2.79° / 対照 3.03°
- スタック間同スロット距離 <1° 割合 0.0353、<θ 割合 0.1713
- スタック間最近接中心距離中央値 0.605°、完全重複 597 件
- 開口0.5°画素Jaccard中央値（マスク後） 0.0263、帯<1.8θ Jaccard中央値（マスク後） 0.4744

## スタック間相関（非対角、記述のみ）

| マップ | 統計量 | 131件平均/中央値 | 14件平均 | ラグ1自己相関 |
|---|---|---:|---:|---:|
| planck_unified | band0 | +0.008/+0.008 | +0.032 | +0.055 |
| planck_unified | aperture0p5deg | +0.012/+0.014 | +0.037 | +0.059 |
| act_unified | band0 | +0.004/+0.005 | +0.003 | +0.011 |
| act_unified | aperture0p5deg | +0.007/+0.007 | +0.003 | +0.044 |

## 実14件 vs 対照

- Dec範囲: 実14件 5.5° / 対照中央値 5.8°
- 帯0被覆率平均: 実 1.000 / 対照 0.968
- θスロット対応 最大差 4.67e-07°

## Z精度（np.spacing）

| 系統 | 銀河TFORM | 銀河spacing中央値 | ランダムTFORM | ランダムspacing中央値 |
|---|---|---:|---|---:|
| LOWZ North | E | 2.980e-08 | D | 5.551e-17 |
| LOWZ South | E | 2.980e-08 | D | 5.551e-17 |
| CMASS North | E | 5.960e-08 | D | 1.110e-16 |
| CMASS South | E | 5.960e-08 | D | 1.110e-16 |
- ボイドz文字列表現の小数桁（1228件）: {3: 1228}。含意される丸め半幅5×10⁻⁴がΔzの支配項。
- tol=1e-4件数は境界近傍件数であり、境界一致件数ではない。

## 留保

- exploratory/post-hoc; 14 post-selected, 117 remainder not independent
- descriptive only; correlations/ranks are not significance/p
- control independence/exchangeability not proven by this round
- ACT absence of centre excess is not proof of no signal
- tol=1e-4 counts are boundary-neighbourhood, not boundary-equality
