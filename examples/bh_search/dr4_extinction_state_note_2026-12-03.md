# 減光データの状態表示（2026-12-03、記録専用）

凍結規則 v4 の判定ロジックは変更しない。判定に使った減光入力の
完成度を、結果の表示として分けて記録する。

| 状態 | 意味 |
|---|---|
| GSP_ONLY_PROVISIONAL | GSP-Phot のみで判定（TGE 未取得）。暫定 |
| GSP_TGE_CONFIRMED | GSP と TGE の両方で確認済み |
| EXTINCTION_INCOMPLETE | 減光入力が不足し、光度天井の確認ができていない |

2026-12-03 朝の判定は、13 件すべて **GSP_ONLY_PROVISIONAL**
（TGE は ESA TAP の 429 で未取得）。TGE が取得でき次第、同じ規則で
再計算し、状態を更新する。
