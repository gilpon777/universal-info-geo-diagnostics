# DR4 列対応表（ドラフト・データモデル 2026-06-26 から作成、2026-12-02 Muse）

今夜使う主要テーブルの列名・型・単位。出典はドラフトであり、
**アーカイブの実物との差異があれば差異自体を記録する**（追補5）。

## nss_two_body_orbit（本体）

| 物理量 | 列名 | 型 | 単位 | 誤差列 |
|---|---|---|---|---|
| 解の識別子 | solution_id | long | ― | ― |
| 天体 | source_id | long | ― | ― |
| 解の種類 | solution_type | string | ― | 列挙値（Orbital / SB1 / SB2 / AstroSpectroSBx 等） |
| 視差 | parallax | double | mas | parallax_error (float) |
| 周期 | period | double | day | period_error (float) |
| 離心率 | eccentricity | double | 無次元 | eccentricity_error (float) |
| 近点通過時刻 | t_periastron | double | day | t_periastron_error (float) |
| 軌道傾斜角 | inclination | double | deg | inclination_error (float) |
| 近点引数 | arg_periastron | double | deg | arg_periastron_error (float) |
| 昇交点位置角 | pos_ascending_node | double | deg | pos_ascending_node_error (float) |
| Thiele–Innes A | a_thiele_innes | double | mas | a_thiele_innes_error (float) |
| Thiele–Innes B | b_thiele_innes | double | mas | b_thiele_innes_error (float) |
| Thiele–Innes F | f_thiele_innes | double | mas | f_thiele_innes_error (float) |
| Thiele–Innes G | g_thiele_innes | double | mas | g_thiele_innes_error (float) |
| 質量関数（テーブル自身の値） | mass_function | （章内で型を確認） | ― | f 再構成の照合相手に使う（追補5 §3） |

注: 本体列は double、誤差列は float で統一されている。float32 で届く
誤差列がアダプタの型変換の主対象。

## その他のテーブル（存在のみドラフトで確認済み）

| テーブル | 役割 | 列の詳細 |
|---|---|---|
| dr3_neighbourhood | DR3→DR4 対応付け（第一） | 今夜アーカイブで確認 |
| rvs_two_body_orbit | 天文＋RVS の分光連星解（参考） | 同上 |
| vari_compact_companion | コンパクト伴星候補（参考） | 同上 |
| nss_multiple_orbits | 複数軌道解（参考） | 同上 |
| nss_masses | 推定質量（参考、combination_method で出所を記録） | 同上 |
| ap_xp / ap_xp_supp | GSP-Phot 減光（既定／補助 3 ライブラリ） | 同上 |
| total_galactic_extinction_map | TGE（単色減光 542.9 nm） | 同上 |
