# DR4 取得データの平坦化 CSV について（2026-12-02）

ChatGPT が Gaia アーカイブへ直接クエリできないため、取得済みの生 JSON
から検証しやすい形に落とした CSV を置く。生 JSON（取得元の応答そのまま）
も同じフォルダにある（`*_13.json`）。

## ファイル

- `dr4_solutions_flat_2026-12-02.csv`: 軌道解 28 行
  （nss_two_body_orbit 18・rvs_two_body_orbit 9・bh_two_body_orbit 1）
- `dr4_masses_flat_2026-12-02.csv`: 質量 13 行（nss_masses 12・bh 1）
- `dr4_photometry_flat_2026-12-02.csv`: 測光と GSP-Phot 13 行

## 扱いの注意

- source_id は文字列として保持している（JavaScript の Number に
  変換すると末尾が丸まるため）。
- nss の SB1 行の mass_function は分光由来。生 JSON では
  `[値, "NaN"]` の配列（"NaN" は文字列）で、CSV では
  mass_function_value と mass_function_second に分けた。
  天体位置由来の f と混ぜないこと。
- bh_two_body_orbit の行の mass_function_value には
  mass_function_astro を入れた。
- 取得元と時刻: nss／rvs／masses／測光は ARI ミラー
  （2026-12-02 20:15–20:25 JST）、bh_two_body_orbit は ESA TAP
  （20:20 JST）。生 JSON 側にクエリと取得時刻が残っている。
- 未取得: TGE・ap_xp_supp・nss_acceleration_astro（ESA TAP の 429）。
  明朝に再取得し、取れたらこの CSV 群にも足す。

## v2 での変更（2026-12-02 夜、ChatGPT 査読を受けて）

- 軌道 CSV に solution_id・取得元・取得時刻の列を追加した。ただし
  今回取得した範囲では solution_id はテーブル内で単一の値だった
  （処理ラン単位の ID とみられる）。解の識別は
  source_id × solution_type × subtype で行うこと。
- BH テーブルの質量関数は mass_function_astro_value と
  mass_function_spectro_value に分けた。
- 質量 CSV に m1_state／m2_state を追加した（中心値と区間の
  有無の組み合わせを状態として保持する）。
