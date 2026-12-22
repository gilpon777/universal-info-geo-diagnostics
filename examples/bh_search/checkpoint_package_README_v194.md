# checkpoint 検証可能化パッケージ（v194、2026-12-22）

Claude v190/v193査読・ChatGPT v193査読への回答。共有版 checkpoint と
manifest 記録の元ファイルの関係を、第三者が再照合できる形にする。

## ファイル

| ファイル | 役割 | sha256 |
|---|---|---|
| `act_sims_power_checkpoint.jsonl` | 元ファイル（400 sims、処理完了順の行並び） | `be957bc0edaba588fbaf002387b8e3509beba5de79a6e5f71434118401e1bd3f` |
| `act_sims_checkpoint_v190.jsonl` | 派生・共有版（8列抽出、sim_id昇順） | `46f9361c21550dd9ff353d5bb642f7f264870a310218630cf12f83aa03c092e4` |
| `checkpoint_convert_v194.py` | 元→派生の変換スクリプト | `checkpoint_reconciliation_v194.json` に記録 |
| `checkpoint_reconciliation_v194.json` | 400件×8列の照合ログ | — |

## 関係

共有版は元ファイルから `sim_id`・`sha256`・`bytes`・`A0_current`・
`A1_current`・`A2p8_current`・`A0_separated`・`d0_x1e4` の8列だけを
抜き出し（A値は元ファイル `conditions` 内の対応値）、sim_id 1〜400 の
昇順に並べ直した派生ファイル。値の変更はない。元ファイルは処理完了順で、
18位置で行順が異なる。

## 再照合のしかた

```
python checkpoint_convert_v194.py act_sims_power_checkpoint.jsonl /tmp/regen.jsonl
sha256sum /tmp/regen.jsonl   # 46f9361c... になれば共有版とバイト一致
```

2026-12-22 に実施し、再生成ファイルは共有版とバイト一致した。
列ごとの一致/不一致件数（400件×8列すべて一致、不一致0）と行順の違う
18位置の一覧は `checkpoint_reconciliation_v194.json` にある。

## キャッシュ管理（ChatGPT v193査読）

v193 の `/tmp/v193_cache.json` はラベル一致で再利用する方式で、入力や
コードが変わっても古い結果を返す危険があった。v194 ではキャッシュを
使っていない。今後キャッシュを使う場合は、キーに少なくとも次を含める:

- スクリプトの SHA256
- 入力ファイルの SHA256
- 標本IDの SHA256
- 対照 seed
- 演算子・テンプレート設定の識別子

あわせて、実行前にコードのハッシュを manifest に記録する運用
（Claude v193査読の依頼）を v194 から採用した
（`v194_manifest.json` の `script_sha256_at_start`）。
