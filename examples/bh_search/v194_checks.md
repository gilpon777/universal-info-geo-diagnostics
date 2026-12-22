# v194 マップ単独比較・checkpoint検証可能化・ACT被覆内外（探索的・事後、2026-12-22）

凍結v191無判定は不変。判定分岐は付けない。

## 1) マップ単独比較（重複131、同一中心・同一対照・共通マスク・同一演算子・同一t）

共通有効マスク fsky=0.1981（Planck共通0.6516、ACT回転後0.2098）。フィルター差: ACTはl=0,1のみゼロ（2≤l≤1024は1）、Planck素は無フィルター。matched変種はPlanckもl<2ゼロ。

| 段階 | n | A current | A separated | 形式SE | c | d中心 | t中心 |
|---|---:|---:|---:|---:|---:|---:|---:|
| overlap131_maponly_PlanckPR3 (equal) | 131 | -0.981 | -0.760 | 0.691 | 6.48 | 40.38 | -16.87 |
| overlap131_maponly_ACT (equal) | 131 | -0.693 | -0.647 | 0.504 | 0.68 | 27.61 | -16.87 |
| overlap131_maponly_PlanckPR3_l_lt2_zeroed (equal) | 131 | -0.978 | -0.757 | 0.691 | 6.28 | 39.99 | -16.87 |
| overlap131_maponly_Planck_minus_ACT_paired (equal) | 131 | -0.110 | -0.251 | 0.568 | 5.37 | 12.77 | -16.87 |

系統構成重み付けは、構成比を標本自身の構成比に取る限り等重みと数学的に同一（JSONに両方保存、値一致を確認）。v193各パイプライン参照: Planck A=-0.817/-0.676 c=+23.87、ACT A=-0.722/-0.688 c=+1.08。

## 2) checkpoint検証可能化

- 元ファイル `act_sims_power_checkpoint.jsonl` sha256 `be957bc0edaba588fbaf002387b8e3509beba5de79a6e5f71434118401e1bd3f`
- 派生・共有 `act_sims_checkpoint_v190.jsonl` sha256 `46f9361c21550dd9ff353d5bb642f7f264870a310218630cf12f83aa03c092e4`
- 400件×8列すべて一致（不一致0）、行順の違う位置18件、変換スクリプトで再生成すると共有版とバイト一致: True
- 詳細: `checkpoint_reconciliation_v194.json`、変換: `checkpoint_convert_v194.py`、説明: `checkpoint_package_README_v194.md`
- キャッシュ: 今回不使用。今後のキーはスクリプトsha・入力sha・標本ID sha・対照seed・演算子/テンプレートIDを含める。

## 3) ACT被覆内外（Planck673、Planck演算子・幾何対照v188）

| 段階 | n | A current | A separated | 形式SE | c | d中心 | t中心 |
|---|---:|---:|---:|---:|---:|---:|---:|
| planck673_all (equal) | 673 | 0.394 | 0.442 | 0.237 | 6.12 | -12.10 | -25.66 |
| inside_ACT253_membership131 (equal) | 131 | -0.790 | -0.745 | 0.655 | 31.76 | 52.67 | -7.08 |
| outside_ACT253_membership542 (equal) | 542 | 0.706 | 0.706 | 0.250 | 4.03 | -27.76 | -30.15 |
| centre_in_ACT_mask (equal) | 193 | -0.434 | -0.338 | 0.523 | 31.67 | 55.74 | -8.41 |
| centre_outside_ACT_mask (equal) | 480 | 0.712 | 0.721 | 0.261 | 1.08 | -39.38 | -32.60 |

## 留保

- 全て探索的・事後。分割は多重性未補正、記述のみ
- ACTマップはalm回転、ACTマスクは画素回転（最近傍）後に閾値
- 両マップは実在κ空を共有するため、差のsdは独立ノイズのsdではない
- 残るマップ差: 再構成・ノイズ・平均場処理・ACT transfer約0.979
