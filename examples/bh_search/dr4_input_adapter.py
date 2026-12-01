#!/usr/bin/env python3
"""DR4 当日の入力組み立て用アダプタ（非凍結・補助）。作成: Claude 2026-12-01。
目的: 凍結した参照実装 dr4_apply_rules_v4.py は型に厳格（Python の int/float/bool だけを受け付け、numpy.float32・numpy.bool_・文字列は「入力不正」）。
Gaia アーカイブの表（astropy/pandas/CSV）は float32・masked・文字列で返ることがあり、そのまま渡すと全軌道解の天体が「判定保留（入力不正）」になる。
本アダプタは「型の変換」と「欠損の写像」だけを行い、規則の意味は変えない（検証は参照実装が行う）。
変換規則:
  - numpy の浮動小数・整数 → Python の float / int。numpy.bool_ → bool。
  - masked 値・pandas.NA・None → None（減光 A_G_gsp / A_G_tge のみ欠損を許容。他の必須入力の欠損は例外にして気づけるようにする）。
  - 減光の NaN → None（アーカイブの null の写像）。必須入力の NaN は変換せず、参照実装に「入力不正」と判定させる。
  - CSV 経由（文字列）は parse_csv_number() で明示的に数値化する（空文字・'null'・'nan' は欠損）。参照実装自体は文字列を受け付けない。
使い方: 同じフォルダに dr4_apply_rules_v4.py を置いて  python3 dr4_input_adapter.py  （自己テスト: 31/31 合格）
"""
import math
import numpy as np

MISSING_STR = {"", "null", "none", "nan", "--", "masked"}

def _is_masked(x):
    # numpy の masked 定数、pandas の NA（型名で判定し、pandas への依存を避ける）
    return x is np.ma.masked or isinstance(x, np.ma.core.MaskedConstant) or type(x).__name__ == "NAType"

def to_float(x, allow_missing=False, name="?"):
    if x is None or _is_masked(x):
        if allow_missing: return None
        raise ValueError(f"{name}: 必須入力が欠損")
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name}: 真偽値は数値として受け付けない")
    if isinstance(x, (np.floating, np.integer, int, float)):
        v = float(x)
        if allow_missing and math.isnan(v): return None
        return v          # 必須入力の NaN/inf はそのまま返し、参照実装に判定させる
    raise TypeError(f"{name}: 数値以外の型 {type(x).__name__}（CSV は parse_csv_number を使う）")

def parse_csv_number(s, allow_missing=False, name="?"):
    if s is None or (isinstance(s, str) and s.strip().lower() in MISSING_STR):
        if allow_missing: return None
        raise ValueError(f"{name}: 必須入力が空")
    return to_float(float(str(s).strip()), allow_missing=allow_missing, name=name)

def to_bool(x, name="?"):
    if isinstance(x, (bool, np.bool_)): return bool(x)
    raise TypeError(f"{name}: has_orbit は真偽値のみ（0/1 の整数は不可）")

def build_input(num, has_orbit, solution="astrometric", f95=None, M1_range=None, M_G=None, M_G_corr=None, dcolour=None,
                A_G_gsp=None, A_G_tge=None, match="A", f95_frozen=None):
    """型を整えた入力 dict を返す。軌道解なし（has_orbit=False）の天体は、参照実装が使う最小の項目だけを持たせる。"""
    ho = to_bool(has_orbit, "has_orbit")
    o = dict(num=int(num), has_orbit=ho, match=str(match))
    o["A_G_gsp"] = to_float(A_G_gsp, allow_missing=True, name="A_G_gsp")
    o["A_G_tge"] = to_float(A_G_tge, allow_missing=True, name="A_G_tge")
    if not ho:
        o.update(solution="none", f95=None, M1_range=[0.1, 1.0], M_G=to_float(M_G, False, "M_G") if M_G is not None else 0.0,
                 M_G_corr=to_float(M_G_corr, False, "M_G_corr") if M_G_corr is not None else 0.0, dcolour=to_float(dcolour, False, "dcolour") if dcolour is not None else 0.0)
        return o
    o["solution"] = str(solution)
    o["f95"] = [to_float(f95[0], False, "f95[0]"), to_float(f95[1], False, "f95[1]")]
    o["M1_range"] = [to_float(M1_range[0], False, "M1_range[0]"), to_float(M1_range[1], False, "M1_range[1]")]
    o["M_G"] = to_float(M_G, False, "M_G"); o["M_G_corr"] = to_float(M_G_corr, False, "M_G_corr"); o["dcolour"] = to_float(dcolour, False, "dcolour")
    if f95_frozen is not None: o["f95_frozen"] = [to_float(f95_frozen[0], False, "f95_frozen[0]"), to_float(f95_frozen[1], False, "f95_frozen[1]")]
    return o

if __name__ == "__main__":
    # 自己テスト: 13 天体の入力を、アーカイブで起こりうる型に変えてからアダプタに通し、参照実装のラベルが基準と一致することを確認する
    import importlib.util, copy
    spec = importlib.util.spec_from_file_location("r4", "dr4_apply_rules_v4.py"); r4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r4)
    base = {n: r4.label(r4.build(n))["label"] for n in range(1, 14)}
    def variants(o):
        f32 = lambda v: None if v is None else np.float32(v)
        yield "float32 + numpy.bool_", dict(has_orbit=np.bool_(o["has_orbit"]), f95=None if o["f95"] is None else [np.float32(x) for x in o["f95"]],
            M1_range=[np.float32(x) for x in o["M1_range"]], M_G=f32(o["M_G"]), M_G_corr=f32(o["M_G_corr"]), dcolour=f32(o["dcolour"]),
            A_G_gsp=f32(o["A_G_gsp"]), A_G_tge=f32(o["A_G_tge"]))
        yield "masked / NaN の欠損", dict(has_orbit=o["has_orbit"], f95=o["f95"], M1_range=o["M1_range"], M_G=o["M_G"], M_G_corr=o["M_G_corr"], dcolour=o["dcolour"],
            A_G_gsp=np.ma.masked if o["A_G_gsp"] is None else o["A_G_gsp"], A_G_tge=float("nan") if o["A_G_tge"] is None else o["A_G_tge"])
    bad = 0; tot = 0
    for n in range(1, 14):
        o = r4.build(n)
        for vname, kw in variants(o):
            a = build_input(n, solution=o["solution"], match="A", f95_frozen=o.get("f95_frozen"), **kw)
            got = r4.label(a)["label"]; tot += 1
            if got != base[n]: bad += 1; print("不一致", n, vname, base[n], "->", got)
    try:
        import pandas as pd
        a = build_input(8, True, "astrometric", f95=[0.0247, 0.0766], M1_range=[0.63, 1.03], M_G=6.46, M_G_corr=6.46, dcolour=0.42, A_G_gsp=pd.NA, A_G_tge=np.float32(1.2589))
        tot += 1
        if r4.label(a)["label"] != base[8]: bad += 1; print("pandas.NA 不一致")
    except ImportError:
        pass
    # CSV 経由（文字列）
    csvrow = dict(f95=("0.0523", "0.0991"), M1_range=("1.06", "1.87"), M_G="3.61", M_G_corr="3.21", dcolour="0.24", A_G_gsp="0.4042", A_G_tge="0.9811")
    a = build_input(4, True, "astrometric", f95=[parse_csv_number(x) for x in csvrow["f95"]], M1_range=[parse_csv_number(x) for x in csvrow["M1_range"]],
                    M_G=parse_csv_number(csvrow["M_G"]), M_G_corr=parse_csv_number(csvrow["M_G_corr"]), dcolour=parse_csv_number(csvrow["dcolour"]),
                    A_G_gsp=parse_csv_number(csvrow["A_G_gsp"], True), A_G_tge=parse_csv_number(csvrow["A_G_tge"], True))
    tot += 1; lab = r4.label(a)["label"]
    if lab != "BH非支持": bad += 1; print("CSV 不一致", lab)
    # 必須入力の欠損・不正な型は、黙って通さず例外にする
    for nm, fn in (("必須 M_G が masked", lambda: build_input(4, True, "astrometric", [0.05,0.1], [1,2], np.ma.masked, 3.2, 0.2, 0.4, 0.9)),
                   ("has_orbit が整数", lambda: build_input(4, 1, "astrometric", [0.05,0.1], [1,2], 3.6, 3.2, 0.2, 0.4, 0.9)),
                   ("数値が文字列", lambda: build_input(4, True, "astrometric", ["0.05",0.1], [1,2], 3.6, 3.2, 0.2, 0.4, 0.9))):
        tot += 1
        try: fn(); bad += 1; print("例外にならなかった:", nm)
        except (ValueError, TypeError): pass
    print(f"アダプタ自己テスト: {tot-bad}/{tot} 合格" + ("" if bad else "（参照実装の全 13 ラベルが、型と欠損の変形後も基準と一致）"))
