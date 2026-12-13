#!/usr/bin/env python3
"""Egitilmis PN modelini (yeniden egitmeden) guncel onbellek ve esleme kurallariyla yeniden olcer:
esik dogrulama bolumunde secilir, test bolumunde sadece olculur.

    python pn_yeniden_olc.py --cache cache/pn_v4 --run runs/pn_100 [--test]
"""
import argparse
import json
from pathlib import Path

import torch

from common import summarize
from evaluate import load_model
from train import CacheSplit, evaluate_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, s = load_model(run / "en_iyi.pt", device)
    cc = json.loads((Path(a.cache) / "config.json").read_text(encoding="utf-8"))
    for k in ("buyuk_nesne_esleme", "ignore_radius_px", "match_radius_px", "match_size_frac", "nms_px", "cok_olcek"):
        if k in cc:
            cfg[k] = cc[k]
    out = {}
    v = summarize(evaluate_split(model, CacheSplit(a.cache, "val"), cfg, device), cfg)
    (run / "dogrulama.json").write_text(json.dumps(dict(ozet=v, adim=s.get("step")), indent=1, ensure_ascii=False), encoding="utf-8")
    out["val"] = v
    if a.test:
        thr = [v["esik"][n] for n in v["esik"]]
        t = summarize(evaluate_split(model, CacheSplit(a.cache, "test"), cfg, device), cfg, thr=thr)
        (run / "test.json").write_text(json.dumps(dict(ozet=t, adim=s.get("step")), indent=1, ensure_ascii=False), encoding="utf-8")
        out["test"] = t
    print("OLCUM " + json.dumps({k: dict(sinif=x["sinif"], esik=x["esik"], sahte=x["sahte_tespit"],
                                         yok_sayilan=x["yok_sayilan_kaynak_ustunde"]) for k, x in out.items()}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
