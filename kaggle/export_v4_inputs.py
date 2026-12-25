import json, os, sys
from pathlib import Path
import pyzx as zx

WORK = Path("/kaggle/working/op-T-imize")
os.chdir(WORK)
sys.path.insert(0, str(WORK))

import export_rm_tunnel_inputs as exp

SEED_DIR = WORK / "results" / "global_seeds"
QASM_DIR = WORK / "results" / "verified_zx_qasm"
ORIG_DIR = WORK / "circuits" / "qasm"
OUT_DIR = WORK / "results" / "rm_tunnel_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAMES = ("gf2^4_mult", "gf2^5_mult", "gf2^6_mult", "gf2^7_mult", "gf2^8_mult")

def best_existing_qasm(name: str) -> Path | None:
    cands = [p for p in QASM_DIR.glob(f"{name}*.qasm") if not p.name.endswith("_seed.qasm")]
    if not cands:
        return None
    scored = [(zx.Circuit.load(str(p)).to_basic_gates().tcount(), p) for p in cands]
    scored.sort(key=lambda t: t[0])
    return scored[0][1]

def export_one(tag: str, name: str, qasm_path: Path, use_views: bool) -> None:
    c_raw = zx.Circuit.load(str(qasm_path)).to_basic_gates()
    views = [("raw", c_raw)]
    if use_views and exp.fc is not None:
        try:
            for vn, cv in exp.fc._extract_views(c_raw):
                if isinstance(cv, zx.Circuit):
                    views.append((str(vn), cv.to_basic_gates()))
        except Exception:
            pass

    chosen = None
    for vn, cv in views:
        meta = exp.extract_largest_phase_block(cv)
        if meta is None:
            continue
        cand_key = (len(meta["odd_vecs"]), -cv.tcount())
        if chosen is None or cand_key > chosen[0]:
            chosen = (cand_key, vn, cv)

    assert chosen is not None
    _, vn, c_view = chosen
    view_qasm = OUT_DIR / f"{tag}_view_base.qasm"
    view_qasm.write_text(c_view.to_qasm())
    c_reload = zx.Circuit.load(str(view_qasm)).to_basic_gates()
    meta_r = exp.extract_largest_phase_block(c_reload)
    assert meta_r is not None

    meta_r["tag"] = tag
    meta_r["name"] = name
    meta_r["view_name"] = vn
    meta_r["orig_qasm"] = str(ORIG_DIR / f"{name}.qasm")
    meta_r["winner_qasm"] = str(view_qasm)
    meta_r["total_t"] = c_reload.tcount()
    meta_r["outside_t"] = c_reload.tcount() - len(meta_r["odd_vecs"])

    (OUT_DIR / f"{tag}_input.txt").write_text(
        f"{meta_r['r']} {len(meta_r['odd_vecs'])}\n" + " ".join(map(str, meta_r["odd_vecs"])) + "\n"
    )
    (OUT_DIR / f"{tag}_meta.json").write_text(json.dumps(meta_r))
    print(
        f"[EXPORTED] {tag:<22} | src={qasm_path.name:<28} | total={meta_r['total_t']:>3}T "
        f"| core m={len(meta_r['odd_vecs']):>3} (outside={meta_r['outside_t']:>2}T)",
        flush=True,
    )

for name in NAMES:
    sp = SEED_DIR / f"{name}_seed.qasm"
    if sp.exists():
        export_one(f"{name}__wallfree", name, sp, use_views=False)
    else:
        print(f"[SKIP] {name}__wallfree: missing {sp}", flush=True)

    bp = best_existing_qasm(name)
    if bp is not None:
        export_one(f"{name}__bestcont", name, bp, use_views=True)
