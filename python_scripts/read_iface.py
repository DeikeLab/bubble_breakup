"""Reader for interface/iface_<istep>.bin (sandbox/my_funcs.h, output_iface).

header: int32 istep, float64 t, int32 nplic, int32 nthin, int32 nplic_cols, int32 nthin_cols (28 bytes)
then nplic x nplic_cols float32 (PLIC_COLS: x y z, normal gas->liquid, area, cell velocity)
then nthin x nthin_cols float32 (thin samples, columns in THIN_COLS).
"""
import sys
import numpy as np

PLIC_COLS = ["x", "y", "z", "nx", "ny", "nz", "area", "ux", "uy", "uz"]
THIN_COLS = PLIC_COLS[:7] + ["kb", "delta", "region",
                         "ux", "uy", "uz",
                         "dudx", "dudy", "dudz", "dvdx", "dvdy", "dvdz", "dwdx", "dwdy", "dwdz",
                         "p", "p_liq"]
HEAD = np.dtype([("istep", "<i4"), ("t", "<f8"), ("nplic", "<i4"), ("nthin", "<i4"), ("pcol", "<i4"), ("ncol", "<i4")])


def read_iface(path):
    """Return dict: istep, t, plic (nplic, 10) or None, thin (nthin, ncol)."""
    raw = np.fromfile(path, dtype=np.uint8)
    h = np.frombuffer(raw[:HEAD.itemsize].tobytes(), dtype=HEAD)[0]
    npl, nth, pcol, ncol = int(h["nplic"]), int(h["nthin"]), int(h["pcol"]), int(h["ncol"])
    body = np.frombuffer(raw[HEAD.itemsize:].tobytes(), dtype="<f4")
    if body.size != pcol * npl + ncol * nth:
        raise ValueError(f"{path}: size {body.size} floats, header says {pcol*npl} + {ncol*nth}")
    if pcol != len(PLIC_COLS):
        raise ValueError(f"{path}: {pcol} PLIC columns, reader knows {len(PLIC_COLS)}")
    if ncol != len(THIN_COLS):
        raise ValueError(f"{path}: {ncol} thin columns, reader knows {len(THIN_COLS)}")
    return {"istep": int(h["istep"]), "t": float(h["t"]),
            "plic": body[:pcol * npl].reshape(npl, pcol) if npl else None,
            "thin": body[pcol * npl:].reshape(nth, ncol)}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        d = read_iface(f)
        print(f, d["istep"], d["t"], 0 if d["plic"] is None else len(d["plic"]), len(d["thin"]))
