"""Reader for interface/iface_<istep>.bin (sandbox/my_funcs.h, output_iface).

header: int32 istep, float64 t, int32 nplic, int32 nthin, int32 nthin_cols (24 bytes, no padding)
then nplic x 7 float32 (PLIC: x y z, normal gas->liquid, area), nplic = 0
then nthin x nthin_cols float32 (thin samples, columns in THIN_COLS).
"""
import sys
import numpy as np

PLIC_COLS = ["x", "y", "z", "nx", "ny", "nz", "area"]
THIN_COLS = PLIC_COLS + ["kb", "delta", "region",
                         "ux", "uy", "uz",
                         "dudx", "dudy", "dudz", "dvdx", "dvdy", "dvdz", "dwdx", "dwdy", "dwdz",
                         "p", "p_liq"]
HEAD = np.dtype([("istep", "<i4"), ("t", "<f8"), ("nplic", "<i4"), ("nthin", "<i4"), ("ncol", "<i4")])


def read_iface(path):
    """Return dict: istep, t, plic (nplic, 7) or None, thin (nthin, ncol)."""
    raw = np.fromfile(path, dtype=np.uint8)
    h = np.frombuffer(raw[:HEAD.itemsize].tobytes(), dtype=HEAD)[0]
    npl, nth, ncol = int(h["nplic"]), int(h["nthin"]), int(h["ncol"])
    body = np.frombuffer(raw[HEAD.itemsize:].tobytes(), dtype="<f4")
    if body.size != 7 * npl + ncol * nth:
        raise ValueError(f"{path}: size {body.size} floats, header says {7*npl} + {ncol*nth}")
    if ncol != len(THIN_COLS):
        raise ValueError(f"{path}: {ncol} thin columns, reader knows {len(THIN_COLS)}")
    return {"istep": int(h["istep"]), "t": float(h["t"]),
            "plic": body[:7 * npl].reshape(npl, 7) if npl else None,
            "thin": body[7 * npl:].reshape(nth, ncol)}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        d = read_iface(f)
        print(f, d["istep"], d["t"], 0 if d["plic"] is None else len(d["plic"]), len(d["thin"]))
