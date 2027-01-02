"""Follow-up 2 (plan in README, 2 Jan 2027): pathology encoder, full resolution, stain matching.
Configurations (image side only; head, genes, blocks unchanged):
  A DINOv2-S, hires, no stain matching (13 Dec / 25 Dec setup)      B DINOv2-S, full resolution
  C Phikon ViT-B/16, full resolution                                  D Phikon, full resolution, Reinhard to coronal
  E DINOv2-S, full resolution, Reinhard to coronal
Tests: coronal blocked CV (13 Dec genes), sagittal blocked CV (25 Dec genes), coronal -> sagittal (25 Dec cross genes).
Gates: TIFF lines up with the stored hires image (grey r > 0.9); A reproduces the old numbers within 0.005.
Needs _raw/visium_hne_adata.h5ad, _raw/sagittal_posterior/, _raw/fullres/{coronal,sagittal}.tif. Writes results/v3/."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, torch, tifffile
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "v3"; OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "cache" / "v3"; CACHE.mkdir(parents=True, exist_ok=True)
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MODELS = {"dinov2": "facebook/dinov2-small", "phikon": "owkin/phikon"}


def dense(m):
    return m.toarray() if hasattr(m, "toarray") else np.asarray(m)


def u8(img):
    img = np.asarray(img)
    return img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).astype(np.uint8)


def load_sections():
    a = ad.read_h5ad(ROOT / "_raw" / "visium_hne_adata.h5ad")
    if "counts" in a.layers:
        a.X = a.layers["counts"].copy(); sc.pp.normalize_total(a); sc.pp.log1p(a)
    s = sc.read_visium(ROOT / "_raw" / "sagittal_posterior"); s.var_names_make_unique()
    sc.pp.normalize_total(s); sc.pp.log1p(s)
    out = {}
    for name, d, tif in (("coronal", a, "coronal.tif"), ("sagittal", s, "sagittal.tif")):
        lib = list(d.uns["spatial"])[0]; sf = d.uns["spatial"][lib]["scalefactors"]
        out[name] = dict(ad=d, xy=np.asarray(d.obsm["spatial"], float), hires=u8(d.uns["spatial"][lib]["images"]["hires"])[..., :3],
                         scale=float(sf["tissue_hires_scalef"]), diam_full=float(sf["spot_diameter_fullres"]),
                         full=u8(tifffile.imread(ROOT / "_raw" / "fullres" / tif))[..., :3])
        print(name, d.shape, "hires", out[name]["hires"].shape, "full", out[name]["full"].shape, flush=True)
    return out


def alignment_gate(S):
    res = {}
    for name, d in S.items():
        h = d["hires"]; small = np.asarray(Image.fromarray(d["full"]).resize((h.shape[1], h.shape[0]), Image.BILINEAR))
        g1, g2 = h.mean(2).ravel(), small.mean(2).ravel()
        res[name] = round(float(np.corrcoef(g1, g2)[0, 1]), 4)
    return res


def tissue_lab_stats(img):
    """LAB mean/std over tissue pixels of a downsampled copy (tissue = not near-white background)."""
    f = max(1, img.shape[0] // 2000)
    sm = img[::f, ::f].astype(float) / 255
    lab = rgb2lab(sm).reshape(-1, 3)
    m = lab[:, 0] < 85
    return lab[m].mean(0), lab[m].std(0)


def reinhard(patch, src, tgt):
    lab = rgb2lab(patch.astype(float) / 255)
    lab = (lab - src[0]) / src[1] * tgt[1] + tgt[0]
    return u8(np.clip(lab2rgb(lab), 0, 1))


def patches(d, res, stain=None):
    if res == "hires":
        img, xy, half = d["hires"], d["xy"] * d["scale"], int(d["diam_full"] * d["scale"])
    else:
        img, xy, half = d["full"], d["xy"], int(d["diam_full"])
    for x, y in xy.astype(int):
        p = np.asarray(img[max(y - half, 0): y + half, max(x - half, 0): x + half])
        if stain is not None:
            p = reinhard(p, *stain)
        yield Image.fromarray(p).resize((224, 224))  # PIL default resample, as embed.py


def embed(cfg, name, d, enc, res, stain):
    path = CACHE / f"{cfg}_{name}.npy"
    if path.exists():
        return np.load(path)
    proc = AutoImageProcessor.from_pretrained(MODELS[enc])
    model = AutoModel.from_pretrained(MODELS[enc]).to(DEV).eval()
    feats, batch = [], []
    def flush():
        inp = proc(images=batch, return_tensors="pt", do_resize=False, do_center_crop=False).to(DEV)
        with torch.no_grad():
            h = model(**inp).last_hidden_state
        feats.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()); batch.clear()
    for im in patches(d, res, stain):
        batch.append(im)
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    X = np.concatenate(feats); np.save(path, X); print("embedded", cfg, name, X.shape, flush=True)
    return X


def ridge():
    return make_pipeline(StandardScaler(), PCA(128, random_state=0), RidgeCV(alphas=np.logspace(-1, 4, 12)))


def blocked_r(X, Y, xy):
    gx = np.digitize(xy[:, 0], np.quantile(xy[:, 0], np.linspace(0, 1, 7)[1:-1]))
    gy = np.digitize(xy[:, 1], np.quantile(xy[:, 1], np.linspace(0, 1, 7)[1:-1]))
    P = np.zeros_like(Y)
    for tr, te in GroupKFold(5).split(X, Y, groups=gx * 6 + gy):
        P[te] = ridge().fit(X[tr], Y[tr]).predict(X[te])
    return np.array([np.corrcoef(P[:, j], Y[:, j])[0, 1] for j in range(Y.shape[1])])


def cross_r(Xc, Yc, Xs, Ys):
    P = ridge().fit(Xc, Yc).predict(Xs)
    return np.array([np.corrcoef(P[:, j], Ys[:, j])[0, 1] for j in range(Ys.shape[1])])


def summ(r):
    r = np.asarray(r, float)
    return dict(genes=int(np.isfinite(r).sum()), median_r=round(float(np.nanmedian(r)), 3),
                n_r_gt_0_3=int((r > 0.3).sum()), n_r_gt_0_5=int((r > 0.5).sum()))


def boot_median_diff(r1, r2, n=2000, seed=0):
    rng = np.random.default_rng(seed); r1, r2 = np.asarray(r1), np.asarray(r2)
    idx = rng.integers(0, len(r1), (n, len(r1)))
    d = np.nanmedian(r1[idx], 1) - np.nanmedian(r2[idx], 1)
    return dict(diff=round(float(np.nanmedian(r1) - np.nanmedian(r2)), 3), ci95=[round(float(q), 3) for q in np.nanpercentile(d, [2.5, 97.5])])


if __name__ == "__main__":
    S = load_sections()
    gate_a = alignment_gate(S)
    print("alignment", gate_a, flush=True)
    if min(gate_a.values()) <= 0.9:
        json.dump(dict(alignment=gate_a, ok=False), open(OUT / "gate.json", "w"), indent=1)
        print("ALIGNMENT GATE FAILED; stopped as planned"); sys.exit(1)

    g13 = json.load(open(ROOT / "results" / "predict_summary.json"))["genes"]
    g_w = pd.read_csv(ROOT / "results" / "v2" / "section2_within_per_gene_r.csv")["gene"].tolist()
    g_x = pd.read_csv(ROOT / "results" / "v2" / "section2_cross_per_gene_r.csv")["gene"].tolist()
    A_, S_ = S["coronal"]["ad"], S["sagittal"]["ad"]
    Yc13, Ysw = dense(A_[:, g13].X), dense(S_[:, g_w].X)
    Ycx, Ysx = dense(A_[:, g_x].X), dense(S_[:, g_x].X)
    # secondary: genes detected in >= 10% of spots in both sections; (i) of the 49 cross genes, (ii) top-50 coronal HVGs among them
    det = lambda d, gs: np.asarray((d[:, gs].X > 0).mean(0)).ravel()
    shared = [g for g in A_.var_names if g in set(S_.var_names)]
    dc, ds = det(A_, shared), det(S_, shared)
    shared10 = [g for g, p, q in zip(shared, dc, ds) if p >= 0.1 and q >= 0.1]
    x49_10 = [g for g in g_x if g in set(shared10)]
    b = A_[:, shared10].copy(); sc.pp.highly_variable_genes(b, n_top_genes=50, flavor="seurat")
    hv10 = b.var_names[b.var.highly_variable].tolist()

    stain = {n: tissue_lab_stats(S[n]["full"]) for n in S}
    tgt = stain["coronal"]
    CFG = {"A": ("dinov2", "hires", False), "B": ("dinov2", "full", False), "C": ("phikon", "full", False),
           "D": ("phikon", "full", True), "E": ("dinov2", "full", True)}
    R, per_gene = {}, {}
    for cfg, (enc, res, st) in CFG.items():
        X = {n: embed(cfg, n, S[n], enc, res, (stain[n], tgt) if st else None) for n in S}
        rc = blocked_r(X["coronal"], Yc13, S["coronal"]["xy"])
        rs = blocked_r(X["sagittal"], Ysw, S["sagittal"]["xy"])
        rx = cross_r(X["coronal"], Ycx, X["sagittal"], Ysx)
        rx10 = cross_r(X["coronal"], dense(A_[:, x49_10].X), X["sagittal"], dense(S_[:, x49_10].X)) if x49_10 else np.array([])
        rhv = cross_r(X["coronal"], dense(A_[:, hv10].X), X["sagittal"], dense(S_[:, hv10].X))
        per_gene[cfg] = dict(coronal=rc, sagittal=rs, cross=rx, cross49_det10=rx10, cross_shared_hvg50=rhv)
        R[cfg] = dict(encoder=MODELS[enc], image=res, stain="reinhard_to_coronal" if st else "none",
                      coronal_blocked=summ(rc), sagittal_blocked=summ(rs), cross=summ(rx),
                      secondary=dict(cross49_det10=summ(rx10) if len(rx10) else None, cross_shared_hvg50=summ(rhv)))
        print(cfg, json.dumps(R[cfg]), flush=True)
        if cfg == "A":
            ok = (abs(R["A"]["coronal_blocked"]["median_r"] - 0.19) <= 0.005 and R["A"]["coronal_blocked"]["n_r_gt_0_3"] == 14
                  and abs(R["A"]["sagittal_blocked"]["median_r"] - 0.084) <= 0.005 and abs(R["A"]["cross"]["median_r"] - 0.049) <= 0.005)
            json.dump(dict(alignment=gate_a, reproduce_A=R["A"], ok=ok), open(OUT / "gate.json", "w"), indent=1)
            if not ok:
                print("REPRODUCTION GATE FAILED; stopped as planned"); sys.exit(1)

    comps = [("B", "A"), ("C", "A"), ("C", "B"), ("D", "C"), ("E", "B")]
    C = {f"{x}-{y}": {t: boot_median_diff(per_gene[x][t], per_gene[y][t]) for t in ("coronal", "sagittal", "cross")} for x, y in comps}
    best_cd = lambda t: max(R["C"][t]["median_r"], R["D"][t]["median_r"])
    lines = {"1_within_sagittal_best_CD_below_0_10": best_cd("sagittal_blocked") < 0.10,
             "2_cross_best_CD_at_or_below_0_05": best_cd("cross") <= 0.05,
             "3_stain_gain_below_0_02_both": (R["D"]["cross"]["median_r"] - R["C"]["cross"]["median_r"] < 0.02)
                                              and (R["E"]["cross"]["median_r"] - R["B"]["cross"]["median_r"] < 0.02),
             "4_C_coronal_gain_over_A_below_0_02": R["C"]["coronal_blocked"]["median_r"] - R["A"]["coronal_blocked"]["median_r"] < 0.02}
    res = dict(configs=R, comparisons_median_diff_boot95=C, failure_lines_hit=lines,
               secondary_gene_sets=dict(shared_det10=len(shared10), cross49_det10=x49_10, shared_hvg50=hv10),
               stain_lab_stats={n: dict(mean=[round(float(v), 2) for v in stain[n][0]], std=[round(float(v), 2) for v in stain[n][1]]) for n in stain})
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    rows = []
    for cfg in per_gene:
        for t, r in per_gene[cfg].items():
            gs = {"coronal": g13, "sagittal": g_w, "cross": g_x, "cross49_det10": x49_10, "cross_shared_hvg50": hv10}[t]
            rows += [dict(config=cfg, test=t, gene=g, r=round(float(v), 4)) for g, v in zip(gs, r)]
    pd.DataFrame(rows).to_csv(OUT / "per_gene_r.csv", index=False)
    print(json.dumps(dict(lines=lines, comparisons=C), indent=1))
