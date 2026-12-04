#!/usr/bin/env python3
"""Branch perf/mhc-prefill-fusion-stage2b GPU check, run inside dsv41-1017-exl3-tf.

Loads OUR cubin (mhc_prefill.cubin built from zig/mhc_prefill.cu by
scripts/build-mhc-prefill.sh) through the CUDA driver, resolves the four
kernels, and compares mhc_prefill_mega / li_mega bit-for-bit against the
upstream mhc_det reference (docker/patch/mhc_det.py + mhc_det.cu, vLLM kit
@98341aa) at T = 25, 32, 64, 128, 512, 1024, 8192.

Reference path: det_post() then gemm_pk() + norm("both") -- the composition
mhc_det.py's det_pre_delayed() performs, which is bitwise vLLM's stock.
"""
import ctypes
import json
import sys

sys.path.insert(0, "/work/ref")
import torch

torch.manual_seed(1017)
torch.cuda.init()

import mhc_det as md          # noqa: E402  (reference kernels)
import mhc_det_rt as rt       # noqa: E402  (NVRTC + driver launch)
from cuda.bindings import driver as cu

CUBIN = "/work/mhc_prefill.cubin"
TS = [25, 32, 64, 128, 512, 1024, 8192]
H = 5120
HC = 4
K = HC * H
SINKHORN = 20
POST_MULT = 1.0
NORM_EPS = 1e-6
RMS_EPS = 1e-5
HC_PRE_EPS = 1e-6
SK_EPS = 1e-6

RESULT = {"ts": TS, "runs": [], "kernels": {}}


def bits(t):
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def cmp(name, ref, got):
    same = torch.equal(bits(ref), bits(got))
    n = int((bits(ref) != bits(got)).sum()) if not same else 0
    tot = ref.numel()
    out = {"tensor": name, "bitwise": bool(same), "differing": n, "elements": tot}
    if not same:
        d = (ref.float() - got.float()).abs()
        out["max_abs"] = float(d.max())
        out["ref_absmax"] = float(ref.float().abs().max())
        out["max_rel"] = float((d.max() / ref.float().abs().max().clamp_min(1e-12)))
        out["rms_rel"] = float((d.pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt().clamp_min(1e-12)))
        # first differing element offset in the flattened view
        idx = (bits(ref) != bits(got)).flatten().nonzero()[0].item()
        out["first_diff_offset"] = int(idx)
    return out


def pointers(fn):
    rt.ensure_context()
    handle = rt._ok(cu.cuModuleLoadData(open(CUBIN, "rb").read()), "cuModuleLoadData")
    return handle, {
        n: rt.Function(rt._ok(cu.cuModuleGetFunction(handle, n.encode()), f"get {n}"), n)
        for n in ("mhc_prefill_mega", "mhc_prefill_li_mega", "mhc_prefill_post_li", "mhc_prefill_coef")
    }


def launch_mega(f, comb, post, resid, xin, premix, norm_w, fnp, scale, base, r_out, li_out,
                p_out, c_out, pre_out, t):
    a = [
        (comb.data_ptr(), ctypes.c_void_p), (post.data_ptr(), ctypes.c_void_p),
        (resid.data_ptr(), ctypes.c_void_p), (xin.data_ptr(), ctypes.c_void_p),
        (premix.data_ptr() if premix is not None else 0, ctypes.c_void_p),
        (norm_w.data_ptr(), ctypes.c_void_p), (fnp.data_ptr(), ctypes.c_void_p),
        (scale.data_ptr(), ctypes.c_void_p), (base.data_ptr(), ctypes.c_void_p),
        (r_out.data_ptr(), ctypes.c_void_p), (li_out.data_ptr(), ctypes.c_void_p),
        (p_out.data_ptr(), ctypes.c_void_p), (c_out.data_ptr(), ctypes.c_void_p),
        (pre_out.data_ptr(), ctypes.c_void_p),
        (t, ctypes.c_int), (NORM_EPS, ctypes.c_float), (RMS_EPS, ctypes.c_float),
        (HC_PRE_EPS, ctypes.c_float), (SK_EPS, ctypes.c_float), (POST_MULT, ctypes.c_float),
        (SINKHORN, ctypes.c_int),
    ]
    f.launch(((t + 15) // 16, 1, 1), (256,), 0, a)


def launch_li_mega(f, resid, premix, norm_w, fnp, scale, base, li_out, p_out, c_out,
                   pre_out, t):
    a = [
        (resid.data_ptr(), ctypes.c_void_p),
        (premix.data_ptr() if premix is not None else 0, ctypes.c_void_p),
        (norm_w.data_ptr(), ctypes.c_void_p), (fnp.data_ptr(), ctypes.c_void_p),
        (scale.data_ptr(), ctypes.c_void_p), (base.data_ptr(), ctypes.c_void_p),
        (li_out.data_ptr(), ctypes.c_void_p), (p_out.data_ptr(), ctypes.c_void_p),
        (c_out.data_ptr(), ctypes.c_void_p), (pre_out.data_ptr(), ctypes.c_void_p),
        (t, ctypes.c_int), (NORM_EPS, ctypes.c_float), (RMS_EPS, ctypes.c_float),
        (HC_PRE_EPS, ctypes.c_float), (SK_EPS, ctypes.c_float), (POST_MULT, ctypes.c_float),
        (SINKHORN, ctypes.c_int),
    ]
    f.launch(((t + 15) // 16, 1, 1), (256,), 0, a)


def reference(dk, fnp, x, residual, post_mix, comb_mix, pre_mix, norm_w, scale, base,
              r_ref=None, chunk=32):
    """det_post + gemm_pk + norm("both"), row-chunked at 32 (the det kernels' launch cap).
    Rows are independent, so the chunking is exact."""
    with torch.no_grad():
        if r_ref is None:
            r = md.det_post(dk, x, residual, post_mix.view(-1, 1), comb_mix)
        else:
            r = r_ref
        t = r.shape[0]
        post = torch.empty(t, 4, device=r.device, dtype=torch.float32)
        comb = torch.empty(t, 16, device=r.device, dtype=torch.float32)
        li = torch.empty(t, H, device=r.device, dtype=torch.bfloat16)
        np_ = torch.empty(t, 4, device=r.device, dtype=torch.float32)
        for lo in range(0, t, chunk):
            hi = min(lo + chunk, t)
            n = hi - lo
            mixes = torch.empty(md.SPLITS, n, 24, device=r.device, dtype=torch.float32)
            sqr = torch.empty(md.SPLITS, n, device=r.device, dtype=torch.float32)
            dk.gemm_pk(r[lo:hi].contiguous().view(n, K), fnp, mixes, sqr)
            dk.norm(mixes, sqr, scale, base, r[lo:hi].contiguous(),
                    None if pre_mix is None else pre_mix[lo:hi].contiguous(),
                    norm_w, post[lo:hi], comb[lo:hi], li[lo:hi], np_[lo:hi],
                    K, RMS_EPS, HC_PRE_EPS, SK_EPS, POST_MULT, SINKHORN, NORM_EPS)
        return r, post, comb, li, np_


def launch_post_li(f, comb, post, resid, xin, premix, norm_w, r_out, li_out, t):
    a = [(comb.data_ptr(), ctypes.c_void_p), (post.data_ptr(), ctypes.c_void_p),
         (resid.data_ptr(), ctypes.c_void_p), (xin.data_ptr(), ctypes.c_void_p),
         (premix.data_ptr() if premix is not None else 0, ctypes.c_void_p),
         (norm_w.data_ptr(), ctypes.c_void_p), (r_out.data_ptr(), ctypes.c_void_p),
         (li_out.data_ptr(), ctypes.c_void_p), (NORM_EPS, ctypes.c_float)]
    f.launch((t, 1, 1), (256,), 0, a)


def launch_coef(f, mixes, sqr, scale, base, post_out, comb_out, pre_out, t):
    a = [(mixes.data_ptr(), ctypes.c_void_p), (sqr.data_ptr(), ctypes.c_void_p),
         (scale.data_ptr(), ctypes.c_void_p), (base.data_ptr(), ctypes.c_void_p),
         (post_out.data_ptr(), ctypes.c_void_p), (comb_out.data_ptr(), ctypes.c_void_p),
         (pre_out.data_ptr(), ctypes.c_void_p), (t, ctypes.c_int),
         (md.SPLITS, ctypes.c_int), (K, ctypes.c_float), (RMS_EPS, ctypes.c_float),
         (HC_PRE_EPS, ctypes.c_float), (SK_EPS, ctypes.c_float),
         (POST_MULT, ctypes.c_float), (SINKHORN, ctypes.c_int)]
    f.launch((t, 1, 1), (32,), 0, a)


def main():
    handle, k = pointers(rt)
    RESULT["kernels"] = {n: "resolved" for n in k}
    dk = md.DetKernels()
    print("reference mhc_det kernels compiled", flush=True)

    for t in TS:
        g = torch.Generator(device="cuda").manual_seed(31 * t + 7)
        x = (torch.randn(t, H, device="cuda", generator=g) * 2).to(torch.bfloat16)
        residual = (torch.randn(t, 4, H, device="cuda", generator=g) * 4).to(torch.bfloat16)
        post_mix = (2 * torch.sigmoid(torch.randn(t, 4, device="cuda", generator=g))).contiguous()
        comb_mix = torch.softmax(torch.randn(t, 4, 4, device="cuda", generator=g) * 3, -1).contiguous()
        pre_mix = torch.softmax(torch.randn(t, 4, device="cuda", generator=g), -1).contiguous()
        norm_w = (torch.randn(H, device="cuda", generator=g) * 0.05 + 1).to(torch.bfloat16).contiguous()
        fn = torch.randn(24, K, device="cuda", generator=g, dtype=torch.float32) * 0.02
        fnp = md.pack_fn(fn)
        scale = torch.tensor([1.0, 1.0, 1.0], device="cuda", dtype=torch.float32)
        base = (torch.randn(24, device="cuda", generator=g) * 0.1).to(torch.float32)

        ref = reference(dk, fnp, x, residual, post_mix, comb_mix, pre_mix, norm_w, scale, base)

        r_out = torch.empty_like(residual)
        li_out = torch.empty(t, H, device="cuda", dtype=torch.bfloat16)
        p_out = torch.empty(t, 4, device="cuda", dtype=torch.float32)
        c_out = torch.empty(t, 16, device="cuda", dtype=torch.float32)
        pre_out = torch.empty(t, 4, device="cuda", dtype=torch.float32)
        launch_mega(k["mhc_prefill_mega"], comb_mix, post_mix, residual, x, pre_mix, norm_w,
                    fnp, scale, base, r_out, li_out, p_out, c_out, pre_out, t)
        torch.cuda.synchronize()

        entry = {"t": t, "mega": [
            cmp("residual", ref[0], r_out),
            cmp("post_mix", ref[1], p_out),
            cmp("comb_mix", ref[2], c_out.view(t, 16)),
            cmp("layer_input", ref[3], li_out),
            cmp("next_pre", ref[4], pre_out),
        ]}

        # li_mega has no post: reference is gemm+norm over the residual itself.
        r_li, p_li, c_li, li_li, np_li = reference(dk, fnp, None, residual, None, None,
                                                   pre_mix, norm_w, scale, base,
                                                   r_ref=residual)
        li2 = torch.empty(t, H, device="cuda", dtype=torch.bfloat16)
        p2 = torch.empty(t, 4, device="cuda", dtype=torch.float32)
        c2 = torch.empty(t, 16, device="cuda", dtype=torch.float32)
        pre2 = torch.empty(t, 4, device="cuda", dtype=torch.float32)
        launch_li_mega(k["mhc_prefill_li_mega"], residual, pre_mix, norm_w, fnp, scale, base,
                       li2, p2, c2, pre2, t)
        torch.cuda.synchronize()
        entry["li_mega"] = [
            cmp("post_mix", p_li, p2),
            cmp("comb_mix", c_li, c2.view(t, 16)),
            cmp("layer_input", li_li, li2),
            cmp("next_pre", np_li, pre2),
        ]
        # post_li: bitwise mhc_det_post + mhc_det_norm_li
        pr_out = torch.empty_like(residual)
        pli_out = torch.empty(t, H, device="cuda", dtype=torch.bfloat16)
        launch_post_li(k["mhc_prefill_post_li"], comb_mix, post_mix, residual, x, pre_mix,
                       norm_w, pr_out, pli_out, t)
        dk.post_norm_li(x, residual, post_mix.view(-1, 1), comb_mix, ref[0], pre_mix,
                        norm_w, ref[3], NORM_EPS)
        torch.cuda.synchronize()
        entry["post_li"] = [
            cmp("residual", ref[0], pr_out),
            cmp("layer_input", ref[3], pli_out),
        ]

        # coef: bitwise mhc_det_norm_coef on the reference GEMM's own mixes/sqr
        n = min(32, t)
        m2 = torch.empty(md.SPLITS, n, 24, device="cuda", dtype=torch.float32)
        s2 = torch.empty(md.SPLITS, n, device="cuda", dtype=torch.float32)
        dk.gemm_pk(ref[0][:n].contiguous().view(n, K), fnp, m2, s2)
        cp = torch.empty(n, 4, device="cuda", dtype=torch.float32)
        cc = torch.empty(n, 16, device="cuda", dtype=torch.float32)
        cn = torch.empty(n, 4, device="cuda", dtype=torch.float32)
        launch_coef(k["mhc_prefill_coef"], m2, s2, scale, base, cp, cc, cn, n)
        rp = torch.empty(n, 4, device="cuda", dtype=torch.float32)
        rc = torch.empty(n, 16, device="cuda", dtype=torch.float32)
        rn = torch.empty(n, 4, device="cuda", dtype=torch.float32)
        dk.norm(m2, s2, scale, base, ref[0][:n].contiguous(), pre_mix[:n].contiguous(),
                norm_w, rp, rc, torch.empty(n, H, device="cuda", dtype=torch.bfloat16), rn,
                K, RMS_EPS, HC_PRE_EPS, SK_EPS, POST_MULT, SINKHORN, NORM_EPS, part="coef")
        torch.cuda.synchronize()
        entry["coef"] = [
            cmp("post_mix", rp, cp),
            cmp("comb_mix", rc, cc),
            cmp("next_pre", rn, cn),
        ]
        RESULT["runs"].append(entry)
        print(json.dumps(entry), flush=True)

    RESULT["verdict"] = {
        "mega_all_bitwise": all(c["bitwise"] for r in RESULT["runs"] for c in r["mega"]),
        "li_mega_all_bitwise": all(c["bitwise"] for r in RESULT["runs"] for c in r["li_mega"]),
        "post_li_all_bitwise": all(c["bitwise"] for r in RESULT["runs"] for c in r["post_li"]),
        "coef_all_bitwise": all(c["bitwise"] for r in RESULT["runs"] for c in r["coef"]),
        "mega_residual_all_bitwise": all(next(c for c in r["mega"] if c["tensor"] == "residual")["bitwise"] for r in RESULT["runs"]),
    }
    json.dump(RESULT, open("/work/mhc-check.json", "w"), indent=1)
    print("VERDICT", RESULT["verdict"], flush=True)


if __name__ == "__main__":
    main()
