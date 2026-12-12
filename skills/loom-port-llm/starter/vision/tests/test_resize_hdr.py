"""Header-driven resize kernels (the encoder program's first two launches) vs preprocess.py (llama.cpp's
Pillow-compatible resample). Coefficients are computed in F32 on the device, so a few pixels may differ by 1.
bilinear_aa (choice vision.preprocess = hf-bilinear) is torch's antialiased bilinear on uint8: its coefficients are F64 and
its fixed-point precision comes from header words 8 and 9, so every byte equals preprocess.aa_resize.
A size with a sixth number resizes the second plane of a frame pair (that many channels, header words 6 and 7)."""
import os, sys, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen_component as GC, vk_common as V, preprocess as PP
d = os.environ.get("VISION_TEST_DIR", os.path.join(tempfile.gettempdir(), "loom_vision_tests")); os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(7); ok = True
for filt in ["bicubic", "lanczos", "bilinear_aa"]:
    aa = filt == "bilinear_aa"
    (hn, hs), (vn, vs), (h2n, h2s) = GC.resize_kernels(filt, True); cases = []; refs = []
    sizes = [(800, 500, 816, 480, 3), (640, 480, 624, 480, 4), (300, 1200, 288, 1152, 3), (500, 300, 480, 288, 3, 4)]
    if aa:   # both sides up, both sides far down (a precision above 14), one side unchanged in each direction
        sizes += [(198, 248, 256, 288, 3), (1600, 1200, 192, 160, 4), (416, 346, 416, 352, 3), (402, 346, 416, 352, 4, 3)]
    for (sw, sh, dw, dh, cin, *two) in sizes:
        img = rng.integers(0, 256, (sh, sw, cin)).astype(np.uint8)
        off = 64 + 160
        hdr = np.zeros(16, np.int32); hdr[:6] = [sw, sh, cin, off, dw, dh]
        planes = [img]
        if two:
            planes.append(rng.integers(0, 256, (sh, sw, two[0])).astype(np.uint8)); hdr[6:8] = [off + img.size, two[0]]
        payload = np.zeros(off + sum(p.size for p in planes), np.uint8); payload[off:] = np.concatenate([p.reshape(-1) for p in planes])
        if aa:
            hdr[8:10] = [PP.aa_weights(sw, dw)[4], PP.aa_weights(sh, dh)[4]]
        payload[:64] = hdr.view(np.uint8)
        rgb = np.ascontiguousarray(planes[-1][..., :3])
        refs.append((f"got_{filt}_{sw}.npy", PP.aa_resize(rgb, dw, dh) if aa else PP.resize(rgb, dw, dh, filt)))
        c = V.Case(f"t_resize_{filt}_{sw}x{sh}_{cin}" + (f"_plane2_{two[0]}" if two else ""), d)
        ow = c.lit(dw); mr = c.lit(4096); oh = c.lit(dh)
        pa = c.arr(payload); wide = c.out((4096 * dw * 3,), "i8"); pix = c.out((dh * dw * 3,), "i8")
        c.launch(h2n if two else hn, [ow, mr], [ow, mr, pa, wide]); c.launch(vn, [oh, ow], [oh, ow, pa, wide, pix])
        c.lines.append(f'  check.file.write.npy value({pix[0]}) path("{refs[-1][0]}") mode(always) : {pix[1]}'); cases.append(c)
    V.run(hs + "\n" + vs + "\n" + h2s, cases, d)
    for fn, ref in refs:
        got = np.load(os.path.join(d, fn)).view(np.uint8).reshape(ref.shape).astype(int)
        diff = np.abs(got - ref.astype(int)); good = diff.max() == 0 if aa else diff.max() <= 1 and (diff > 0).mean() < 0.01
        print(("PASS" if good else "FAIL"), fn, "max diff", diff.max(), "fraction differing", round(float((diff > 0).mean()), 5)); ok &= bool(good)
sys.exit(0 if ok else 1)
