# -*- coding: utf-8 -*-
"""
实验一：图像基础处理与特征提取（Windows 版）
1) 图像读取与显示（RGB 通道分离、灰度、HSV）
2) 图像滤波（均值/高斯/中值；高斯噪声、椒盐噪声；Sobel/Laplacian/Canny）
3) 直方图与均衡化（手动实现 + OpenCV 对比）
4) 特征点提取（Harris / SIFT / ORB 及匹配）

Windows 适配说明：
  * cv2.imread / cv2.imwrite 在 Windows 下不支持中文路径，本脚本统一改用
    np.fromfile + cv2.imdecode 读取，避免"路径含中文就返回 None"的问题；
  * 控制台默认 GBK，脚本启动时把 stdout 切到 UTF-8，且运行日志全部用英文输出；
  * 结果图用 matplotlib(Agg) 保存 PNG，不弹窗、不依赖桌面环境。

用法：
  python exp1_basic_win.py              # 只保存结果图与 metrics.json
  python exp1_basic_win.py --show 1     # 额外用 cv2 窗口逐张查看（需桌面环境，按任意键继续）
"""
import os, sys, json, time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figs")
os.makedirs(FIG, exist_ok=True)
np.random.seed(0)


def imread(path):
    """Windows 安全的读图：中文路径下 cv2.imread 会失败，改用二进制读入再解码"""
    if not os.path.exists(path):
        raise FileNotFoundError("图片不存在：" + path)
    buf = np.fromfile(path, dtype=np.uint8)      # 支持中文/空格路径
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("图片解码失败（文件可能损坏或不是图片）：" + path)
    return img


def imwrite(path, img):
    """Windows 安全的写图：同样绕开 cv2.imwrite 的中文路径限制"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError("编码失败：" + path)
    buf.tofile(path)


def save(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def show(ax, img, title, cmap=None):
    if img.ndim == 2:
        ax.imshow(img, cmap=cmap or "gray", vmin=0, vmax=255)
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.shape[2] == 3 else img)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


# ---------------------------------------------------------------- 1. 读取与色彩空间
def step1_color(img):
    b, g, r = cv2.split(img)
    z = np.zeros_like(b)
    # 单通道可视化：把目标通道放到对应位置，其余置零，得到"红/绿/蓝"显示效果
    r_vis = cv2.merge([z, z, r])
    g_vis = cv2.merge([z, g, z])
    b_vis = cv2.merge([b, z, z])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    show(axes[0, 0], img, "(a) Original BGR image")
    show(axes[0, 1], r_vis, "(b) R channel")
    show(axes[0, 2], g_vis, "(c) G channel")
    show(axes[0, 3], b_vis, "(d) B channel")
    show(axes[1, 0], gray, "(e) Gray image")
    show(axes[1, 1], cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), "(f) HSV pseudo-color")
    show(axes[1, 2], h, "(g) H channel")
    show(axes[1, 3], v, "(h) V channel")
    save(fig, "fig1_1_color_spaces.png")

    info = {
        "shape": list(img.shape),
        "mean_RGB": [float(r.mean()), float(g.mean()), float(b.mean())],
        "std_RGB": [float(r.std()), float(g.std()), float(b.std())],
        "corr_RG": float(np.corrcoef(r.ravel(), g.ravel())[0, 1]),
        "corr_RB": float(np.corrcoef(r.ravel(), b.ravel())[0, 1]),
        "corr_GB": float(np.corrcoef(g.ravel(), b.ravel())[0, 1]),
    }
    return gray, hsv, info


# ---------------------------------------------------------------- 2. 噪声与滤波
def add_gaussian_noise(img, sigma=20):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_sp_noise(img, ratio=0.05):
    out = img.copy()
    n = int(ratio * img.size)
    ys = np.random.randint(0, img.shape[0], n)
    xs = np.random.randint(0, img.shape[1], n)
    half = n // 2
    out[ys[:half], xs[:half]] = 255
    out[ys[half:], xs[half:]] = 0
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def step2_filter(gray):
    # ---- 2.1 三种线性/非线性滤波对比（无噪声 + 两种噪声）
    noisy_g = add_gaussian_noise(gray, 20)
    noisy_sp = add_sp_noise(gray, 0.05)
    configs = [("Mean k=5", lambda x: cv2.blur(x, (5, 5))),
               ("Gaussian k=5 s=1.5", lambda x: cv2.GaussianBlur(x, (5, 5), 1.5)),
               ("Median k=5", lambda x: cv2.medianBlur(x, 5))]
    rows = [("Original", gray), ("Gaussian noise s=20", noisy_g), ("Salt&Pepper 5%", noisy_sp)]
    table = {}
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for i, (rname, src) in enumerate(rows):
        show(axes[i, 0], src, f"{rname}")
        table[rname] = {}
        for j, (cname, fn) in enumerate(configs, start=1):
            out = fn(src)
            show(axes[i, j], out, f"{cname}  PSNR={psnr(gray, out):.2f}")
            table[rname][cname] = round(psnr(gray, out), 3)
    save(fig, "fig1_2_filters_denoise.png")

    # ---- 2.2 核尺寸 / sigma 对平滑程度的影响
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    show(axes[0, 0], gray, "gray")
    for j, k in enumerate([3, 7, 15], start=1):
        out = cv2.GaussianBlur(gray, (k, k), 0)
        show(axes[0, j], out, f"Gaussian k={k}")
    for j, s in enumerate([0.5, 2.0, 5.0], start=1):
        out = cv2.GaussianBlur(noisy_g, (0, 0), s)
        show(axes[1, j], out, f"de-noise sigma={s}")
    show(axes[1, 0], noisy_g, "Gaussian noise s=20")
    save(fig, "fig1_3_kernel_sigma.png")

    # ---- 2.3 边缘检测：Sobel / Laplacian / Canny
    blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.clip(np.sqrt(sobelx ** 2 + sobely ** 2), 0, 255).astype(np.uint8)
    sobel_x_vis = cv2.convertScaleAbs(sobelx)
    laplacian = cv2.convertScaleAbs(cv2.Laplacian(blur, cv2.CV_64F, ksize=3))
    canny_50100 = cv2.Canny(blur, 50, 100)
    canny_100200 = cv2.Canny(blur, 100, 200)
    canny_3030 = cv2.Canny(blur, 30, 30)  # 低阈值 + 无滞后 → 更碎

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8))
    show(axes[0, 0], gray, "(a) gray")
    show(axes[0, 1], sobel_x_vis, "(b) Sobel |Gx|")
    show(axes[0, 2], sobel_mag, "(c) Sobel magnitude")
    show(axes[0, 3], laplacian, "(d) Laplacian (abs)")
    show(axes[1, 0], canny_50100, "(e) Canny 50/100")
    show(axes[1, 1], canny_100200, "(f) Canny 100/200")
    show(axes[1, 2], canny_3030, "(g) Canny 30/30")
    axes[1, 3].axis("off")
    save(fig, "fig1_4_edge_detection.png")

    edge_stats = {
        "sobel_mag_nonzero_ratio": float((sobel_mag > 20).mean()),
        "laplacian_nonzero_ratio": float((laplacian > 20).mean()),
        "canny_50_100_pixels": int((canny_50100 > 0).sum()),
        "canny_100_200_pixels": int((canny_100200 > 0).sum()),
        "canny_30_30_pixels": int((canny_3030 > 0).sum()),
    }
    return table, edge_stats


# ---------------------------------------------------------------- 3. 直方图与均衡化
def hist_eq_manual(gray):
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0].min()
    total = gray.size
    lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255).clip(0, 255).astype(np.uint8)
    return lut[gray], lut, hist


def step3_hist(gray, img_bgr):
    eq_manual, lut, hist = hist_eq_manual(gray)
    eq_cv = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    # 在 HSV 的 V 通道上做均衡化，避免偏色
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    eq_color = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def cdf_curve(im):
        h = np.bincount(im.ravel(), minlength=256).astype(np.float64)
        return h / h.sum(), h.cumsum() / h.sum()

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    show(axes[0, 0], gray, "(a) Original gray")
    axes[1, 0].plot(cdf_curve(gray)[0], color="k")
    axes[1, 0].set_title("histogram of (a)", fontsize=9)
    axes[0, 1].imshow(eq_manual, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("(b) Manual equalization", fontsize=9)
    axes[0, 1].axis("off")
    axes[1, 1].plot(cdf_curve(eq_manual)[0], color="b")
    axes[1, 1].set_title("histogram of (b)", fontsize=9)
    show(axes[0, 2], clahe, "(c) CLAHE clip=2.0")
    axes[1, 2].plot(cdf_curve(clahe)[0], color="g")
    axes[1, 2].set_title("histogram of (c)", fontsize=9)
    save(fig, "fig1_5_hist_equalization.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    show(axes[0], img_bgr, "(a) original")
    show(axes[1], eq_color, "(b) equalize on V channel")
    show(axes[2], cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), "(c) HSV after equalization")
    save(fig, "fig1_6_color_equalization.png")

    stats = {
        "manual_vs_cv_max_abs_diff": int(np.abs(eq_manual.astype(int) - eq_cv.astype(int)).max()),
        "std_before": float(gray.std()), "std_after": float(eq_manual.std()),
        "entropy_before": float(-(np.bincount(gray.ravel(), minlength=256) / gray.size *
                                  np.log2(np.bincount(gray.ravel(), minlength=256) / gray.size + 1e-12)).sum()),
        "entropy_after": float(-(np.bincount(eq_manual.ravel(), minlength=256) / gray.size *
                                 np.log2(np.bincount(eq_manual.ravel(), minlength=256) / gray.size + 1e-12)).sum()),
    }
    return stats


# ---------------------------------------------------------------- 4. 特征点
def step4_features(gray, img_bgr):
    # ---- 4.1 Harris，不同阈值 / k
    gray_f = np.float32(gray)
    res_table = {}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    show(axes[0], img_bgr, "original")
    def harris_nms(resp, thr, min_dist=10, max_n=400):
        """阈值 + 按响应强度贪心 NMS，得到分布均匀的角点"""
        ys, xs = np.where(resp > thr * resp.max())
        order = np.argsort(resp[ys, xs])[::-1]
        keep = []
        for i in order:
            y, x = ys[i], xs[i]
            if all((y - ky) ** 2 + (x - kx) ** 2 >= min_dist ** 2 for ky, kx in keep):
                keep.append((y, x))
                if len(keep) >= max_n:
                    break
        return keep

    for ax, (thr, k) in zip(axes[1:], [(1e-3, 0.04), (1e-2, 0.04), (1e-2, 0.15)]):
        resp = cv2.cornerHarris(gray_f, 2, 3, k)
        keep = harris_nms(resp, thr, min_dist=12, max_n=400)
        vis = img_bgr.copy()
        for y, x in keep:
            cv2.circle(vis, (x, y), 4, (0, 0, 255), 1, lineType=cv2.LINE_AA)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Harris thr={thr:g}*max, k={k}\n{len(keep)} corners (NMS d=12)", fontsize=9)
        ax.axis("off")
        res_table[f"thr={thr:g},k={k}"] = len(keep)
    save(fig, "fig1_7_harris.png")

    # ---- 4.2 Harris vs Shi-Tomasi（goodFeaturesToTrack）
    st = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=10)
    res_table["shi_tomasi_500"] = int(len(st)) if st is not None else 0

    # ---- 4.3 SIFT / ORB 关键点与描述子
    sift = cv2.SIFT_create()
    t0 = time.time(); kp_s, des_s = sift.detectAndCompute(gray, None); t_sift = time.time() - t0
    orb = cv2.ORB_create(nfeatures=1000)
    t0 = time.time(); kp_o, des_o = orb.detectAndCompute(gray, None); t_orb = time.time() - t0

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    show(axes[0], img_bgr, "original")
    axes[1].imshow(cv2.cvtColor(cv2.drawKeypoints(img_bgr, kp_s, None,
                   flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS), cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"SIFT: {len(kp_s)} kp, {t_sift*1000:.0f} ms", fontsize=9); axes[1].axis("off")
    axes[2].imshow(cv2.cvtColor(cv2.drawKeypoints(img_bgr, kp_o, None,
                   flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS), cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"ORB: {len(kp_o)} kp, {t_orb*1000:.0f} ms", fontsize=9); axes[2].axis("off")
    save(fig, "fig1_8_sift_orb.png")

    # ---- 4.4 平移+旋转图像的匹配
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 1.0)   # 旋转 25°
    M[:, 2] += [40, 20]                                    # 再平移 (40,20)
    moved = cv2.warpAffine(img_bgr, M, (w, h), borderValue=(0, 0, 0))
    gray_m = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY)

    match_stats = {}
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    for ax, (name, k1, d1, k2, d2) in zip(axes, [
            ("SIFT + ratio 0.75", kp_s, des_s, *cv2.SIFT_create().detectAndCompute(gray_m, None)),
            ("ORB + ratio 0.75", kp_o, des_o, *cv2.ORB_create(nfeatures=1000).detectAndCompute(gray_m, None))]):
        bf = cv2.BFMatcher(cv2.NORM_L2 if "SIFT" in name else cv2.NORM_HAMMING, crossCheck=False)
        pairs = bf.knnMatch(d1, d2, k=2)
        good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        if len(good) >= 4:
            src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            inl = int(inliers.sum()) if inliers is not None else 0
        else:
            inl = 0
        match_stats[name] = {"good_matches": len(good), "ransac_inliers": inl,
                             "inlier_ratio": round(inl / max(len(good), 1), 3)}
        good_sorted = sorted(good, key=lambda m: m.distance)[:25]   # 只画距离最小的 25 条，便于观察
        vis = cv2.drawMatches(img_bgr, k1, moved, k2, good_sorted, None,
                              matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{name}: {len(good)} good matches (top-25 shown), {inl} RANSAC inliers", fontsize=10)
        ax.axis("off")
        # 用估计的单应矩阵把 moved 对齐回参考图，定量验证匹配质量
        if len(good) >= 4:
            warped = cv2.warpPerspective(moved, np.linalg.inv(H), (w, h))
            valid = warped.sum(2) > 0
            mad = float(np.abs(warped.astype(np.float32)[valid] - img_bgr.astype(np.float32)[valid]).mean())
            match_stats[name]["alignment_MAE"] = round(mad, 2)
            if "SIFT" in name:
                sift_align = (warped, mad)
    save(fig, "fig1_9_feature_matching.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    show(axes[0], img_bgr, "(a) reference")
    show(axes[1], sift_align[0], "(b) SIFT+RANSAC aligned")
    diff = cv2.absdiff(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sift_align[0], cv2.COLOR_BGR2GRAY))
    show(axes[2], diff, f"(c) abs diff, MAE={sift_align[1]:.2f}")
    save(fig, "fig1_11_alignment_check.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    show(axes[0], img_bgr, "(a) reference image")
    show(axes[1], moved, "(b) rotated 25 deg + translated (40,20)")
    save(fig, "fig1_10_matching_pair.png")

    feat = {"harris_counts": res_table,
            "sift_kp": len(kp_s), "sift_dim": int(des_s.shape[1]), "sift_time_ms": round(t_sift * 1000, 1),
            "orb_kp": len(kp_o), "orb_dim": int(des_o.shape[1]), "orb_time_ms": round(t_orb * 1000, 1),
            "matching": match_stats}
    return feat


def main():
    show = "--show" in sys.argv and sys.argv[sys.argv.index("--show") + 1:sys.argv.index("--show") + 2] == ["1"]
    img_path = os.path.join(os.path.dirname(BASE), "data", "lena.jpg")
    img = imread(img_path)
    # 统一缩小，保证报告图清晰且速度可控
    if img.shape[1] > 512:
        img = cv2.resize(img, (512, int(img.shape[0] * 512 / img.shape[1])), interpolation=cv2.INTER_AREA)
    gray, hsv, info1 = step1_color(img)
    table, edge_stats = step2_filter(gray)
    hist_stats = step3_hist(gray, img)
    feat = step4_features(gray, img)
    metrics = {"step1_color": info1, "step2_filter_psnr": table, "step2_edges": edge_stats,
               "step3_hist": hist_stats, "step4_features": feat}
    with open(os.path.join(BASE, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2)[:2500])

    print("\n===== 结果文件清单 =====")
    for f in sorted(os.listdir(FIG)):
        print("  figs/" + f)
    print("  metrics.json")
    print("全部完成，请在资源管理器中打开：" + FIG)
    if show:
        for f in ["fig1_1_color_spaces.png", "fig1_2_filters_denoise.png",
                  "fig1_4_edge_detection.png", "fig1_9_feature_matching.png"]:
            im = imread(os.path.join(FIG, f))
            cv2.imshow(f, im)
            print("按任意键继续：" + f)
            cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    if sys.platform == "win32":
        try:                      # Windows 控制台默认 GBK，避免中文报 UnicodeEncodeError
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
