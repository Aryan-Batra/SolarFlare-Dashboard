import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"

import io
import gc
import math
import time
import shutil
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
import requests
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, label, center_of_mass
from huggingface_hub import hf_hub_download
import gradio as gr

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

torch.set_num_threads(1)
device = torch.device("cpu")

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SolarFlareDashboard/1.0"})

REPO_ID      = "Aryan-Batra/SolarFlare-Forecaster"
CACHE_PATH   = "pattern_bank_v3_cache.joblib"
V3_WEIGHTS   = "physics_solar_forecaster_v3.pt"
V3_META_PATH = "v3_calibration_meta.joblib"

class PhysicsInformedSolarForecasterV3(nn.Module):
    def __init__(self, num_tab_features=17):
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True))
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.seg_out = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(32, 2, 1),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.temp_attn = nn.Sequential(nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 1))
        self.tab_net = nn.Sequential(
            nn.Linear(num_tab_features, 96), nn.LayerNorm(96), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(96, 64), nn.GELU(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(512 + 64, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.25),
        )

        self.cls_6h_head  = nn.Linear(192, 3)
        self.cls_12h_head = nn.Linear(192, 3)
        self.cls_24h_head = nn.Linear(192, 3)
        self.flux_head    = nn.Linear(192, 1)
        self.temperature  = nn.Parameter(torch.ones(1) * 0.629)

    def forward(self, seq_x, tab_x):
        B, T, C, H, W = seq_x.shape
        x = seq_x.view(B * T, C, H, W)
        s0 = self.stem(x)
        f1 = self.layer1(s0)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        idx_last = torch.arange(T - 1, B * T, T, device=x.device)
        d1 = self.dec1(torch.cat([self.up1(f4[idx_last]), f3[idx_last]], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), f2[idx_last]], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), f1[idx_last]], dim=1))
        seg_logits = self.seg_out(d3)

        emb = self.pool(f4).view(B, T, 512)
        attn_w = F.softmax(self.temp_attn(emb), dim=1)
        vis_ctx = torch.sum(emb * attn_w, dim=1)
        fused = self.fusion_head(torch.cat([vis_ctx, self.tab_net(tab_x)], dim=1))

        return (
            self.cls_6h_head(fused),
            self.cls_12h_head(fused),
            self.cls_24h_head(fused),
            self.flux_head(fused).squeeze(1),
            seg_logits,
        )

MODEL_LOCK = threading.Lock()
MODEL_STATE = {"loaded": False, "dash_v3": None, "v3_meta": None, "bank_tab": None, "bank_df": None}

def get_models():
    if MODEL_STATE["loaded"]:
        return MODEL_STATE["dash_v3"], MODEL_STATE["v3_meta"], MODEL_STATE["bank_tab"], MODEL_STATE["bank_df"]

    with MODEL_LOCK:
        if MODEL_STATE["loaded"]:
            return MODEL_STATE["dash_v3"], MODEL_STATE["v3_meta"], MODEL_STATE["bank_tab"], MODEL_STATE["bank_df"]

        for fname in [CACHE_PATH, V3_WEIGHTS, V3_META_PATH]:
            if not os.path.exists(fname):
                dl = hf_hub_download(repo_id=REPO_ID, filename=fname, repo_type="model")
                shutil.copy(dl, fname)

        cached = joblib.load(CACHE_PATH)
        bank_tab = np.ascontiguousarray(cached["tab"], dtype=np.float32)
        bank_df = cached["df"][["ar_num", "end", "peak_flux"]].copy()
        del cached
        gc.collect()

        v3_meta = joblib.load(V3_META_PATH)
        dash_v3 = PhysicsInformedSolarForecasterV3(v3_meta.get("feature_count", 17)).to(device)
        state = torch.load(V3_WEIGHTS, map_location=device, weights_only=True)
        dash_v3.load_state_dict(state)
        del state
        dash_v3.eval()
        gc.collect()

        MODEL_STATE.update({
            "loaded": True,
            "dash_v3": dash_v3,
            "v3_meta": v3_meta,
            "bank_tab": bank_tab,
            "bank_df": bank_df,
        })
        return dash_v3, v3_meta, bank_tab, bank_df

SDO_MAG_URL = "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIB.jpg"
SDO_EXTRA_URLS = {
    "continuum": "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIIF.jpg",
    "aia_131":   "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_0131.jpg",
    "aia_171":   "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_0171.jpg",
    "aia_304":   "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_0304.jpg",
}
LIVE_CACHE = {}
TMP_DIR = os.path.join(os.getcwd(), "tmp_dashboard_imgs")
os.makedirs(TMP_DIR, exist_ok=True)

def fetch_image_fast(url, timeout=12):
    r = SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content)).convert("L")

def fetch_json_fast(url, timeout=10):
    r = SESSION.get(url, timeout=timeout)
    r.raise_for_status()
    return r.json()

def preserve_mag_scale(pil_img, size=(256, 256)):
    arr = np.asarray(pil_img.convert("L").resize(size), dtype=np.float32)
    return np.clip(arr - np.median(arr) + 127.5, 0.0, 255.0)

def to_goes(f):
    if f >= 1e-4: return f"X{f/1e-4:.1f}"
    if f >= 1e-5: return f"M{f/1e-5:.1f}"
    if f >= 1e-6: return f"C{f/1e-6:.1f}"
    if f >= 1e-7: return f"B{f/1e-7:.1f}"
    return f"A{max(1.0, f/1e-8):.1f}"

def stamp_and_save_jpg(pil_img, name, badge_text, is_nasa=True):
    img = pil_img.convert("RGB").resize((256, 256))
    draw = ImageDraw.Draw(img)
    bg_color  = (6, 95, 70) if is_nasa else (30, 58, 138)
    txt_color = (167, 243, 208) if is_nasa else (191, 219, 254)
    draw.rectangle([0, 232, 256, 256], fill=bg_color)
    draw.text((8, 238), badge_text, fill=txt_color)
    path = os.path.join(TMP_DIR, f"{name}_{int(time.time()*1000)}.jpg")
    img.save(path, format="JPEG", quality=88)
    return path

def crop_ar(disk_img, lat_deg, lon_deg, box_size=140):
    W, H = disk_img.size
    cx, cy, r_sun = W / 2.0, H / 2.0, 412.0
    lat_c = max(-86.0, min(86.0, float(lat_deg)))
    lon_c = max(-86.0, min(86.0, float(lon_deg)))
    lat, lon = np.radians(lat_c), np.radians(lon_c)
    px = int(cx + r_sun * np.cos(lat) * np.sin(lon))
    py = int(cy - r_sun * np.sin(lat))
    half = box_size // 2
    x1 = max(0, min(W - box_size, px - half))
    y1 = max(0, min(H - box_size, py - half))
    return disk_img.crop((x1, y1, x1 + box_size, y1 + box_size)).resize((256, 256))

def build_v3_unet_panels(mag_256, signed, fault_160, buildup_160):
    fault_256 = np.asarray(Image.fromarray((fault_160 * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    build_256 = np.asarray(Image.fromarray((buildup_160 * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0

    b_u8 = (np.clip(build_256 / (np.percentile(build_256, 99) + 1e-6), 0, 1) * 255).astype(np.uint8)
    build_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    build_rgb[..., 0] = np.clip(b_u8 * 1.4, 0, 255)
    build_rgb[..., 1] = np.clip((b_u8.astype(int) - 80) * 1.6, 0, 255)
    build_rgb[..., 2] = np.clip(90 - np.abs(b_u8.astype(int) - 64), 0, 255)

    base_rgb = np.stack([mag_256.astype(np.uint8)] * 3, axis=-1).copy()
    mask_bin = fault_256 > 0.45
    edge = binary_dilation(mask_bin, iterations=2) & (~mask_bin)
    base_rgb[mask_bin] = (0.65 * base_rgb[mask_bin] + 0.35 * np.array([250, 204, 21])).astype(np.uint8)
    base_rgb[edge] = [239, 68, 68]

    abs_m = np.abs(signed)
    core_rgb = np.stack([(mag_256 * 0.45).astype(np.uint8)] * 3, axis=-1)
    core_rgb[abs_m >= np.percentile(abs_m, 90)] = [249, 115, 22]

    heat_u8 = (np.clip(0.5 * fault_256 + 0.5 * (b_u8 / 255.0), 0, 1) * 255).astype(np.uint8)
    heat_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    heat_rgb[..., 0] = np.clip(heat_u8 * 1.5, 0, 255)
    heat_rgb[..., 1] = np.clip(255 - np.abs(heat_u8.astype(int) - 128) * 2, 0, 255)
    heat_rgb[..., 2] = np.clip(255 - heat_u8 * 1.5, 0, 255)
    mag_rgb = np.stack([mag_256.astype(np.uint8)] * 3, axis=-1)
    cam_pil = Image.fromarray((0.55 * mag_rgb + 0.45 * heat_rgb).astype(np.uint8))

    return Image.fromarray(build_rgb), Image.fromarray(base_rgb), Image.fromarray(core_rgb), cam_pil

def render_ordered_prob_bars(p_a, p_b, p_c, p_m, p_x, p6, p12, p24):
    tiers = [
        ("A-Class — Quiet Sun (No Impact)",                    p_a, "#10b981"),
        ("B-Class — Very Weak Background Activity",            p_b, "#3b82f6"),
        ("C-Class — Minor Flare (Minimal Earth Impact)",       p_c, "#f59e0b"),
        ("M-Class — Strong Flare (Brief Radio Blackouts)",     p_m, "#f97316"),
        ("X-Class — Severe Storm (Major Satellite/Grid Risk)", p_x, "#ef4444"),
    ]
    dominant_name, dominant_val, dominant_col = max(tiers, key=lambda x: x[1])
    rows_html = ""
    for label_txt, prob, color in tiers:
        pct = prob * 100.0
        rows_html += (
            f'<div style="margin-bottom:11px;">'
            f'<div style="display:flex; justify-content:space-between; font-size:13.5px; font-weight:600; margin-bottom:4px; color:#1e293b;">'
            f'<span>{label_txt}</span><span>{pct:.1f}%</span></div>'
            f'<div style="width:100%; background:#e2e8f0; border-radius:6px; height:12px; overflow:hidden;">'
            f'<div style="width:{min(100.0, max(1.0 if pct > 0.2 else 0.0, pct)):.1f}%; background:{color}; height:12px; border-radius:6px;"></div>'
            f'</div></div>'
        )

    horizon_html = (
        f'<div style="margin-top:14px; padding-top:12px; border-top:1px dashed #cbd5e1; font-size:12.5px; color:#334155;">'
        f'<div style="font-weight:700; color:#0f172a; margin-bottom:6px;">V3 MULTI-HORIZON STORM OUTLOOK (M1.0+ / X1.0+)</div>'
        f'<div style="display:flex; justify-content:space-between; gap:8px;">'
        f'<span style="background:#f8fafc; padding:6px 10px; border-radius:6px; border:1px solid #e2e8f0;"><b>6h:</b> M {p6[1]*100:.1f}% | X {p6[2]*100:.1f}%</span>'
        f'<span style="background:#f8fafc; padding:6px 10px; border-radius:6px; border:1px solid #e2e8f0;"><b>12h:</b> M {p12[1]*100:.1f}% | X {p12[2]*100:.1f}%</span>'
        f'<span style="background:#f8fafc; padding:6px 10px; border-radius:6px; border:1px solid #e2e8f0;"><b>24h:</b> M {p24[1]*100:.1f}% | X {p24[2]*100:.1f}%</span>'
        f'</div></div>'
    )

    return (
        f'<div style="padding:16px; border:1px solid #cbd5e1; border-radius:12px; background:#ffffff;">'
        f'<div style="font-size:12px; color:#64748b; font-weight:700; margin-bottom:4px;">24-HOUR FLARE PROBABILITY BY SEVERITY</div>'
        f'<div style="font-size:17px; font-weight:800; color:{dominant_col}; margin-bottom:14px;">Most Likely Outcome: {dominant_name.split("—")[0].strip()} ({dominant_val*100:.1f}%)</div>'
        f'{rows_html}{horizon_html}</div>'
    )

def fetch_live_magnetogram_only():
    try:
        with ThreadPoolExecutor(max_workers=4) as ex:
            f_mag  = ex.submit(fetch_image_fast, SDO_MAG_URL, 12)
            f_cont = ex.submit(fetch_image_fast, SDO_EXTRA_URLS["continuum"], 12)
            f_reg  = ex.submit(fetch_json_fast, "https://services.swpc.noaa.gov/json/solar_regions.json", 10)
            f_flr  = ex.submit(fetch_json_fast, "https://services.swpc.nasa.gov/json/goes/primary/xray-flares-7-day.json", 10)
            mag_disk  = f_mag.result()
            cont_disk = f_cont.result()
            regions   = f_reg.result()
            flares    = f_flr.result()
    except Exception as e:
        return gr.update(choices=[], value=None), None, f"NASA/NOAA Connection Timeout or Error: {e}. Click Step 1 again."

    latest_date = max(r["observed_date"] for r in regions)
    todays_ars  = [r for r in regions if r["observed_date"] == latest_date and r.get("region")]
    LIVE_CACHE.clear()
    LIVE_CACHE.update({"mag_disk": mag_disk, "cont_disk": cont_disk, "flares": flares, "date": latest_date})
    LIVE_CACHE["ars"] = {
        f"Sunspot AR {r['region']} (Lat {r.get('latitude',0):+d}°, Lon {r.get('longitude',0):+d}° | Type: {r.get('mag_class') or 'Simple'})": r
        for r in todays_ars
    }
    choices = list(LIVE_CACHE["ars"].keys())
    disk_path = stamp_and_save_jpg(mag_disk.resize((380, 380)), "live_full_disk", f"LIVE NASA SUN MAP ({latest_date})", is_nasa=True)
    return (
        gr.update(choices=choices, value=choices[0] if choices else None),
        disk_path,
        f"Loaded today's live NASA magnetic map ({latest_date} UTC) with **{len(choices)} active sunspot regions**."
    )

def predict_selected_ar(ar_label, force_nasa):
    try:
        if not ar_label or ar_label not in LIVE_CACHE.get("ars", {}):
            return "Please click **Step 1: Load Live NASA Sun Map** first.", "", None, None, None, None, None, None

        dash_v3, v3_meta, bank_tab, bank_df = get_models()

        r = LIVE_CACHE["ars"][ar_label]
        ar_id = r["region"]
        lat, lon = float(r.get("latitude", 0)), float(r.get("longitude", 0))

        scale = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}
        c_cnt, m_cnt, max_flux = 0, 0, 1e-8
        for fl in LIVE_CACHE["flares"]:
            if fl.get("active_region") == ar_id and fl.get("max_class"):
                s = fl["max_class"].strip()
                try:
                    flux = scale.get(s[0].upper(), 1e-8) * float(s[1:])
                    max_flux = max(max_flux, flux)
                    if flux >= 1e-6: c_cnt += 1
                    if flux >= 1e-5: m_cnt += 1
                except ValueError:
                    pass

        mag_pil = crop_ar(LIVE_CACHE["mag_disk"], lat, lon)
        mag_256 = preserve_mag_scale(mag_pil, size=(256, 256))
        signed  = mag_256 - 127.5
        abs_mag = np.abs(signed)
        pos_mask, neg_mask = signed > 35.0, signed < -35.0
        pil_zone = binary_dilation(pos_mask, iterations=3) & binary_dilation(neg_mask, iterations=3)
        gx, gy = np.abs(np.diff(signed, axis=1)), np.abs(np.diff(signed, axis=0))
        grad = np.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2)
        tot_flux, net_flux = float(np.sum(abs_mag)), float(np.sum(signed))
        r_val, pil_area = float(np.sum(abs_mag[pil_zone])), float(np.sum(pil_zone))

        strong_core = abs_mag > np.percentile(abs_mag, 92)
        labeled_pil, pil_frag_count = label(pil_zone)
        max_pil_len = float(np.max(np.bincount(labeled_pil.ravel())[1:])) if pil_frag_count > 0 else 0.0
        if np.any(pos_mask) and np.any(neg_mask):
            py, px = center_of_mass(pos_mask)
            ny, nx = center_of_mass(neg_mask)
            dipole_sep = float(np.hypot(py - ny, px - nx))
        else:
            dipole_sep = 0.0
        flux_compactness = float(np.sum(abs_mag[strong_core])) / (tot_flux + 1e-6)

        raw_tab_17 = np.array([[
            tot_flux, abs(net_flux)/(tot_flux + 1e-6), float(np.max(abs_mag)), float(np.percentile(abs_mag, 95)),
            float(np.mean(grad)), float(np.percentile(grad, 95)), r_val, pil_area,
            0.0, 0.0, float(np.log10(max_flux)), float(c_cnt), float(m_cnt),
            float(pil_frag_count), max_pil_len, dipole_sep, flux_compactness,
        ]], dtype=np.float32)

        tab_17_scaled = v3_meta["scaler_v3"].transform(raw_tab_17)
        tx17 = torch.tensor(tab_17_scaled, dtype=torch.float32, device=device)

        mag_160 = preserve_mag_scale(mag_pil, size=(160, 160)) / 255.0
        grad_full = np.pad(grad, ((0, 1), (0, 1)), mode="edge")
        grad_160 = np.asarray(Image.fromarray(np.clip(grad_full, 0, 255).astype(np.uint8)).resize((160, 160), Image.BILINEAR), dtype=np.float32) / 255.0

        # T=1 single-frame fast path (mathematically identical to T=4 identical copies, 4x faster on CPU)
        frame_2ch = np.stack([(mag_160 - 0.5) / 0.25, (grad_160 - 0.25) / 0.25], axis=0)
        seq_2ch = torch.tensor(frame_2ch[None, None], dtype=torch.float32, device=device)

        T_cal = float(v3_meta.get("temperature", 0.629))
        with torch.inference_mode():
            l6, l12, l24, flx_pred, msk_pred = dash_v3(seq_2ch, tx17)
            p6  = torch.sigmoid(l6 / T_cal)[0].cpu().numpy()
            p12 = torch.sigmoid(l12 / T_cal)[0].cpu().numpy()
            p24 = torch.sigmoid(l24 / T_cal)[0].cpu().numpy()
            fault_160   = torch.sigmoid(msk_pred)[0, 0].cpu().numpy()
            buildup_160 = torch.sigmoid(msk_pred)[0, 1].cpu().numpy()

        tab_dist = np.linalg.norm(bank_tab - tab_17_scaled[0, :13][None, :], axis=1)
        sims = np.exp(-0.22 * tab_dist)
        top5_idxs = np.argsort(sims)[::-1][:5]
        best_sim = float(sims[top5_idxs[0]])
        ds_ar_num = bank_df.iloc[top5_idxs[0]]["ar_num"]

        w5 = np.maximum(sims[top5_idxs], 1e-4) ** 4
        w5 /= np.sum(w5)
        analog_log_f = float(np.sum(w5 * np.log10(np.maximum(bank_df.iloc[top5_idxs]["peak_flux"].values.astype(float), 1e-9))))
        log_f = 0.75 * float(flx_pred.item()) + 0.25 * analog_log_f

        build_pil, contour_pil, core_pil, cam_pil = build_v3_unet_panels(mag_256, signed, fault_160, buildup_160)
        cont_pil = crop_ar(LIVE_CACHE["cont_disk"], lat, lon)

        mag_path  = stamp_and_save_jpg(Image.fromarray(mag_256.astype(np.uint8)), f"mag_{ar_id}", "LIVE NASA: Magnetic Field", is_nasa=True)
        cont_path = stamp_and_save_jpg(cont_pil, f"cont_{ar_id}", "LIVE NASA: Visible Sunspots", is_nasa=True)
        cam_path  = stamp_and_save_jpg(cam_pil,  f"cam_{ar_id}",  "V3 AI INSTABILITY HOTSPOT MAP", is_nasa=False)

        if bool(force_nasa):
            source_mode = f"**V3 Physics-Informed U-Net + Multi-Wavelength NASA Overlay** (Closest Past Sunspot: AR {ds_ar_num}, {best_sim*100:.0f}% match)"
            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = {k: ex.submit(fetch_image_fast, SDO_EXTRA_URLS[k], 12) for k in ["aia_131", "aia_171", "aia_304"]}
                extras = {k: crop_ar(fut.result(), lat, lon) for k, fut in futs.items()}
            e131_path = stamp_and_save_jpg(extras["aia_131"], f"131_{ar_id}", "LIVE NASA: Hot Flare Plasma", is_nasa=True)
            e171_path = stamp_and_save_jpg(extras["aia_171"], f"171_{ar_id}", "LIVE NASA: Magnetic Loops", is_nasa=True)
            e304_path = stamp_and_save_jpg(extras["aia_304"], f"304_{ar_id}", "LIVE NASA: Lower Atmosphere", is_nasa=True)
        else:
            source_mode = f"**V3 Physics-Informed Multi-Task U-Net Scan** (Closest Past Sunspot: AR {ds_ar_num}, {best_sim*100:.0f}% match)"
            e131_path = stamp_and_save_jpg(build_pil,   f"v3_shear_{ar_id}",   "V3 U-NET: Temporal Shear Buildup", is_nasa=False)
            e171_path = stamp_and_save_jpg(contour_pil, f"v3_contour_{ar_id}", "V3 U-NET: PIL Fault Contour", is_nasa=False)
            e304_path = stamp_and_save_jpg(core_pil,    f"core_{ar_id}",       "PHYSICS: High-Flux Core (>90%)", is_nasa=False)

        p_c_plus, p_m_plus, p_x_plus = float(p24[0]), float(p24[1]), float(p24[2])
        pred_flux = 10 ** log_f
        sigma = 0.42
        z = (log_f - (-7.0)) / (sigma * math.sqrt(2.0))
        p_b_plus = min(0.995, max(p_c_plus + 0.08, 0.5 * (1.0 + math.erf(z))))

        p_a_only = max(0.0, 1.0 - p_b_plus)
        p_b_only = max(0.0, p_b_plus - p_c_plus)
        p_c_only = max(0.0, p_c_plus - p_m_plus)
        p_m_only = max(0.0, p_m_plus - p_x_plus)
        p_x_only = max(0.0, p_x_plus)

        prob_html = render_ordered_prob_bars(p_a_only, p_b_only, p_c_only, p_m_only, p_x_only, p6, p12, p24)

        summary_lines = ["### 3 Most Similar Past Sunspots in NASA History (What Happened Next)"]
        for rank, idx in enumerate(top5_idxs[:3], 1):
            row = bank_df.iloc[idx]
            sim_pct = sims[idx] * 100
            true_f = float(row["peak_flux"])
            summary_lines.append(
                f"{rank}. **Sunspot AR {row['ar_num']}** (Observed `{str(row['end'])[:10]}`) — **{sim_pct:.0f}% match** → Produced a **`{to_goes(true_f)}`** flare within 24 hours"
            )

        if p_m_plus >= 0.32:
            status = "STORM WARNING — High Chance of Strong M/X Flare"
            earth_impact = "Brief high-frequency radio blackouts and minor satellite drag possible over the next 24 hours."
        elif p_c_plus >= 0.384:
            status = "MODERATE ACTIVITY — Minor C-Class Flares Likely"
            earth_impact = "Small solar flares possible; negligible impact on Earth's power grids or GPS."
        elif p_b_plus >= 0.50:
            status = "CALM / LOW ACTIVITY — Weak B-Class Heating"
            earth_impact = "Normal solar background conditions; no space weather disruptions expected."
        else:
            status = "QUIET SUN — Minimal Flare Risk"
            earth_impact = "Very quiet magnetic conditions; zero space weather impact expected."

        gc.collect()
        report = "\n".join([
            f"## Sunspot Region AR {ar_id} ({LIVE_CACHE['date']} UTC)",
            f"### {status}",
            source_mode,
            "",
            f"- **Expected Peak Flare (Next 24 Hours):** **`{to_goes(pred_flux)}`**",
            f"- **What This Means for Earth:** {earth_impact}",
            f"- **Chance of Minor Flare (`C1.0+`):** `{p_c_plus*100:.1f}%` | **Strong Storm (`M1.0+`):** `{p_m_plus*100:.1f}%` | **Severe Storm (`X1.0+`):** `{p_x_plus*100:.1f}%`",
            f"- **Short-Term Escalation (`M1.0+`):** **6h:** `{p6[1]*100:.1f}%` | **12h:** `{p12[1]*100:.1f}%` | **24h:** `{p24[1]*100:.1f}%`",
            "",
        ] + summary_lines)
        return report, prob_html, mag_path, cont_path, e131_path, e171_path, e304_path, cam_path
    except Exception:
        return f"### Error\n```python\n{traceback.format_exc()}\n```", "", None, None, None, None, None, None

with gr.Blocks() as demo:
    gr.Markdown("# Live Solar Flare Forecast Dashboard (V3 Physics-Informed Outlook)")
    with gr.Row():
        btn_fetch = gr.Button("Step 1: Load Live NASA Sun Map", variant="primary")
        ar_dropdown = gr.Dropdown(label="Step 2: Choose Active Sunspot Region", choices=[], allow_custom_value=True, interactive=True)
        chk_force_nasa = gr.Checkbox(label="Show Live Multi-Wavelength NASA AIA Panels", value=False)
        btn_predict = gr.Button("Step 3: Run 24-Hour Forecast", variant="secondary")
    live_status = gr.Markdown("Click **Step 1: Load Live NASA Sun Map** to begin.")

    with gr.Row():
        live_disk_img = gr.Image(label="Full Sun Magnetic Map (Live NASA)", type="filepath")
        live_cut_mag  = gr.Image(label="Sunspot Magnetic Field", type="filepath")
        live_cut_cont = gr.Image(label="Visible Sunspots", type="filepath")
        live_cut_131  = gr.Image(label="V3 Shear Buildup / Hot Flare Plasma", type="filepath")

    with gr.Row():
        live_cut_171  = gr.Image(label="V3 PIL Fault Contour / Corona Loops", type="filepath")
        live_cut_304  = gr.Image(label="High-Flux Core / Lower Atmosphere", type="filepath")
        live_cam_img  = gr.Image(label="V3 AI Instability Hotspot Map", type="filepath")

    with gr.Row():
        live_report = gr.Markdown()
        live_probs  = gr.HTML(label="Multi-Horizon Flare Probabilities")

    btn_fetch.click(fetch_live_magnetogram_only, outputs=[ar_dropdown, live_disk_img, live_status])
    btn_predict.click(
        predict_selected_ar,
        inputs=[ar_dropdown, chk_force_nasa],
        outputs=[live_report, live_probs, live_cut_mag, live_cut_cont, live_cut_131, live_cut_171, live_cut_304, live_cam_img]
    )

if __name__ == "__main__":
    # Pre-warm models in background right after port opens so Step 3 is instant
    threading.Thread(target=get_models, daemon=True).start()
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=gr.themes.Soft(primary_hue="amber", neutral_hue="slate"),
    )
