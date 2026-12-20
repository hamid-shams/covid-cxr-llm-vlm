"""Procedure figures for the manuscript: study pipeline, image preprocessing, prompt/QLoRA scoring."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import os
from paths import FIGURES
# Example images for one patient (A000801): natural-style PNG, U-Net lung mask, final chest crop.
EX = os.environ.get("SBU_EXAMPLE_DIR", str(__import__("pathlib").Path(__file__).resolve().parents[1] / "example"))

plt.rcParams.update({"font.family": "DejaVu Sans"})
NAVY, TEAL, ORANGE, PURPLE, RED, GREY = "#1f3864", "#2e8b8b", "#d9772b", "#6a4c9c", "#c0392b", "#7f7f7f"
LIGHT = {NAVY: "#e8edf6", TEAL: "#e3f3f2", ORANGE: "#fbeee3", PURPLE: "#efe9f6", RED: "#f9e6e4", GREY: "#f1f1f1"}

LINE = "#4d4d4d"

def box(ax, x, y, w, h, title, body, col, tsize=10, bsize=8.2, hh=0.42):
    """Box whose outline is exactly (x, y, w, h); coloured header band clipped to the rounded outline."""
    r = 0.10
    outline = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=LIGHT[col], ec="none", zorder=2)
    ax.add_patch(outline)
    head = plt.Rectangle((x, y + h - hh), w, hh, fc=col, ec="none", zorder=3); ax.add_patch(head); head.set_clip_path(outline)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc="none", ec=col, lw=1.5, zorder=4))
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center", color="white", fontsize=tsize, weight="bold", zorder=5)
    if body:
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center", color="#222222", fontsize=bsize, linespacing=1.5, zorder=5)

def arrow(ax, a, b, col=LINE, ls="-"):
    """Arrow from point a to point b; both points are placed exactly on box borders."""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=col, ls=ls,
                                 shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", zorder=6))

def line(ax, xs, ys, col=LINE, ls="-"):
    ax.plot(xs, ys, color=col, lw=1.5, ls=ls, solid_capstyle="butt", solid_joinstyle="miter", zorder=6)

def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=250); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax

# ---------- Figure 1: study pipeline (units are inches) ----------
fig, ax = canvas(11, 5.6)
box(ax, 0.20, 3.30, 2.20, 2.00, "1  Data", "COVID-19-NY-SBU\n(TCIA / NCI IDC)\n1,384 patients\nclinical data + imaging", NAVY)
box(ax, 0.20, 0.30, 2.20, 2.50, "2  Cohort", "1,384 → 1,025 inpatients\n→ 958 with AP/PA film ±1 day\n→ 955 (−3: image quality)\n→ 203 ever ventilated screened\n→ 925 (−30: support device,\n   physician-confirmed)\nn = 925  (153 deaths, 16.5%)", NAVY)
arrow(ax, (1.30, 3.30), (1.30, 2.80))
box(ax, 2.95, 3.30, 2.25, 2.00, "3a  Admission record", "40 variables: age group,\ncomorbidities, symptoms,\nfirst vital signs and labs\n→ short plain-text paragraph", TEAL)
box(ax, 2.95, 0.30, 2.25, 2.50, "3b  Chest radiograph", "U-Net (ResNet34) lung\nsegmentation, trained\non COVID-QU-Ex\n\n→ keep lung hull, flat lower\n   edge; mask the rest\n→ 448 × 448 pixels", TEAL)
# cohort -> record and radiograph
line(ax, [2.40, 2.68], [1.55, 1.55]); line(ax, [2.68, 2.68], [1.55, 4.30])
arrow(ax, (2.68, 4.30), (2.95, 4.30)); arrow(ax, (2.68, 1.55), (2.95, 1.55))
box(ax, 5.75, 4.00, 2.45, 1.30, "4a  Conventional models", "Logistic regression\nRandom forest · XGBoost\n(nested tuning)", ORANGE, bsize=8)
box(ax, 5.75, 2.20, 2.45, 1.40, "4b  LLM  (Qwen2.5-3B)", "Input: record\nzero-shot → QLoRA fine-tuning", PURPLE, bsize=8)
box(ax, 5.75, 0.30, 2.45, 1.60, "4c  VLM  (Qwen2.5-VL-3B)", "Inputs: record · chest X-ray\n· record + chest X-ray\nzero-shot → QLoRA fine-tuning", PURPLE, bsize=8)
# record -> all three model families; radiograph -> VLM
line(ax, [5.20, 5.47], [4.30, 4.30]); line(ax, [5.47, 5.47], [1.30, 4.65])
for yy in (4.65, 2.90, 1.30): arrow(ax, (5.47, yy), (5.75, yy))
arrow(ax, (5.20, 0.70), (5.75, 0.70))
box(ax, 8.75, 2.20, 2.05, 3.10, "5  Evaluation", "5-fold cross-validation\n(stratified by death and age)\nevery patient scored\nout-of-fold\n\nAUROC · Brier · calibration\nbootstrap 95% CIs\n\nimage ablation:\nrecord vs record + X-ray", RED, bsize=8)
box(ax, 8.75, 0.30, 2.05, 1.45, "6  Combination", "Out-of-fold stacking\nXGBoost + LLM\n(± VLM scores)", GREY, bsize=8)
# model scores -> evaluation; evaluation -> combination
for yy in (4.65, 2.90, 1.10): line(ax, [8.20, 8.48], [yy, yy])
line(ax, [8.48, 8.48], [1.10, 4.65]); arrow(ax, (8.48, 3.75), (8.75, 3.75))
arrow(ax, (9.775, 2.20), (9.775, 1.75))
fig.savefig(FIGURES/"fig_pipeline.png", facecolor="white"); fig.savefig(FIGURES/"fig_pipeline.tif", facecolor="white", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)

# ---------- Figure 2: image preprocessing ----------
nat = np.array(Image.open(f"{EX}/natural.png").convert("L"))
mask = np.array(Image.open(f"{EX}/mask.png").convert("L").resize(nat.shape[::-1], Image.NEAREST)) > 127
crop = np.array(Image.open(f"{EX}/chest.png").convert("L").resize((448, 448)))
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=220, gridspec_kw={"wspace": 0.06})
axs[0].imshow(nat, cmap="gray"); axs[0].set_title("a  Admission radiograph", loc="left", fontsize=11, weight="bold", color=NAVY)
axs[1].imshow(nat, cmap="gray"); ov = np.zeros((*mask.shape, 4)); ov[mask] = (0.18, 0.55, 0.55, 0.45); axs[1].imshow(ov)
axs[1].contour(mask, levels=[0.5], colors=["#2ee6d6"], linewidths=1.2)
# Region kept, as in notebooks/03_chest_crops.ipynb: convex hull of the lung mask plus the two lower corners of its
# bounding box (flat lower edge), dilated; pixels outside it are set to black before cropping to a square.
import cv2
m8 = mask.astype(np.uint8); bx, by, bw, bh = cv2.boundingRect(m8)
pts = np.vstack([cv2.findNonZero(m8).reshape(-1, 2), [[bx, by + bh - 1], [bx + bw - 1, by + bh - 1]]]).astype(np.int32)
hull = np.zeros_like(m8); cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
k = max(3, int(round(7 * nat.shape[0] / 256))); hull = cv2.dilate(hull, np.ones((k, k), np.uint8))
axs[1].contour(hull, levels=[0.5], colors=["#ffb000"], linewidths=1.6, linestyles="--")
axs[1].set_title("b  Lung mask + region kept", loc="left", fontsize=11, weight="bold", color=NAVY)
axs[2].imshow(crop, cmap="gray"); axs[2].set_title("c  Chest crop (VLM input)", loc="left", fontsize=11, weight="bold", color=NAVY)
for a in axs: a.set_xticks([]); a.set_yticks([]); [s.set_edgecolor("#bbbbbb") for s in a.spines.values()]
axs[2].text(0.98, 0.02, "448 × 448", transform=axs[2].transAxes, ha="right", va="bottom", color="white", fontsize=8.5)
fig.savefig(FIGURES/"fig_preprocess.png", bbox_inches="tight", facecolor="white"); fig.savefig(FIGURES/"fig_preprocess.tif", bbox_inches="tight", facecolor="white", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)

# ---------- Figure 3: prompt, model and scoring (units are inches) ----------
fig, ax = canvas(11, 5.2)
ax.add_patch(FancyBboxPatch((0.20, 0.30), 3.80, 4.60, boxstyle="round,pad=0,rounding_size=0.10", fc="#fafafa", ec=GREY, lw=1.3))
ax.text(0.45, 4.62, "Prompt", fontsize=11, weight="bold", color=NAVY, va="top")
img_ax = fig.add_axes([0.45 / 11, 2.80 / 5.2, 1.35 / 11, 1.35 / 5.2]); img_ax.imshow(crop, cmap="gray"); img_ax.set_xticks([]); img_ax.set_yticks([])
[s.set_edgecolor("#999999") for s in img_ax.spines.values()]
ax.text(2.00, 4.05, "\"The image is this patient's\nchest X-ray from admission.\"", fontsize=8.2, style="italic", va="top", color="#333333")
ax.text(2.00, 3.30, "(image runs only)", fontsize=7.5, color=GREY, va="top")
ax.text(0.45, 2.50, "Current patient at admission:\nAge 18–59. Symptoms: cough, fever …\nOxygen saturation 94%, respiratory\nrate 18/min, lymphocytes 0.66 K/µL,\nCRP 11.7 mg/dL, ferritin 2082 ng/mL …\n\nWill the current patient die in the\nhospital? Answer Yes or No.",
        fontsize=7.6, va="top", family="DejaVu Sans Mono", color="#222222", linespacing=1.4)
# model block
ax.add_patch(FancyBboxPatch((4.60, 0.80), 2.70, 3.60, boxstyle="round,pad=0,rounding_size=0.10", fc=LIGHT[PURPLE], ec=PURPLE, lw=1.5))
ax.text(5.95, 4.12, "Qwen2.5(-VL)-3B-Instruct", ha="center", va="center", fontsize=9.5, weight="bold", color=PURPLE)
for yy in (3.25, 2.57, 1.89, 1.21):
    ax.add_patch(FancyBboxPatch((4.80, yy), 1.65, 0.50, boxstyle="round,pad=0,rounding_size=0.06", fc="#d9d2e9", ec="#9b8cc4", lw=1))
    ax.text(5.625, yy + 0.25, "frozen layer (4-bit NF4)", ha="center", va="center", fontsize=7.2, color="#4b3f72")
    ax.add_patch(FancyBboxPatch((6.55, yy), 0.55, 0.50, boxstyle="round,pad=0,rounding_size=0.06", fc=ORANGE, ec=ORANGE))
    ax.text(6.825, yy + 0.25, "LoRA", ha="center", va="center", fontsize=7.2, color="white", weight="bold")
ax.text(5.95, 0.98, "only LoRA adapters are trained (r = 16, α = 32)", ha="center", va="center", fontsize=7, color="#4b3f72")
arrow(ax, (4.00, 2.60), (4.60, 2.60))
# scoring and training
box(ax, 7.90, 3.00, 2.90, 1.60, "Next-token logits", "logit(\"Yes\") − logit(\"No\")\n= risk score s", RED, tsize=9.5, bsize=9)
box(ax, 7.90, 0.60, 2.90, 1.80, "Training & evaluation", "loss = BCE(σ(s), died)\nAdamW · 3 epochs · batch 8\nσ(s) → AUROC, Brier", GREY, tsize=9.5, bsize=8.5)
arrow(ax, (7.30, 3.80), (7.90, 3.80))
arrow(ax, (9.35, 3.00), (9.35, 2.40))
arrow(ax, (7.90, 1.50), (7.30, 1.50), col=ORANGE, ls="--")
ax.text(7.60, 1.58, "update\nLoRA", ha="center", va="bottom", fontsize=7, color=ORANGE)
fig.savefig(FIGURES/"fig_model.png", facecolor="white"); fig.savefig(FIGURES/"fig_model.tif", facecolor="white", dpi=600, pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)
print("done")
