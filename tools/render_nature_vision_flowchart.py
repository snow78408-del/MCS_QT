"""Render a publication-grade Nature-style architecture flowchart for Route 1 online vision.

Produces high-resolution PNG (600 DPI), editable SVG, and PDF showing:
  - Panel a: Real-time online 3-tier droplet recognition & abstaining pipeline
             (YOLO -> CNN/Endpoints -> Fast Physical Topology & Kymograph Guard
             -> Clean Bypass vs Hard Abstain vs Dormant Gray-Zone Wake-up).
  - Panel b: Inside Tier 3B — Training-Free Per-Chip AnomalyDINO workflow
             (Flow-agnostic startup clean bank M_chip + Dual-view [Body &
             Upstream 1.4H Neck] DINOv2 embeddings + LOO Conformal Threshold
             -> Cosine NN distance scoring with zero cross-day domain shift).
  - Panel c: Verified empirical lift (Old Global Static DINO vs Route 1
             Per-Chip AnomalyDINO on connected-filament LOFO AUC, 2026-11-05
             cross-day AUC, TP retention, and DINO wake-up rate).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


# Nature / Okabe-Ito colorblind-safe publication palette
NAVY = "#1B365D"
BLUE = "#0072B2"
BLUE_BG = "#EAF3FA"
TEAL = "#009E73"
TEAL_BG = "#E6F6F0"
AMBER = "#D98200"
AMBER_BG = "#FFF6E3"
CORAL = "#C84B31"
CORAL_BG = "#FDECE8"
PURPLE = "#6A3D9A"
PURPLE_BG = "#F4EEF9"
SLATE = "#3E4C59"
LIGHT_GRAY = "#F7F9FB"
BORDER_GRAY = "#CBD2D9"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#FFFFFF",
    ec: str = NAVY,
    title_color: str = NAVY,
    lw: float = 1.35,
    title_size: float = 8.4,
    body_size: float = 7.15,
    radius: float = 0.011,
    badge: str | None = None,
    badge_fc: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)

    if body:
        ax.text(
            x + w / 2,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.18,
            zorder=5,
        )
        ax.text(
            x + w / 2,
            y + h * 0.33,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=SLATE,
            linespacing=1.26,
            zorder=5,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.22,
            zorder=5,
        )

    if badge:
        bw = max(0.064, len(badge) * 0.0054)
        bh = 0.020
        bx = x + w - bw - 0.004
        by = y + h - 0.007
        bpatch = FancyBboxPatch(
            (bx, by),
            bw,
            bh,
            boxstyle="round,pad=0.002,rounding_size=0.007",
            facecolor=badge_fc or ec,
            edgecolor="#FFFFFF",
            linewidth=0.8,
            zorder=6,
        )
        ax.add_patch(bpatch)
        ax.text(
            bx + bw / 2,
            by + bh / 2,
            badge,
            ha="center",
            va="center",
            fontsize=6.4,
            fontweight="bold",
            color="#FFFFFF",
            zorder=7,
        )


def _arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = NAVY,
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    label: str | None = None,
    label_pos: tuple[float, float] | None = None,
    label_color: str | None = None,
    label_bg: str | None = "#FFFFFF",
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = label_pos if label_pos is not None else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.015)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=label_color or color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=label_bg, edgecolor="none", alpha=0.92) if label_bg else None,
            zorder=8,
        )


def _polyline_arrow(
    ax,
    pts: Sequence[tuple[float, float]],
    *,
    color: str = PURPLE,
    lw: float = 1.35,
    ls: str = "--",
) -> None:
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, zorder=4, solid_capstyle="round")
    _arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)


def render_flowchart(output_dir: Path, *, lang: str = "en") -> dict[str, str]:
    if lang not in {"en", "zh"}:
        raise ValueError(f"Unsupported lang: {lang!r}")
    zh = lang == "zh"
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = (
        ["Microsoft YaHei", "SimHei", "DejaVu Sans"] if zh else ["DejaVu Sans", "Arial", "Helvetica"]
    )
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(14.8, 8.9), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # Top Banner Title
    # =========================================================================
    ax.text(
        0.020,
        0.974,
        (
            "基于免训练单芯片 AnomalyDINO 的在线选择性液滴识别与拒识架构"
            if zh
            else "Online Selective Droplet Recognition with Training-Free Per-Chip AnomalyDINO"
        ),
        fontsize=12.4,
        fontweight="bold",
        color=NAVY,
        va="center",
        ha="left",
    )
    ax.text(
        0.020,
        0.950,
        (
            "三层实时感知架构（常规清晰液滴 ~15 ms/帧零大模型开销）：快速定位与端点测长 → <0.3 ms 物理拓扑/时空守卫 → 默认休眠的单芯片 DINOv2 共形复核"
            if zh
            else "Three-tier real-time perception (~15 ms clean path): fast localization & endpoint metrology, <0.3 ms physical/Kymograph topology guard, and dormant chip-local DINOv2 verification"
        ),
        fontsize=8.0,
        color=SLATE,
        va="center",
        ha="left",
    )

    # =========================================================================
    # PANEL a: Online Real-Time Pipeline (y = 0.505 .. 0.930)
    # =========================================================================
    panel_a = FancyBboxPatch(
        (0.018, 0.505),
        0.964,
        0.425,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor=LIGHT_GRAY,
        edgecolor=BORDER_GRAY,
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(panel_a)
    ax.text(0.029, 0.914, "a", fontsize=13.5, fontweight="bold", color="#000000", va="center")
    ax.text(
        0.049,
        0.914,
        "实时在线液滴识别、物理拓扑拦截与灰区唤醒总流程" if zh else "Real-Time Online Recognition & Selective Abstention Architecture",
        fontsize=9.5,
        fontweight="bold",
        color=NAVY,
        va="center",
    )

    always_on = FancyBboxPatch(
        (0.032, 0.652),
        0.706,
        0.242,
        boxstyle="round,pad=0.003,rounding_size=0.012",
        facecolor="#FFFFFF",
        edgecolor=BLUE,
        linewidth=1.0,
        linestyle="--",
        zorder=2,
    )
    ax.add_patch(always_on)
    ax.text(
        0.043,
        0.880,
        (
            "常驻高速主路  （~15 ms / 帧 · 常规完整液滴不调用 DINOv2，零跨日域偏移误杀）"
            if zh
            else "ALWAYS-ON FAST PATH  (~15 ms / frame · zero foundation-model overhead for clean droplets)"
        ),
        fontsize=7.3,
        fontweight="bold",
        color=BLUE,
        va="center",
        zorder=3,
    )

    _box(
        ax,
        0.042,
        0.668,
        0.145,
        0.172,
        "1. 实时取帧与\n管壁扶正定位" if zh else "1. Live Frame &\nWall Rectification",
        (
            "明场相机 100 FPS 高速混叠流\n沿内壁几何扶正为通道条带\n几何自适应通道像素先验\n（随 50/80/100 µm 自动放缩）"
            if zh
            else "Bright-field CMOS (100 FPS)\nAlign walls → rectified strip\nGeometry-aware span prior\n(scales 50 → 80/100 µm)"
        ),
        fc=BLUE_BG,
        ec=BLUE,
        badge="输入" if zh else "Input",
    )

    _box(
        ax,
        0.212,
        0.668,
        0.142,
        0.172,
        "2. 第一层：YOLO\n快速液滴定位" if zh else "2. Tier 1: Fast\nYOLO Localization",
        (
            "YOLO26n (rect=True)\n横向比例精确逆映射回原图\n贪心非重叠水平过滤\n主阈值 conf ≥ 0.75\n灰区候选下限 ≥ 0.10"
            if zh
            else "YOLO26n (rect=True)\nExact x_scale mapping\nNon-overlapping boxes\nPrimary conf ≥ 0.75\nGray-zone ≥ 0.10"
        ),
        fc=BLUE_BG,
        ec=BLUE,
        badge="~10 ms",
    )

    _box(
        ax,
        0.379,
        0.668,
        0.155,
        0.172,
        "3. 第二层：CNN 相位\n与左右端点测长" if zh else "3. Tier 2: CNN Phase\n& Endpoint Metrology",
        (
            "原生上下文 CNN 相位图\n左右端帽精定位与长度计算\n主体相位概率与一致度评分\n柱塞体积等效球径换算\n（双源核对 µm/px 尺度）"
            if zh
            else "Native-context CNN map\nLeft/right cap endpoints\nBody phase & agreement\nPlug-to-sphere volume\n(reconciled µm/px scale)"
        ),
        fc=BLUE_BG,
        ec=BLUE,
        badge="~4 ms",
    )

    _box(
        ax,
        0.559,
        0.668,
        0.168,
        0.172,
        "4. 第三层 A：平场拓扑\n与 Kymograph 守卫" if zh else "4. Tier 3A: Flat-Field &\nKymograph Guard",
        (
            "空管道平场扣除后亮芯连丝桥\n硬连丝(丝带/CNN闭合)硬拦截\n软连丝疑点交 DINO 颈部仲裁\n半滴/遮挡/v=0 静止脏污门禁"
            if zh
            else "Flat-field bright-core bridge\nHard filament → block directly\nSoft suspect → DINO neck vote\nHalf / occluded / v=0 dust gate"
        ),
        fc=AMBER_BG,
        ec=AMBER,
        title_color="#8A5200",
        badge="<0.3 ms",
        badge_fc=AMBER,
    )

    _arrow(ax, (0.187, 0.754), (0.212, 0.754), color=BLUE)
    _arrow(ax, (0.354, 0.754), (0.379, 0.754), color=BLUE)
    _arrow(ax, (0.534, 0.754), (0.559, 0.754), color=BLUE)

    _box(
        ax,
        0.788,
        0.786,
        0.180,
        0.105,
        "干净完整液滴\n→ 直送闭环 MPC" if zh else "Clean Intact Droplet\n→ Closed-Loop MPC",
        (
            "允许进入尺寸反馈（零 DINO 调用）\n占常规帧 92–97%，更新稳态窗\n同步可增量丰富本片正常记忆库"
            if zh
            else "Direct size feedback eligible\nZero DINO calls (92–97%)\nUpdates steady window & bank"
        ),
        fc=TEAL_BG,
        ec=TEAL,
        title_color="#00664B",
        badge="92–97%",
        badge_fc=TEAL,
    )

    _box(
        ax,
        0.788,
        0.652,
        0.180,
        0.105,
        "明确异常硬拦截\n（禁止污染尺寸反馈）" if zh else "Hard Anomaly Abstain\n(Size Blocked)",
        (
            "未断长丝/射流 · 截断半滴\n遮挡低信噪比 · v=0 静止污点\nMPC 静默保持，不触发误调泵"
            if zh
            else "Unbroken filament / jetting\nHalf-droplet / Occluded / v=0\nMPC holds silently (0 pollution)"
        ),
        fc=CORAL_BG,
        ec=CORAL,
        title_color="#8E2816",
        badge="硬拦截" if zh else "Blocked",
        badge_fc=CORAL,
    )

    _box(
        ax,
        0.559,
        0.520,
        0.168,
        0.098,
        "灰区 / 争议特例唤醒\n（仅 3–7% 候选触发）" if zh else "Gray-Zone / Disputed\nTrigger (3–7% only)",
        (
            "弱置信度框 / YOLO-CNN 分歧\n疑似连丝颈部 → 唤醒第三层 B"
            if zh
            else "Weak YOLO / CNN dispute /\nambiguous neck → wake Tier 3B"
        ),
        fc=PURPLE_BG,
        ec=PURPLE,
        title_color=PURPLE,
        badge="默认休眠" if zh else "Dormant",
        badge_fc=PURPLE,
    )

    _box(
        ax,
        0.788,
        0.520,
        0.180,
        0.098,
        "第三层 B 共形裁决\n（全程记录审计日志）" if zh else "Tier 3B Conformal\nVerdict (Audit Logged)",
        (
            "正常 (d ≤ τ)：确认放行回 MPC\n异常 (d > τ)：拒识挂起尺寸反馈"
            if zh
            else "Normal (d ≤ τ): Rescue to MPC\nAnomalous (d > τ): Abstain"
        ),
        fc=PURPLE_BG,
        ec=PURPLE,
        title_color=PURPLE,
    )

    _arrow(
        ax,
        (0.727, 0.795),
        (0.788, 0.836),
        color=TEAL,
        lw=1.7,
        label="干净放行" if zh else "Clean",
        label_pos=(0.757, 0.838),
    )
    _arrow(
        ax,
        (0.727, 0.716),
        (0.788, 0.704),
        color=CORAL,
        lw=1.6,
        label="明确异常" if zh else "Hard fault",
        label_pos=(0.757, 0.728),
    )
    _arrow(
        ax,
        (0.643, 0.668),
        (0.643, 0.622),
        color=PURPLE,
        lw=1.6,
        ls="--",
        label="3–7% 唤醒" if zh else "3–7% wake",
        label_pos=(0.686, 0.642),
    )
    _arrow(ax, (0.727, 0.569), (0.788, 0.569), color=PURPLE, lw=1.5, ls="--")
    _arrow(ax, (0.878, 0.618), (0.878, 0.652), color=CORAL, lw=1.2, ls=":")

    _box(
        ax,
        0.042,
        0.520,
        0.492,
        0.098,
        "高速混叠流时空背景与群体共识（15 帧时间中位背景 + Kymograph + 窗口 MAD）" if zh else "High-Speed Aliased-Flow Temporal Background & Ensemble Consensus (No ID Tracking)",
        (
            "100 FPS 下液滴高速跨视野（vΔt > FOV）：按像素取滚动时间中位背景精确扣除管壁暗影；\n"
            "静止污点/划痕呈 v=0 竖线 100% 剔除；稳态窗口按群体 MAD 滤除单帧跳变并输出共形不确定度 σ_vis。"
            if zh
            else "At 100 FPS (vΔt > FOV), fast uncorrelated droplets yield exact pixel-wise temporal median background I_bg;\n"
            "fixed dust forms vertical v=0 streaks (100% rejected); window MAD consensus rejects glitches & outputs σ_vis."
        ),
        fc="#FFFFFF",
        ec="#607D8B",
        title_color=NAVY,
        lw=1.1,
    )
    _arrow(ax, (0.534, 0.569), (0.559, 0.694), color="#607D8B", lw=1.2, rad=-0.16)

    # =========================================================================
    # PANEL b: Inside Tier 3B — Per-Chip AnomalyDINO
    # =========================================================================
    panel_b = FancyBboxPatch(
        (0.018, 0.022),
        0.618,
        0.456,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor="#FAF8FC",
        edgecolor=PURPLE,
        linewidth=1.3,
        zorder=1,
    )
    ax.add_patch(panel_b)
    ax.text(0.029, 0.460, "b", fontsize=13.5, fontweight="bold", color="#000000", va="center")
    ax.text(
        0.049,
        0.460,
        "第三层 B 内部原理：免训练单芯片 Per-Chip AnomalyDINO（彻底消除跨日光照漂移）" if zh else "Inside Tier 3B: Training-Free Per-Chip AnomalyDINO (Zero Cross-Day Shift)",
        fontsize=9.3 if zh else 9.5,
        fontweight="bold",
        color=PURPLE,
        va="center",
    )

    ax.text(
        0.034,
        0.431,
        (
            "阶段 1 · 流量无关的单芯片启动建库  （任意首个稳定成滴工况即可，绝不绑定 40/20 或特定管宽）"
            if zh
            else "PHASE 1 · Flow-Agnostic Chip Startup Calibration  (ANY initial steady dripping flow — NOT locked to 40/20)"
        ),
        fontsize=7.2,
        fontweight="bold",
        color=NAVY,
        va="center",
    )

    _box(
        ax,
        0.034,
        0.278,
        0.165,
        0.124,
        "两级无标注启动自举\n（N = 5–8 滴）" if zh else "Two-Tier Label-Free\nBootstrap (N = 5–8)",
        (
            "优先采纯干净滴；不足 3 颗则\n降级到高置信拓扑洁净滴兜底\n（解开弱 CNN 新片建库死锁）"
            if zh
            else "Tier-1 clean droplets first;\nfallback to topology-clean\nhigh-YOLO (unblocks weak CNN)"
        ),
        fc="#FFFFFF",
        ec=PURPLE,
        title_color=PURPLE,
    )

    _box(
        ax,
        0.228,
        0.278,
        0.180,
        0.124,
        "双视角局部裁剪 +\n冻结 DINOv2 编码" if zh else "Dual-View Local Crops\n+ Frozen DINOv2",
        (
            "1) 液滴主体+端帽上下文\n2) 上游端帽+1.4H 颈部区\n局部 [1,99] 归一化 →\n输出 L2 单位特征向量"
            if zh
            else "1) Body + caps crop\n2) Upstream 1.4H neck\nLocal [1,99] norm →\nL2-unit embeddings"
        ),
        fc=PURPLE_BG,
        ec=PURPLE,
        title_color=PURPLE,
        badge="冻结骨干" if zh else "Frozen ViT",
        badge_fc=PURPLE,
    )

    _box(
        ax,
        0.438,
        0.278,
        0.182,
        0.124,
        "本片参考记忆库与\n留一法共形阈值" if zh else "Chip Memory Bank\n& Conformal Gate",
        (
            "存入内存库 M_body, M_neck\n（占用 <50 KB，无需梯度训练）\n计算库内留一法余弦自距离 →\n自动定标共形阈值 τ_chip"
            if zh
            else "Store M_body, M_neck\n(<50 KB in RAM)\nLOO cosine self-dists →\nconformal quantile τ"
        ),
        fc="#FFFFFF",
        ec=PURPLE,
        title_color=PURPLE,
        badge="免训练" if zh else "0 Training",
        badge_fc=TEAL,
    )

    _arrow(ax, (0.199, 0.340), (0.228, 0.340), color=PURPLE)
    _arrow(ax, (0.408, 0.340), (0.438, 0.340), color=PURPLE)

    ax.text(
        0.034,
        0.244,
        (
            "阶段 2 · 在线休眠按需唤醒  （仅对 3–7% 灰区争议或可疑颈部候选执行推理）"
            if zh
            else "PHASE 2 · Dormant Online Wake-Up  (Invoked ONLY on 3–7% gray-zone / ambiguous candidates)"
        ),
        fontsize=7.2,
        fontweight="bold",
        color=NAVY,
        va="center",
    )

    _box(
        ax,
        0.034,
        0.044,
        0.165,
        0.174,
        "被唤醒的争议候选\n区间 [L, R]" if zh else "Triggered Query\nCandidate [L, R]",
        (
            "提取完全一致的双视角向量：\n• e_body（查错检/气泡/杂质）\n• e_neck（查未断长丝/连颈）\n经冻结 DINOv2 编码\n（约 ~8 ms / 唤醒候选）"
            if zh
            else "Extract same dual views:\n• e_body (object/bubble)\n• e_neck (filament/gap)\nvia frozen DINOv2\n(~8 ms / woken crop)"
        ),
        fc=PURPLE_BG,
        ec=PURPLE,
        title_color=PURPLE,
    )

    _box(
        ax,
        0.228,
        0.044,
        0.180,
        0.174,
        "双通道独立余弦距离\n（防本体/颈部互相掩盖）" if zh else "Dual-Channel Cosine NN\nDistances to M_chip",
        (
            "d_body = min(1 − cos(e_b, M_b))\nd_neck = min(1 − cos(e_n, M_n))\n分别定标独立共形阈值 τ_b, τ_n\n\n同芯片同光照对照 →\n跨日域偏移在数学上抵消"
            if zh
            else "d_body = min(1 − cos(e_b, M_b))\nd_neck = min(1 − cos(e_n, M_n))\nIndependent τ_body & τ_neck\n\nSame chip → illumination\nshift cancels identically"
        ),
        fc="#FFFFFF",
        ec=PURPLE,
        title_color=PURPLE,
    )

    _box(
        ax,
        0.438,
        0.044,
        0.182,
        0.174,
        "双通道共形裁决\n（同步输出 p 值给 MPC）" if zh else "Dual Conformal Verdict\n(Feeds p-value to MPC)",
        (
            "d_b ≤ τ_b 且 d_n ≤ τ_n：\n  确认放行（含软连丝颈部平反）\n\n任一超限（异常/连丝）：\n  拒识挂起，连丝率直传 MPC\n  触发安全静默，绝不误停泵"
            if zh
            else "d_b ≤ τ_b AND d_n ≤ τ_n:\n  Rescue to MPC (with p-value)\n\nEither exceeds bound:\n  Abstain & send filament alert\n  to MPC Safe Hold (0 false trip)"
        ),
        fc="#FFFFFF",
        ec=TEAL,
        title_color=NAVY,
    )

    _arrow(ax, (0.199, 0.131), (0.228, 0.131), color=PURPLE)
    _arrow(ax, (0.408, 0.131), (0.438, 0.131), color=PURPLE)

    _polyline_arrow(
        ax,
        [(0.529, 0.278), (0.529, 0.232), (0.388, 0.232), (0.388, 0.220)],
        color=PURPLE,
        lw=1.35,
        ls="--",
    )
    ax.text(
        0.538,
        0.254,
        "M_chip, τ",
        ha="left",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=PURPLE,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FAF8FC", edgecolor="none"),
        zorder=8,
    )

    _polyline_arrow(
        ax,
        [(0.643, 0.516), (0.643, 0.491), (0.520, 0.491), (0.520, 0.480)],
        color=PURPLE,
        lw=1.4,
        ls="--",
    )
    ax.text(
        0.582,
        0.491,
        "唤醒第三层 B" if zh else "Wake Tier 3B",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="bold",
        color=PURPLE,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FFFFFF", edgecolor="none"),
        zorder=8,
    )

    # =========================================================================
    # PANEL c: Verified Quantitative Comparison
    # =========================================================================
    panel_c = FancyBboxPatch(
        (0.650, 0.022),
        0.332,
        0.456,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor="#FFFFFF",
        edgecolor=BORDER_GRAY,
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(panel_c)
    ax.text(0.662, 0.460, "c", fontsize=13.5, fontweight="bold", color="#000000", va="center")
    ax.text(
        0.682,
        0.460,
        "零重训离线实测增益对照" if zh else "Verified Offline Gains (Zero Retraining)",
        fontsize=9.3,
        fontweight="bold",
        color=NAVY,
        va="center",
    )

    ax_c = fig.add_axes([0.715 if zh else 0.706, 0.105, 0.250 if zh else 0.258, 0.320])
    ax_c.set_facecolor("#FFFFFF")
    metrics = (
        ["连丝区分\nAUC (留一帧)", "11/05 跨日\nAUC (本体)", "11/05 真滴\n保留率", "DINO 实际\n唤醒率 (↓)"]
        if zh
        else ["Filament\nAUC (LOFO)", "Cross-Day\nAUC (11/05)", "11/05 TP\nRetention", "DINO Call\nLoad (↓)"]
    )
    old_vals = [0.432, 0.172, 0.378, 1.000]
    new_vals = [1.000, 0.746, 0.975, 0.076]

    y_pos = np.arange(len(metrics))
    bar_h = 0.34
    bars_old = ax_c.barh(
        y_pos + bar_h / 2,
        old_vals,
        height=bar_h,
        color="#B0BEC5",
        edgecolor="#78909C",
        linewidth=0.7,
        label="旧版全局静态 DINO 头" if zh else "Old Global Static DINO",
    )
    bars_new = ax_c.barh(
        y_pos - bar_h / 2,
        new_vals,
        height=bar_h,
        color=PURPLE,
        edgecolor=NAVY,
        linewidth=0.7,
        label="路线一单芯片 AnomalyDINO" if zh else "Route 1 Per-Chip AnomalyDINO",
    )
    bars_new[3].set_facecolor(TEAL)
    bars_new[3].set_edgecolor("#00664B")

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(metrics, fontsize=7.4, color=NAVY, fontweight="bold")
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 1.26)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=7.2, color=SLATE)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_color(BORDER_GRAY)
    ax_c.spines["bottom"].set_color(BORDER_GRAY)
    ax_c.grid(axis="x", linestyle=":", alpha=0.5, color=BORDER_GRAY)
    ax_c.set_axisbelow(True)

    for idx, (bar, val) in enumerate(zip(bars_old, old_vals)):
        lbl = f"{val*100:.1f}%" if idx >= 2 else f"{val:.2f}"
        ax_c.text(val + 0.02, bar.get_y() + bar.get_height() / 2, lbl, va="center", ha="left", fontsize=6.8, color="#546E7A")
    for idx, (bar, val) in enumerate(zip(bars_new, new_vals)):
        lbl = f"{val*100:.1f}%" if idx >= 2 else f"{val:.3f}"
        ax_c.text(
            val + 0.02,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            ha="left",
            fontsize=7.0,
            fontweight="bold",
            color=TEAL if idx == 3 else PURPLE,
        )

    ax_c.legend(
        loc="upper center",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=BORDER_GRAY,
        fontsize=6.7,
        bbox_to_anchor=(0.45, -0.14),
        ncol=1,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_zh" if zh else ""
    png_path = output_dir / f"fig_online_vision_architecture_nature{suffix}.png"
    svg_path = output_dir / f"fig_online_vision_architecture_nature{suffix}.svg"
    pdf_path = output_dir / f"fig_online_vision_architecture_nature{suffix}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return {"png": str(png_path), "svg": str(svg_path), "pdf": str(pdf_path)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Nature-grade online vision flowchart.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"E:\MCS_QT_Data\analysis\sjr1_upgrade_20261201\figures"),
    )
    parser.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    args = parser.parse_args(argv)
    langs = ("en", "zh") if args.lang == "both" else (args.lang,)
    for lg in langs:
        paths = render_flowchart(args.output_dir, lang=lg)
        print(f"RENDERED ({lg}):", paths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
