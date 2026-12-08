"""Publish the geometry comparison, optical QA and file-level provenance."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from tools.analyze_chip2_pancake_metrology import CAPTURES, DEFAULT_HASH, INTERRUPTED, capture
from tools.batch1_metrology_calibration import PAIR
from tools.chip2_pancake_calibration import ARCHIVE, CHIP2, MODELS, RECOMMENDED_MODEL, _error, write_recommended_archive
from tools.chip2_pancake_generation import pitch_overlays
from tools.chip2_pancake_observation import GEOMETRIES
from tools.offline_sprint_io import (
    ANALYSIS, DEFAULT_REGISTRY, GENERATION, ROOT, ROUTE_PROTOCOL, SCALE_FILE, digest, read, seal, write,
)

FIGURE = "chip2_pancake_metrology_figure"
SKILL = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
COLORS = ("#3b5162", "#297d96", "#a47b33", "#a54b6d", "#207462")
FLOW_COLORS = ("#75559d", "#34759b", "#267a68", "#a86b30")


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def fmt(number, *, signed=False):
    if number is None:
        return "—"
    return f"{number:+.2f}" if signed else f"{number:.2f}"


def _axes_legend(ax, **kwargs):
    ax.legend(frameon=False, handlelength=1.4, **kwargs)


def publication_figure(output, generation, observation, comparisons, jet):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":7,
                         "pdf.fonttype":42,"svg.fonttype":"none","axes.titlepad":8,
                         "axes.linewidth":.7,"savefig.dpi":360})
    fig = plt.figure(figsize=(10.6, 8.65))
    grid = fig.add_gridspec(2,2, left=.079,right=.975,bottom=.08,top=.91,hspace=.48,wspace=.29)
    ga = grid[0,0].subgridspec(2,1,height_ratios=(.78,2.28),hspace=.24)
    gb = grid[0,1].subgridspec(2,1, height_ratios=(1.38,1.),hspace=.70)
    gd = grid[1,1].subgridspec(2,1,height_ratios=(.92,1.7),hspace=.58)
    a_raw, a = fig.add_subplot(ga[0]),fig.add_subplot(ga[1])
    b, b_hist = fig.add_subplot(gb[0]),fig.add_subplot(gb[1])
    c, d_raw, d = fig.add_subplot(grid[1,0]),fig.add_subplot(gd[0]),fig.add_subplot(gd[1])
    exposures = (80,40,20)
    tiles = []
    images = [plt.imread(output / "overlays" / f"gen_chip2_50_{t}_rectified.png") for t in exposures]
    strip_width = min(image.shape[1] for image in images) // 2
    for image in images:
        start = (image.shape[1] - strip_width)//2
        tile = image[:,start:start+strip_width]
        tiles.append(np.clip(tile * (.48 / max(.05,float(np.median(tile)))),0.,1.))
    pad = np.full((5,tiles[0].shape[1]),.94)
    strips = np.vstack([t for tile in tiles for t in (tile,pad)])
    a_raw.imshow(strips,cmap="gray",extent=(0,1,0,1),vmin=0,vmax=1,aspect="auto")
    a_raw.set_axis_off()
    for i,t in enumerate(exposures):
        a_raw.text(.018,1-(i+.47)/3.,f"{t} µs",transform=a_raw.transAxes,va="center",
                   fontsize=7,color="white",bbox=dict(facecolor="#17212b",alpha=.65,edgecolor="none",pad=1.4))
    for arm, label, color in (("default","Default YOLO",COLORS[1]),("route1","Route 1",COLORS[3]),
                              ("cap_50","Native endcap, 50%",COLORS[4])):
        values = np.asarray([generation[f"50_{t}"]["arms"][arm]["median"] for t in exposures],float)
        valid = np.isfinite(values)
        if valid.sum() > 1:
            slope, intercept = np.polyfit(np.asarray(exposures)[valid],values[valid],1)
            a.plot([0,80],[intercept,intercept+80*slope],color=color,linewidth=1.2)
        a.scatter(np.asarray(exposures)[valid],values[valid],s=20,color=color,label=label,zorder=3)
    params = comparisons["G1"]["models"][MODELS[4]]["parameters"]
    a.text(.04,.96,rf'$\alpha_{{\rm eff}}={params["kappa"]:.2f}$, '
           rf'$\Delta L_{{\rm end}}={params["endpoint_offset_um"]:.1f}\,\mu\mathrm{{m}}$',
           transform=a.transAxes,va="top",color="#253847",fontsize=8.5)
    a.set(xlabel="Exposure (µs)",ylabel="Apparent plug length (µm)",xlim=(0,85))
    _axes_legend(a,loc="lower right")

    x = np.linspace(46.,79.,230)
    b.plot(x,x,linestyle="--",color="#788794",linewidth=.9,label="Free sphere")
    for family, color in (("G1",COLORS[1]),("G2",COLORS[3])):
        _, eq, _ = GEOMETRIES[family]
        b.fill_between(x,[eq(v,47.) for v in x],[eq(v,50.) for v in x],color=color,alpha=.10,lw=0.)
        b.plot(x,[eq(v,50.) for v in x],color=color,linewidth=1.5,
               label=f'{family} {"rounded" if family=="G1" else "oblate"}')
    b.set(xlabel="Projected diameter (µm)",ylabel="Equivalent diameter (µm)",xlim=(46,79))
    _axes_legend(b,loc="upper left",ncol=3,columnspacing=.85)
    bins = np.linspace(49.,82.,36)
    for i,key in enumerate(("30_80","40_80","50_80","60_80")):
        entry = observation[key]
        b_hist.hist(entry["steady_values_um"],bins=bins,density=True,histtype="step",lw=1.05,
                    color=FLOW_COLORS[i],label=f'{key[:2]} / {entry["steady"]["cv_percent"]:.1f}%')
    b_hist.set(xlim=(51.,81.), xlabel="Measured projection (µm)",ylabel="Density")
    b_hist.set_yticks((.2,.4))
    b_hist.tick_params(axis="y",pad=6)
    _axes_legend(b_hist,loc="upper center",bbox_to_anchor=(.50,1.37),ncol=4,columnspacing=.7)

    square = np.array([47.,71.])
    for delta, shade in ((2.,"#e5ebf1"),(1.,"#d1dce6")):
        knots = np.r_[square[0], square[0]+delta, square[1]-delta, square[1]]
        c.fill_between(knots,np.maximum(knots-delta,square[0]),np.minimum(knots+delta,square[1]),
                       color=shade,linewidth=0)
    c.plot(square,square,color="#6a7780",linewidth=.75)
    layout = (("train",("30_80","50_80","60_80"),"o"),("held out",("40_80",),"s"),
              ("exposure",("50_20","50_40"),"^"),("12-04",("1204",),"D"),
              ("12-07",tuple(f"1207_{v}" for v in (30,40,50,60,70)),"x"))
    for model,color in zip(MODELS,COLORS):
        rows = comparisons["G1"]["models"][model]["by_case"]
        for _,keys,marker in layout:
            valid = [rows[k] for k in keys if rows[k]["predicted_um"] is not None]
            c.scatter([r["reference_um"] for r in valid],[r["predicted_um"] for r in valid],s=19,
                      c=color,marker=marker,linewidth=.75,alpha=.82)
    c.set(xlim=tuple(square),ylim=tuple(square),xlabel="G1 reference (µm)",ylabel="Predicted diameter (µm)")
    c.text(.035,.69,"±1 and ±2 µm",transform=c.transAxes,va="top",fontsize=7,color="#4c5d6a")
    heads=[Line2D([],[],marker="o",linestyle="",color=color,label=name) for color,name in
           zip(COLORS,("M0","M1","M2","M4 two","M4 three"))]
    types=[Line2D([],[],marker=marker,linestyle="",color="#43515b",label=label) for label,_,marker in layout]
    first=c.legend(handles=heads,loc="upper left",ncol=2,frameon=False,columnspacing=.7,handletextpad=.25)
    c.add_artist(first)
    c.legend(handles=types,loc="lower right",ncol=2,frameon=False,columnspacing=.7,handletextpad=.25)

    image = plt.imread(output / "overlays" / "gen_chip2_70_80_jetting_130_walls_and_intervals.png")
    d_raw.imshow(image[238:342,123:690],aspect="auto")
    d_raw.set_axis_off()
    d_raw.text(.025,.90,f'{jet["surviving_measurement_frames"]} of {jet["late_frames"]} late frames submitted',
               transform=d_raw.transAxes,va="top",fontsize=7,color="white",
               bbox=dict(facecolor="#17212b",alpha=.68,edgecolor="none",pad=2))
    wanted = ("30_80","40_80","50_80","60_80","50_40")
    positions = np.arange(len(wanted))
    for idx,(family,color) in enumerate((("G1",COLORS[1]),("G2",COLORS[3]))):
        pitch = comparisons[family]["pitch"]
        y = [pitch[key].get("kappa_pitch",np.nan) for key in wanted]
        d.scatter(positions+(-.09 if idx==0 else .09),y,marker="o" if idx==0 else "s",s=25,color=color,
                  label=family+" pitch")
    d.axhline(params["kappa"],ls="--",lw=1.,color="#344753",label="Exposure response")
    d.set_xticks(positions,("30","40","50","60","50 (40 µs)"))
    d.set(xlabel="Oil flow (µL/min)",ylabel="Velocity ratio")
    _axes_legend(d,loc="best",ncol=2,columnspacing=.9)

    for letter, label, spec in (("a","Exposure and endpoint bias",grid[0,0]),("b","Confined observation geometry",grid[0,1]),
                                ("c","Frozen calibration and blind tests",grid[1,0]),
                                ("d","Filament gate and continuity velocity",grid[1,1])):
        box=spec.get_position(fig)
        fig.text(box.x0,box.y1+.037,letter,fontsize=13,fontweight="bold",color="#172e40")
        fig.text(box.x0+.030,box.y1+.038,label,fontsize=10,fontweight="bold",color="#172e40")
    if SKILL.is_dir():
        sys.path.insert(0,str(SKILL))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        outer = [fig.add_subplot(grid[row,col], frame_on=False, zorder=-10)
                 for row,col in ((0,0),(0,1),(1,1))]
        for guide in outer:
            guide.set_axis_off()
        require_matplotlib_panel_alignment(fig, axes=[outer[0],outer[1],c,outer[2]], strict=True,
                                           json_out=output/f"{FIGURE}.alignment.json")
    fig.savefig(output/f"{FIGURE}.png", facecolor="white",dpi=360,format="png")
    fig.savefig(output/f"{FIGURE}.svg", facecolor="white",format="svg")
    fig.savefig(output/f"{FIGURE}.pdf", facecolor="white",format="pdf")
    plt.close(fig)


def _error_tables(family, model_rows):
    lines = [f"### {family} 留出及跨片误差", "", "单位为 µm，带符号。括号中的曝光参与该模型曝光锚定。", ""]
    codes = ("30_80","50_80","60_80","40_80","50_40","50_20","1204") + tuple(
        f"1207_{q}{suffix}" for suffix in ("","_short") for q in (30,40,50,60,70))
    rows = []
    for key in codes:
        entries = [model_rows[m]["by_case"][key] for m in MODELS]
        errors = [f'({fmt(r["signed_um"],signed=True)})' if r["role"]=="exposure_anchor"
                  else fmt(r["signed_um"],signed=True) for r in entries]
        rows.append([key,fmt(entries[0]["reference_um"]), *errors])
    lines.extend(_table(("工况","真值","M0","M1","M2","M4 80/40","M4 80/40/20"),rows))
    return lines


def _recommendation_notes(generation, models):
    comparisons = models["geometries"]
    fit = comparisons["G1"]["models"][RECOMMENDED_MODEL]
    exposure_keys = ("50_20", "50_40", "50_80")
    caps = [generation[k]["arms"]["cap_50"] for k in exposure_keys]
    lengths = [cap["median"] for cap in caps]
    velocity = sum(generation["50_80"]["readback"]) * 1e3 / (60. * 50.**2)
    endpoint_kappa = (lengths[-1] - lengths[0]) / (60. * velocity)
    all_exposure_kappa = float(np.polyfit((20., 40., 80.), lengths, 1)[0]) / velocity
    pitch = [comparisons["G1"]["pitch"][k]["kappa_pitch"] for k in ("50_40", "50_80")]
    yolo = [generation[k]["arms"]["default"]["median"] for k in exposure_keys]

    blind = fit["by_case"]["1204"]
    geometry = models["geometry"]["1204"]
    width = round(geometry["width_um"], 1)
    case = dict(flow=(50.51, 20.), width_um=width, exposure_us=80., geometry="G1", group="clean_blind_1204",
                truth={"projected_um": blind["projected_reference_um"]},
                opt={"default": {"median": blind["axial_apparent_um"]}})
    revised = _error(case, "default", fit["parameters"], height=width, width_mode="measured", reference_height=50.)
    reduction = blind["absolute_um"] - revised["absolute_um"]
    rows = []
    for family, results in comparisons.items():
        params = results["models"][RECOMMENDED_MODEL]["parameters"]
        single_parameter_mae = [mean(fold[m]["absolute_um"] for fold in results["loocv"].values()) for m in MODELS[:2]]
        rows.append([family, fmt(params["kappa"]), fmt(params["c_film"]), *map(fmt, single_parameter_mae)])

    return ["## 架构师复核与待审推荐", "",
            "待审推荐为 `M2_joint_blur_film`（G1），标定档保留拟合全精度。"
            "三曝光 M4 在 G1 的 `c_film=1.050` 触及拟合上限，作为曝光敏感性对照。"
            "`pending_architect_review` 与 `physical_diameter_validated=False` 继续适用。", "",
            *_table(("几何", "M2 κ", "M2 c_film", "M0 四折 MAE (µm)", "M1 四折 MAE (µm)"), rows), "",
            "四折留一检验逐档留出 30/40/50/60。M1 固定 κ 为 1，仅拟合油膜系数，在两种几何下均为单参数模型中 MAE 最低者。", "",
            f"架构师审图确认 20 µs 时默认 YOLO 短框饱和。20/40/80 µs 下默认链中位数分别为 "
            f"{' / '.join(map(fmt, yolo))} µm，原图 50% 端帽为 {' / '.join(map(fmt, lengths))} µm。"
            f"用 20–80 µs 两端点计算的 κ 为 {endpoint_kappa:.2f}，三点线性回归为 {all_exposure_kappa:.2f}，"
            f"与 40/80 µs 的 G1 同帧节距速度比 {pitch[0]:.2f} / {pitch[1]:.2f} 自洽。"
            f"20 µs 端帽统计来自 {caps[0]['nonempty_frames']} 个有效帧。", "",
            f"12-04 生成区壁线偏心，核验状态为 `{geometry['status']}`，封存光学跨度为 {geometry['width_um']:.2f} µm。"
            f"将该跨度取整到 {width:.1f} µm，并对生成区使用 {width:.1f}×{width:.1f} µm 的等比方形截面，"
            f"冻结 G1 M2 参数并保留观察区 50 µm 口径，球径偏差由 {fmt(blind['signed_um'], signed=True)} µm "
            f"降至 {fmt(revised['signed_um'], signed=True)} µm，缩减 {reduction:.2f} µm（约 2.6 µm）。"
            "该等比截面是敏感性折算，12-04 的盲测主结果沿用名义 50×50 µm。", ""]


def deliver(output):
    generation = read(output/"generation_audit.json")["chip2"]
    obs = read(output/"observation_audit.json")
    observation = obs["chip2"]
    models = read(output/"metrology_models.json")
    comparisons = models["geometries"]
    jet = read(output/"jet_audit.json")
    folder = output/"recorded_live_readiness_drill_chip2"
    normal, fallback = read(folder/"normal.json"),read(folder/"jet.json")
    consistency = read(output/"geometry_consistency.json")["results"]
    pitch_overlays(output, generation)
    publication_figure(output,generation,observation,comparisons,jet)
    lines = ["# 片 2 受限液滴几何与三曝光离线标定", "",
             "全芯片采用 50 µm 单层高度，生成区和观察区名义截面分别为 50 × 50 与 430 × 50 µm。"
             "G1 为圆角扁饼，G2 为扁椭球。两者都从相同实测投影径换算。标定档待架构师审阅。", ""]
    lines += _recommendation_notes(generation, models) + ["## 六组配对", ""]
    rows = []
    for key in CHIP2:
        gen, ob = generation[key],observation[key]
        optic = [fmt(gen["arms"][arm]["median"]) for arm in ("default","route1","cap_10","cap_50")]
        rows.append([key,fmt(gen["walls"]["span_um"]),*optic,
                     fmt(comparisons["G1"]["pitch"][key].get("pitch_um")),fmt(ob["steady"]["projected_um"]),
                     fmt(ob["steady"]["cv_percent"]),fmt(ob["steady"]["equivalent_um"]),
                     fmt(ob["steady"]["geometry"]["G2"]["50.0"]["equivalent_um"]),
                     fmt(ob["steady"]["g1_minus_g2_volume_pl"])])
    lines += _table(("Q1/曝光","生成内宽","YOLO","Route 1","端帽 10%","端帽 50%","节距","观察投影径","CV %","G1 球径","G2 球径","G1–G2 pL"),rows)
    lines += ["","长度单位均为 µm。观察主窗 100–180 s。宽度、候选原因、冲洗分窗与逐帧记录见 observation_audit.json。"
              "分析登记了 175204 中断的 20.2 s，拟合未使用其中图像。50/20 的 20 µs 仅在下游窗口统计完整候选。", "",
              "片 2 观察区实测宽 434.22–435.91 µm，12-04 为 425.50 µm，12-07 为 427.25–428.38 µm。"
              "30 档主窗 CV 为 5.51%，其余为 2.59–4.34%，六组平滑直方图各有一个达到峰值判据的峰。", "",
              "## 三曝光解耦与几何敏感性",""]
    fit_rows=[]
    for family, results in comparisons.items():
        for model in MODELS:
            m=results["models"][model]
            p=m["parameters"]
            fit_rows.append([family,model,fmt(p["kappa"]),fmt(p["c_film"]),fmt(p["endpoint_offset_um"]),
                             fmt(p.get("raw_slope_um_per_us")),fmt(p.get("drift_corrected_slope_um_per_us")),
                             fmt(m["training_mae_um"])])
    lines += _table(("几何","模型","κ","c_film","端点偏置","原始 µm/µs","漂移校正 µm/µs","训练 MAE"),fit_rows)
    lines += ["","曝光斜率是成像响应，节距给出由水相流量与观察体积推导的连续性速度，两者可分别核验。"
              "三曝光以不同时间段拍摄。未经体积校正的回归、原图/线性增益、光学端帽覆盖需要同时审查。"
              "47/48 µm 分别检验生成与观察区等效高度改变的敏感性；同一平面图无法独立测定润滑膜厚或界面曲面。",""]
    film_rows=[]
    for geometry, rows in consistency.items():
        family=rows[MODELS[4]]
        for h in (47,48,50):
            free=family[f"obs_h{h}_film_max1.05"]
            capped=family[f"obs_h{h}_film_max0.999"]
            film_rows.append([geometry,h,f'{free["parameters"]["c_film"]:.3f}',
                              f'{capped["parameters"]["c_film"]:.3f}',
                              fmt(capped["errors"]["1204"]["signed_um"],signed=True)])
    lines += ["### 仅观察区有效高度及物理油膜上限", "", *_table(
        ("几何","观察高度 µm","拟合 c_film","强制 c_film < 1","约束后 12-04 误差 µm"),film_rows), ""]
    for name, rows in comparisons.items():
        lines += _error_tables(name,rows["models"]) + [""]
    lines += ["误差 JSON 同时给出绝对、相对、体积相对误差、固定标定深度包络及重新拟合的深度参数。"
              "12-04 生成区延用封存的几何偏移未决状态。12-07 保留全部长度和可解析的低峰两套诊断；"
              "短峰分割只依据 12-07 生成分布，未对 12-08 参数微调。","",
              "## 70 档与录制帧演练","",
              f'连续段 [40, 180) s 共 {jet["late_frames"]} 抽样帧，原始上游长丝证据 {jet["upstream_ribbon_positive"]} 帧，'
              f'默认与 Route 1 各有 {jet["default_nonempty_frames"]}、{jet["route1_nonempty_frames"]} 帧提交候选，'
              f'默认链联合门控后提交 {jet["surviving_measurement_frames"]} 帧。起始 40 s 存在成滴及连通形态过渡。',"",
              f'正常演练状态 {normal["status"]}，基准误差 {fmt(normal["baseline_signed_um"],signed=True)} µm，'
              f'核验停机 {normal["stop_verified"]}。射流路径为 '
              + " → ".join(r["gate"]["state"] for r in fallback["windows"])
              + f'，核验停机 {fallback["stop_verified"]}。回锚后的射流用实际 70/20 原图注入。',"",
              f'原生短窗的壁线判定为 {fallback["raw_wall_only_run"]["gate"]["state"]}。'
              "回锚演练接入独立时间分散帧已通过的壁线证据，生产网关的壁线门控沿用原实现。", "",
              "正常演练的图像推理为实测墙钟时长，泵事务和恢复期使用模拟时钟。原图流用于测试接口与拒接，"
              "不能检验真实执行机构响应。两份记录保留了每帧哈希、时间与门控证据。","",
              "图中条带为照明对齐后的显示像素。四组观察直方图使用实际接受的晚窗测量。"
              "左下由标定参数固定预测，曝光锚定点与真正跨曝光留出身份见上表。",""]
    lines += ["### 正常演练延迟", "", *_table(("阶段", "样本数", "中位数 ms", "P95 ms"),
                [[name, row["n"], fmt(row["median"]), fmt(row["p95"])] for name, row in normal["latency_ms"].items()]), ""]
    (output/"report.md").write_text("\n".join(lines),encoding="utf-8")


def deliver_review(source, output):
    source_manifest = source / "manifest.json"
    manifest = read(source_manifest)
    inputs = {str(source_manifest): digest(source_manifest), str(DEFAULT_REGISTRY): digest(DEFAULT_REGISTRY)}
    for name in ("generation_audit.json", "metrology_models.json", "report.md"):
        path = source / name
        actual = digest(path)
        if actual != manifest["outputs"][name]:
            raise ValueError(f"Sealed source hash mismatch: {path}")
        inputs[str(path)] = actual
    if inputs[str(DEFAULT_REGISTRY)] != DEFAULT_HASH:
        raise ValueError("Default registry identity check failed")
    generation = read(source / "generation_audit.json")["chip2"]
    models = read(source / "metrology_models.json")
    notes = ["# 12-08 片 2 标定推荐复核", "", *_recommendation_notes(generation, models),
             f"六组配对、盲测误差、四联图与录制帧演练见[原封存报告](../{source.name}/report.md)。", ""]
    output.mkdir()
    write_recommended_archive(output, models)
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(notes))
    scripts = ("analyze_chip2_pancake_metrology.py", "chip2_pancake_calibration.py", "chip2_pancake_delivery.py")
    return seal(output, code=[ROOT / "tools" / name for name in scripts], inputs=inputs,
                linked_archive=output / ARCHIVE)


def stage_inputs(output):
    paths = {DEFAULT_REGISTRY,SCALE_FILE,ROUTE_PROTOCOL,GENERATION/"session_summary.json"}
    prev = ANALYSIS/"batch1_paired_metrology_20261207"
    paths.update(prev/name for name in ("generation_audit.json","observation_audit.json","manifest.json"))
    paths.update(PAIR/name for name in ("relief_verified/summary.json","generation_route1_comparison/summary.json",
                                       "generation_route1_comparison/generation_frames.json"))
    paths.update(p for root in {capture(k,r) for k in CAPTURES
                               for r in ("generation","observation") if k!="70_80" or r=="generation"}|{INTERRUPTED}
                 for p in root.rglob("*") if p.is_file())
    protocol=read(ROUTE_PROTOCOL)
    paths.update(Path(p) for p in protocol["source_hashes"])
    material=sorted(paths)
    with ThreadPoolExecutor(max_workers=4) as pool:
        source_hashes=dict(zip(map(str,material),pool.map(digest,material),strict=True))
    write(output/"source_hashes.preseal.json",source_hashes)
    print(len(source_hashes),flush=True)


def seal_package(output):
    raw=output/"source_hashes.preseal.json"
    source_hashes=read(raw)
    if source_hashes[str(DEFAULT_REGISTRY)] != DEFAULT_HASH or digest(DEFAULT_REGISTRY) != DEFAULT_HASH:
        raise ValueError("Registry hash mismatch")
    code = [*ROOT.glob("tools/chip2_pancake_*.py"),
            ROOT/"tools/analyze_chip2_pancake_metrology.py",
            ROOT/"backend/vision/plug_geometry.py",ROOT/"backend/campaign/tier1_supervision.py",
            ROOT/"backend/campaign/live_gateway.py",ROOT/"docs/INDEX.md",
            ROOT/"docs/control_tier1_paper_and_experiment_plan_20261206.md",
            ROOT/"docs/codex_task_pancake_geometry_and_chip2_calibration_20261208.md",
            ROOT/"tests/test_pancake_metrology_and_chip2_20261208.py"]
    raw.unlink()
    try:
        print(seal(output,code=code,inputs=source_hashes,linked_archive=output/ARCHIVE),flush=True)
    except Exception:
        write(raw,source_hashes)
        raise
