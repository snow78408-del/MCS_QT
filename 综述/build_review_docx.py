# -*- coding: utf-8 -*-
"""生成《液滴微流控在酿酒酵母培养与高产筛选中的应用》综述 Word 文档（含检测筛选章节）。"""
import os
import re

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "液滴微流控与酿酒酵母高产筛选综述.docx")

BODY_FONT_EA = "宋体"
BODY_FONT_ASCII = "Times New Roman"
HEAD_FONT_EA = "黑体"
BODY_SIZE = Pt(12)
LINE_SPACING = 1.5


def style_run(run, ea=BODY_FONT_EA, ascii_font=BODY_FONT_ASCII,
              size=BODY_SIZE, bold=False, color=None):
    run.font.name = ascii_font
    run.font.size = size
    run.bold = bold
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), ea)
    if color is not None:
        run.font.color.rgb = color


def add_hyperlink(paragraph, url, text, size=Pt(10.5)):
    part = paragraph.part
    r_id = part.relate_to(
        url, docx.opc.constants.RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), BODY_FONT_ASCII)
    rFonts.set(qn("w:hAnsi"), BODY_FONT_ASCII)
    rFonts.set(qn("w:eastAsia"), BODY_FONT_EA)
    rPr.append(rFonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F4E79")
    rPr.append(color)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size.pt * 2)))
    rPr.append(sz)
    new_run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    new_run.append(t)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


TOKEN = re.compile(r"\[\[([A-Za-z0-9_|]+)\]\]")
ORDER = []


def resolve(text):
    def repl(m):
        nums = []
        for k in m.group(1).split("|"):
            if k not in ORDER:
                ORDER.append(k)
            nums.append(ORDER.index(k) + 1)
        nums.sort()
        return "[" + ",".join(str(n) for n in nums) + "]"
    return TOKEN.sub(repl, text)


def body(doc, text, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = LINE_SPACING
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    style_run(p.add_run(resolve(text)))
    return p


def heading(doc, text, level=1):
    text = resolve(text)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    style_run(run, ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA,
              size=Pt(15 if level == 1 else 13), bold=True,
              color=RGBColor(0x1F, 0x1F, 0x1F))
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    style_run(p.add_run(resolve(text)), ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA,
              size=Pt(10.5), bold=True)


def shade(cell, hexcolor="EDEDED"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def make_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for i, w in enumerate(widths):
        table.columns[i].width = Cm(w)
    # 表头跨页重复
    trPr = table.rows[0]._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)
    for i, head in enumerate(headers):
        cell = table.cell(0, i)
        cell.width = Cm(widths[i])
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        style_run(p.add_run(resolve(head)), ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA,
                  size=Pt(9), bold=True)
        shade(cell)
    for r, row in enumerate(rows, start=1):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.width = Cm(widths[c])
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c in (0, 1, 2, 3) else WD_ALIGN_PARAGRAPH.CENTER
            style_run(p.add_run(resolve(value)), size=Pt(9))
    return table


def note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    style_run(p.add_run(resolve(text)), size=Pt(9))
    return p


REFS = {
    "agresti": ("Agresti J J, Antipov E, Abate A R, et al. Ultrahigh-throughput screening in "
                "drop-based microfluidics for directed evolution. Proceedings of the National Academy "
                "of Sciences, 2010, 107(9): 4004–4009.", "https://doi.org/10.1073/pnas.0910781107"),
    "baret": ("Baret J C, Miller O J, Taly V, et al. Fluorescence-activated droplet sorting (FADS): "
              "efficient microfluidic cell sorting based on enzymatic activity. Lab on a Chip, 2009, "
              "9(13): 1850–1858.", "https://doi.org/10.1039/b902504a"),
    "mazutis": ("Mazutis L, Gilbert J, Ung W L, et al. Single-cell analysis and sorting using "
                "droplet-based microfluidics. Nature Protocols, 2013, 8(5): 870–891.",
                "https://doi.org/10.1038/nprot.2013.046"),
    "kaminski": ("Kaminski T S, Scheler O, Garstecki P. Droplet microfluidics for microbiology: "
                 "techniques, applications and challenges. Lab on a Chip, 2016, 16(12): 2168–2187.",
                 "https://doi.org/10.1039/c6lc00367b"),
    "payne": ("Payne E M, Holland-Moritz D A, Sun S, et al. High-throughput screening by droplet "
              "microfluidics: perspective into key challenges and future prospects. Lab on a Chip, "
              "2020, 20(13): 2247–2262.", "https://doi.org/10.1039/d0lc00347f"),
    "stucki": ("Stucki A, Vallapurackal J, Ward T R, et al. Droplet microfluidics and directed "
               "evolution of enzymes: an intertwined journey. Angewandte Chemie International "
               "Edition, 2021, 60(46): 24368–24387.", "https://doi.org/10.1002/anie.202016154"),
    "liu": ("Liu H, Xu X, Peng K, et al. Microdroplet enabled cultivation of single yeast cells "
            "correlates with bulk growth and reveals subpopulation phenomena. Biotechnology and "
            "Bioengineering, 2021, 118(2): 647–658.", "https://doi.org/10.1002/bit.27591"),
    "fecker": ("Fecker T, de Kanter T, van Tatenhove-Pel R J. The effect of substrate and product "
               "transfer between polydisperse microdroplets on biological high-throughput screens. "
               "Scientific Reports, 2026, 16: 4318.", "https://doi.org/10.1038/s41598-025-25878-5"),
    "sjostrom": ("Sjostrom S L, Bai Y, Huang M, et al. High-throughput screening for industrial "
                 "enzyme production hosts by droplet microfluidics. Lab on a Chip, 2014, 14(4): "
                 "806–813.", "https://doi.org/10.1039/c3lc51202a"),
    "huang": ("Huang M, Bai Y, Sjostrom S L, et al. Microfluidic screening and whole-genome "
              "sequencing identifies mutations associated with improved protein secretion by yeast. "
              "Proceedings of the National Academy of Sciences, 2015, 112(34): E4689–E4696.",
              "https://doi.org/10.1073/pnas.1506460112"),
    "saleski": ("Saleski T E, Peng H, Lengger B, et al. High-throughput G protein-coupled "
                "receptor-based autocrine screening for secondary metabolite production in yeast. "
                "Biotechnology and Bioengineering, 2024, 121(10): 3283–3296.",
                "https://doi.org/10.1002/bit.28797"),
    "asama": ("Asama R, Liu C J S, Tominaga M, et al. Droplet-based microfluidic platform for "
              "detecting agonistic peptides that are self-secreted by yeast expressing a "
              "G-protein-coupled receptor. Microbial Cell Factories, 2024, 23: 104.",
              "https://doi.org/10.1186/s12934-024-02379-0"),
    "hu": ("Hu Y, Chen J, Tian S, et al. A growth-coupled progesterone-responsive biosensor for "
           "high-throughput microfluidic screening in Saccharomyces cerevisiae. Synthetic and "
           "Systems Biotechnology, 2026, 12: 301–311.", "https://doi.org/10.1016/j.synbio.2025.12.004"),
    "jiang": ("Jiang W, Du H, Huang X, et al. Sensitive, high-throughput, metabolic analysis by "
              "molecular sensors on the membrane surface of mother yeast cells. Nature "
              "Communications, 2025, 16: 8908.", "https://doi.org/10.1038/s41467-025-63964-4"),
    "xu": ("Xu L, Guo M, Jiang D, et al. Advances in high-throughput mutation breeding systems "
           "integrating atmospheric and room-temperature plasma (ARTP) with droplet-based "
           "microfluidics. Microbial Cell Factories, 2025, 24: 253.",
           "https://doi.org/10.1186/s12934-025-02873-z"),
    "martinez": ("Martinez J P O, Speight R E. High-throughput yeast engineering in biofoundries. "
                 "FEMS Yeast Research, 2026, 26: foag003.", "https://doi.org/10.1093/femsyr/foag003"),
    "mika": ("Mika T, Kalnins M, Spalvins K. The use of droplet-based microfluidic technologies for "
             "accelerated selection of Yarrowia lipolytica and Phaffia rhodozyma yeast mutants. "
             "Biology Methods and Protocols, 2024, 9(1): bpae049.",
             "https://doi.org/10.1093/biomethods/bpae049"),
    "guo": ("Guo S, Liang Z, Liao S, et al. CRISPR-enhanced β-carotene biosynthesis: droplet "
            "microfluidics-driven pathway optimization and high-yield terpenoid strain screening. "
            "Journal of Agricultural and Food Chemistry, 2026, 74(10): 8497–8507.",
            "https://doi.org/10.1021/acs.jafc.5c10513"),
    "bowman": ("Bowman E K, Wagner J M, Yuan S F, et al. Sorting for secreted molecule production "
               "using a biosensor-in-microdroplet approach. Proceedings of the National Academy of "
               "Sciences, 2021, 118(36): e2106818118.", "https://doi.org/10.1073/pnas.2106818118"),
    "hagen": ("Hagen S, Breitfeld M, Dietsche C L, et al. Application of a microdroplet array "
              "platform for high-throughput analysis of growth and natural product biosynthesis of "
              "Streptomyces. Microbial Cell Factories, 2026.",
              "https://doi.org/10.1186/s12934-026-03110-x"),
    "zhao": ("Zhao L, Li S, Yang Y, et al. Biosensor-based dual-color droplet microfluidic platform "
             "for precise high-throughput screening of erythromycin hyperproducers. Biosensors and "
             "Bioelectronics, 2025, 278: 117376.", "https://doi.org/10.1016/j.bios.2025.117376"),
    "sers": ("Li J, Rustam I, Liang S, et al. High-throughput microdroplet screening system based on "
             "surface-enhanced Raman spectroscopy for development of high-producing organic acid "
             "strains. Bioresource Technology, 2026, 444: 133913.",
             "https://doi.org/10.1016/j.biortech.2025.133913"),
    "hua": ("Hua, et al. Whole-cell biosensor and producer co-cultivation-based microfluidic "
            "platform for screening Saccharopolyspora erythraea with hyper erythromycin production. "
            "ACS Synthetic Biology, 2022, 11(8): 2697.",
            "https://doi.org/10.1021/acssynbio.2c00102"),
    "tu": ("Tu, et al. Droplet-based microfluidic platform for high-throughput screening of "
           "Streptomyces. Communications Biology, 2021, 4: 647.",
           "https://doi.org/10.1038/s42003-021-02186-y"),
    "wang2020": ("Wang, et al. Improvement of cis,cis-muconic acid production in Saccharomyces "
                 "cerevisiae through biosensor-aided genome engineering. ACS Synthetic Biology, "
                 "2020, 9(3): 634.", "https://doi.org/10.1021/acssynbio.9b00477"),
    "mormino": ("Mormino, et al. Identification of acetic acid sensitive strains through "
                "biosensor-based screening of a Saccharomyces cerevisiae CRISPRi library. Microbial "
                "Cell Factories, 2022, 21: 214.", "https://doi.org/10.1186/s12934-022-01938-7"),
    "millet": ("Millet, et al. Genetic selection for small molecule production in competitive "
               "microfluidic droplets. ACS Synthetic Biology, 2019, 8(8): 1737.",
               "https://doi.org/10.1021/acssynbio.9b00226"),
    "li2023": ("Li S, et al. Establishment of picodroplet-based co-culture system to improve "
               "erythritol production in Yarrowia lipolytica. Biochemical Engineering Journal, "
               "2023, 109036.", "https://doi.org/10.1016/j.bej.2023.109036"),
}


def build():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.6)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT_ASCII
    normal.font.size = BODY_SIZE
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT_EA)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.paragraph_format.space_before = Pt(6)
    t.paragraph_format.space_after = Pt(8)
    style_run(t.add_run("液滴微流控在酿酒酵母菌株培养、检测与高产筛选中的应用："
                        "进展、关键问题与展望"),
              ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA, size=Pt(17), bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.first_line_indent = Pt(21)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    style_run(p.add_run("摘要："), ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA,
              size=Pt(10.5), bold=True)
    style_run(p.add_run(
        "酿酒酵母是工业发酵与合成生物学中应用最广的真核底盘，菌株改造之后“从突变体库里找出高产克隆”"
        "长期受限于微孔板与摇瓶的通量。液滴微流控把单细胞包裹进皮升至纳升量级的独立液滴，使每个液滴"
        "成为可并行操作的微型生物反应器，并以每天 10⁶–10⁸ 个的量级完成培养与检测。本文认为，液滴"
        "只是容器，真正决定筛选能力的是检测：液滴内产物的读出方式（荧光生物传感器、自发荧光、拉曼/"
        "表面增强拉曼、单液滴质谱）与分选方式（荧光激活液滴分选、双乳液结合流式分选、竞争性生长选择）"
        "共同构成了筛选的上限。文章依次梳理液滴生成与单分散性控制、检测与分选的主要技术路线及其横向"
        "比较，评述酿酒酵母液滴培养与产量提升的代表性实证，并重点讨论区室化失效（乙醇等小分子经油相"
        "在液滴间串扰）、液滴多分散性、供氧与培养时长、破乳回收等制约因素。结论是：该领域的瓶颈已从"
        "“能不能筛”转向“筛得准不准”，单分散性、区室化完整性与检测正交性构成三个应当量化的工程"
        "指标。"), size=Pt(10.5))
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.first_line_indent = Pt(21)
    p.paragraph_format.space_after = Pt(10)
    style_run(p.add_run("关键词："), ea=HEAD_FONT_EA, ascii_font=HEAD_FONT_EA,
              size=Pt(10.5), bold=True)
    style_run(p.add_run("液滴微流控；酿酒酵母；高通量筛选；生物传感器；荧光激活液滴分选；"
                        "单液滴检测"), size=Pt(10.5))

    heading(doc, "1  引言")
    body(doc,
         "酿酒酵母（Saccharomyces cerevisiae）是燃料、化学品、食品配料与重组蛋白生产中应用最广的"
         "真核底盘。经过代谢工程或随机诱变之后，研究者通常面对 10³–10⁶ 量级的突变体库，瓶颈并不在"
         "“造库”，而在“选库”：96 孔板与摇瓶的通量一般只有每轮 10³–10⁴ 个克隆，且群体平均测量会把"
         "单细胞水平的异质性抹平——一个高产亚群可能只占千分之一，却在平均滴度里完全不可见。")
    body(doc,
         "液滴微流控提供了另一种组织方式：把单个细胞包裹进 1 pL–1 nL 的液滴，液滴即区室，分泌到胞外"
         "的产物被限制在极小体积内，浓度可比摇瓶高 3–6 个数量级，读数信噪比随之改善；配合荧光激活"
         "液滴分选（FADS），分选速率可达千赫兹量级，日筛选量进入 10⁶–10⁸。Agresti 等 2010 年在液滴内"
         "实现每天 10⁷ 量级变体的定向进化筛选，确立了“区室化—读出—分选”的基本范式[[agresti]]；"
         "FADS 的介电泳分选机制[[baret]]、单细胞分析流程[[mazutis]]以及多篇微生物学与酶定向进化"
         "综述[[kaminski|payne|stucki]]，则把这一范式逐步工程化。")
    body(doc,
         "但液滴本身只是容器。决定一次筛选能走多远的，是液滴内的产物如何被看见、被比较、被挑出来："
         "有没有与目标产物匹配的生物传感器，传感器的动态范围能否覆盖文库的产量分布，分选是否会把"
         "相邻液滴的“邻居效应”一并放大。因此本文把“检测与筛选”单列一章，与培养、产量提升并列讨论。"
         "全文以酿酒酵母为主线，大肠杆菌、链霉菌与耶氏酵母的工作仅在方法学对照需要时引用；所依据的"
         "文献以摘要与题录级信息为主，个别 Elsevier 论文未能获取全文，相关描述以其摘要为准。")

    heading(doc, "2  液滴作为微型生物反应器的技术基础")
    heading(doc, "2.1  液滴生成与单分散性", 2)
    body(doc,
         "液滴生成以 T 型通道、流动聚焦与共轴流动三种几何为主，液滴体积由两相流速比、通道尺寸与"
         "界面张力共同决定。工程上通常把直径变异系数（CV）小于 3% 视为单分散。单分散之所以是定量"
         "前提，原因有三：其一，体积差异直接改变泊松接种的分布，大液滴更容易落入两个以上细胞；其二，"
         "营养物总量与产物总量随体积缩放，同一荧光强度在不同体积下对应的比生产速率不同；其三，液滴"
         "体积决定了产物在油水界面的分配比例，小液滴的相对损失更大。Liu 等在建立液滴培养与摇瓶"
         "可比性时，明确使用单分散皮升液滴作为前提条件[[liu]]。")
    body(doc,
         "因此，把直径 CV 作为可报告的过程质量属性，并以在线视觉测量加泵流量闭环把 CV 压到几个"
         "百分点以内，并不是“把液滴做漂亮”，而是让后续所有定量结论成立的前置条件。")

    heading(doc, "2.2  接种统计与培养条件", 2)
    body(doc,
         "单细胞包裹遵循泊松分布，期望细胞数 λ 等于细胞浓度与液滴体积之积。λ 取 0.1–0.3 时，单细胞"
         "液滴占多数，双细胞液滴虽是小概率事件，却会系统性抬高“高产”读数，且难以从荧光分布中区分。"
         "供氧方面，氟油对氧的透过性优于矿物油，液滴比表面积大，短时培养一般不受氧限制；但酿酒酵母"
         "虽以发酵为主，生长与甾体、萜类等产物的合成仍依赖氧，长时间培养（>24 h）后液滴内氧耗尽会"
         "造成产量低估。蒸发与渗透压由氟油加 PFPE-PEG 类表面活性剂体系抑制，培养基渗透压需与液滴内"
         "水活度匹配，否则液滴会在培养过程中收缩。")
    body(doc,
         "培养时长取决于目标产物：分泌型酶通常需要 12–24 h 才能积累到可检测水平，次级代谢产物与"
         "甾体转化往往更长。时长与串扰是一对矛盾——培养越久，产物穿油相扩散的机会越多。")

    heading(doc, "3  检测与筛选技术")
    body(doc,
         "液滴筛选的能力上限由检测决定。按“是否需要为产物专门构建报告体系”，可以把现有路线分成"
         "有标记与无标记两大类；按“如何把目标液滴挑出来”，又可分为主动分选与被动选择。本节按这两个"
         "维度展开。")
    heading(doc, "3.1  荧光报告与全细胞生物传感器", 2)
    body(doc,
         "荧光报告是液滴筛选最成熟的一类。按识别元件可分为三种：转录因子型传感器识别小分子代谢物，"
         "通过启动子—荧光蛋白把胞内浓度转成荧光；G 蛋白偶联受体（GPCR）型传感器识别自分泌肽与小分子"
         "配体，适合分泌型产物；核受体型传感器识别甾体等疏水配体，是甾体转化筛选少有的可用工具。"
         "三类传感器的共同要求是：响应区间覆盖文库的产量分布、对目标产物与类似物有足够区分度、"
         "背景泄漏低。")
    body(doc,
         "工程实现上，传感器可以和生产菌共包被，也可以在液滴生成后用皮升注射引入。Bowman 等把"
         "全细胞生物传感器与生产菌共包被或经皮升注射送入液滴，在大肠杆菌、酿酒酵母与耶氏酵母三种"
         "宿主上分别检测三乙酸内酯、柚皮素与 L-DOPA 的分泌，说明这套“传感器—液滴”接口具有跨宿主"
         "的可移植性[[bowman]]。在酵母内部，生物传感器还被用于指导基因组工程：Wang 等在酿酒酵母中"
         "以生物传感器辅助基因组改造提高顺,顺-粘康酸产量[[wang2020]]；Mormino 等用生物传感器筛选"
         "酿酒酵母 CRISPRi 文库，找出对乙酸敏感的菌株[[mormino]]。这两项工作代表了“传感器不只是"
         "筛子，也是基因组挖掘工具”的方向。")
    heading(doc, "3.2  分选：FADS、双乳液与竞争性选择", 2)
    body(doc,
         "FADS 以荧光触发介电泳偏转，是液滴主动分选的主流方案，分选速率可达千赫兹量级，且对液滴"
         "体积与油相有较好的兼容性[[baret]]。其局限在于依赖上游荧光信号，且分选后需要破乳才能回收"
         "细胞。双乳液路线把液滴再包进一层水相，形成水包油包水结构，使液滴可以直接进入商用流式"
         "细胞分选仪；Saleski 等以该方案筛选酵母自分泌产物，并与微孔板、琼脂空间分隔做了系统对比[[saleski]]。")
    body(doc,
         "另一类思路是“不主动分选，而让高产者自己胜出”。Millet 等在液滴内构建竞争性遗传选择，"
         "让产物合成能力转化为生长或存活优势，从而省去光学读出[[millet]]；Hua 等则把生产菌与"
         "传感器菌共培养在同一液滴中，由传感器菌把红霉素产量转成可读信号，用于筛选红色糖多孢菌"
         "高产株[[hua]]。这类方案降低了对荧光硬件的依赖，代价是选择压力可能引入非目标突变。")
    heading(doc, "3.3  无标记检测：自发荧光、拉曼与质谱", 2)
    body(doc,
         "相当多的工业产物没有可用的生物传感器，无标记检测因此成为必要的补充。第一类是产物自发"
         "荧光：β-胡萝卜素等萜类在可见光区有特征发射，Guo 等直接以自发荧光为读出，在生产株与非"
         "生产株 1:1 共包被时实现 100% 的表型特异性，并结合多轮 FADS 完成 CRISPRa/i 文库筛选[[guo]]。"
         "第二类是振动光谱：Li 等建立基于表面增强拉曼散射（SERS）的微液滴高通量筛选系统，用于"
         "有机酸高产菌株的筛选，其优势是化学指纹带来的特异性，代价是基底制备与信号重现性[[sers]]。"
         "第三类是质谱：Hagen 等在固定液滴阵列上用 MALDI-TOF 质谱对单液滴中的天然产物做鉴定，"
         "在链霉菌中检出放线菌素 X2，并用大面积培养加 LC-MS 交叉验证[[hagen]]。质谱给出的是确定性"
         "鉴定，但通量低、且多为破坏性检测，适合作为“确认”而非“初筛”手段。")
    heading(doc, "3.4  成像与机器学习判读", 2)
    body(doc,
         "当读出不是单一荧光强度，而是液滴内的空间图案时，图像分析就成为检测的一部分。Asama 等"
         "在液滴内让酵母共表达人源 AGTR1 受体与分泌型血管紧张素 II，用显微成像加机器学习判读荧光"
         "报告，从混合文库中检出摇瓶检不出的稀有阳性克隆[[asama]]。这类方法的潜力在于把形态、出芽"
         "状态、荧光定位等维度一并纳入筛选，而不只是读一个数。")
    heading(doc, "3.5  平台形态：流式液滴与固定液滴阵列", 2)
    body(doc,
         "按液滴是否流动，平台可分为两类。流式液滴适合高通量分选，液滴在管道中连续生成、培养、"
         "检测并被分选，通量最高，但对培养时长与在线观测不友好。固定液滴阵列把液滴锚定在芯片或"
         "玻片上，便于长时间培养、重复成像与多模态检测：Hagen 等的平台在一张玻片上布置 10 450 个"
         "纳升液滴，可同时监测生长、形态与生物活性，并对单液滴做质谱鉴定[[hagen]]；Tu 等则用"
         "液滴微流控平台对链霉菌做高通量筛选[[tu]]。阵列形态牺牲了分选速度，换来了观测深度与"
         "定位能力，适合机制研究与“少而深”的筛选。")
    heading(doc, "3.6  检测模态的横向比较", 2)
    caption(doc, "表 1  液滴筛选主要检测与分选模态的比较")
    make_table(
        doc,
        ["检测/分选模态", "读出原理", "标记需求", "通量", "主要局限", "代表文献"],
        [
            ["荧光生物传感器", "产物结合转录因子/GPCR/核受体后驱动荧光报告",
             "需遗传编码传感器", "10⁶–10⁸/天", "每种产物需定制；动态范围与类似物交叉",
             "[[bowman|hu|wang2020]]"],
            ["生长偶联选择", "产物合成转化为生长或抗性优势", "无需光学标记", "高",
             "选择压力引入非目标突变；周期长", "[[hu]]"],
            ["FADS 主动分选", "荧光触发介电泳偏转", "依赖上游荧光", "kHz 级分选",
             "需破乳回收；油相与剪切兼容性", "[[baret]]"],
            ["双乳液 + FACS", "水包油包水液滴进入商用流式分选仪", "依赖上游荧光", "10⁶–10⁷/天",
             "制备与液滴稳定性要求高", "[[saleski]]"],
            ["自发荧光", "萜类等产物天然荧光", "无需", "高", "仅限少数天然荧光产物", "[[guo]]"],
            ["拉曼/SERS", "分子振动指纹，可加增强基底", "无需或需增强基底", "中",
             "灵敏度与重现性依赖基底", "[[sers]]"],
            ["单液滴质谱", "MALDI-TOF 或 LC-MS 直接鉴定", "无需", "低–中",
             "破坏性、离线、通量低", "[[hagen]]"],
            ["细胞表面传感器", "报告元件锚定于母细胞膜外表面", "需工程化", ">10⁷/次",
             "仅适用于分泌型产物", "[[jiang]]"],
        ],
        widths=[2.4, 3.6, 2.3, 1.8, 3.6, 1.9],
    )
    note(doc, "注：通量为文献报道的量级区间，实际取决于液滴体积、培养时长与分选设备；"
              "“无需标记”指不需要为产物专门构建基因编码传感器。")

    heading(doc, "4  酿酒酵母液滴培养的实证")
    heading(doc, "4.1  液滴培养与摇瓶的一致性", 2)
    body(doc,
         "Liu 等系统回答了“液滴培养是否等价于小体积摇瓶”这一基础问题[[liu]]。他们用单分散皮升"
         "液滴包裹单个酿酒酵母与毕赤酵母细胞，在液滴内监测生长，并以酸胁迫和钾离子对丙酸耐受作为"
         "扰动变量。结论有三点：液滴内单细胞的平均生长趋势与 bulk 培养一致；液滴包裹本身不显著"
         "降低存活率；液滴能够分辨出 bulk 平均所掩盖的亚群差异。")
    body(doc,
         "这三点结论的意义是双向的。一方面，它支持把液滴当作可外推的微型发酵罐，液滴内测得的生长"
         "参数有资格用于排序与筛选；另一方面，“能分辨亚群”也提醒我们，单液滴读数的离散度中有一部分"
         "是真实的生物学异质性，不能全部归因于技术噪声，反之亦然——这正是后文强调对照实验的原因。")
    heading(doc, "4.2  区室化的边界：小分子串扰", 2)
    body(doc,
         "Fecker 等用生物传感器直接检验了“液滴彼此独立”这一假设，结论对酿酒酵母尤为不利[[fecker]]："
         "乙醇可以分配进油相并在相邻液滴中造成非预期的细胞生长；弱酸跨液滴转移会拉低邻近液滴的 pH；"
         "液滴尺寸的多分散会放大这两种效应。对于以乙醇为主要产物、且在高产株中产醇更多的酿酒酵母，"
         "串扰的方向性偏差是“高估”——邻居看起来也高产，假阳性因此被系统性放大。")
    body(doc,
         "可操作的缓解手段包括：选用产物分配系数更低的油相与表面活性剂组合；缩短培养时间；把液滴"
         "做到严格单分散，使串扰在统计上均匀而非集中在少数小液滴；设置无细胞液滴与“仅加产物”的"
         "对照，直接量化串扰幅度；对易扩散产物改用双乳液，用水相薄层把液滴隔开。液滴筛选的可靠性，"
         "首先取决于区室化是否真的成立。")

    heading(doc, "5  液滴筛选驱动的产量提升")
    heading(doc, "5.1  分泌蛋白与工业酶", 2)
    body(doc,
         "Sjostrom 等以荧光底物在液滴内检测分泌酶活，建立了工业酶生产宿主的高通量筛选路线[[sjostrom]]；"
         "Huang 等进一步把液滴筛选与全基因组测序结合，对筛选出的高分泌酵母克隆做基因组解析，定位"
         "与蛋白分泌相关的突变[[huang]]。后者的价值在于闭环：液滴给出表型排序，测序给出基因型解释，"
         "二者相互校验，避免了“筛到高产株却不知道为什么高”的常见困境。")
    heading(doc, "5.2  小分子次级代谢：自分泌与共培养传感", 2)
    body(doc,
         "对小分子产物，难点在于传感器必须与生产通路共存。Saleski 等把生产模块与 GPCR 传感器整合"
         "进同一株酿酒酵母，并把“区室化方式”本身当作变量，系统比较微孔板、琼脂空间分隔与双乳液加"
         "FACS 三种方案，以色胺和血清素为模型，证明双乳液方案能够富集高产菌株[[saleski]]。Asama 等"
         "则以液滴的体积浓缩效应弥补低丰度：酵母在液滴内自分泌血管紧张素 II 并激活共表达的 AGTR1，"
         "荧光报告配合图像判读，可检出摇瓶漏检的稀有阳性[[asama]]。")
    body(doc,
         "当产物难以直接构建传感器时，共培养是一种折中：Hua 等把红色糖多孢菌生产菌与传感器菌"
         "共包被，由后者报告红霉素产量[[hua]]；Li 等则在皮升液滴中把耶氏酵母与其他菌共培养，"
         "以提高赤藓糖醇产量[[li2023]]。共培养的关键是两种菌的比例、营养竞争与信号分子的跨细胞"
         "传递，比单菌体系更难标定，但绕开了“在生产菌里塞传感器”的遗传操作负担。")
    heading(doc, "5.3  甾体类与难溶底物：生长偶联筛选", 2)
    body(doc,
         "甾体转化是液滴筛选较难啃的一块：底物疏水、产物无天然荧光、传感器开发成本高。Hu 等构建了"
         "孕酮响应的生长偶联生物传感器，用 HP-β-CD 提高孕烯醇酮溶解度，以 ARTP 诱变建库，再用"
         "生物传感器触发的 FADS 分选[[hu]]。筛出的 5 个变体在 1 mM 孕烯醇酮下，孕酮滴度比野生型高"
         "2.0–3.37 倍，而 3β-羟类固醇脱氢酶本身的序列并未改变——提升来自表达、调控或辅因子供给等"
         "上游环节。")
    body(doc,
         "生长偶联把读出从“荧光强度”换成“能否生长”，绕开了荧光动态范围的限制，但代价是选择压力"
         "可能引入与目标无关的适应性突变，因此必须用酶活测定与产物谱做正交验证。这与 5.1 节的"
         "表型—基因型闭环是同一个道理：液滴只负责富集，结论要靠第二种方法确认。")
    heading(doc, "5.4  与单细胞表面传感的对照", 2)
    body(doc,
         "把传感器锚定在母细胞膜外表面是近年的另一条路线。Jiang 等利用酵母出芽分裂时母细胞保留"
         "锚定传感器的特性，让分泌产物在母细胞表面积累，检测限达到 100 nM，单次可分析超过 10⁷ 个"
         "细胞，比常规液滴筛选快 30 倍以上，12 分钟内从 2.2×10⁶ 个变体中挑出前 0.05%[[jiang]]。"
         "对分泌型产物而言，这条路绕过了破乳回收，是液滴路线最直接的竞争技术；但液滴仍有多产物"
         "并行、以体积为已知量的绝对定量、分选后单细胞基因组回收三项难以替代的优势。")
    heading(doc, "5.5  邻近宿主的旁证与产量量化", 2)
    body(doc,
         "在酵母底盘上，Guo 等利用 β-胡萝卜素自发荧光，以生产株与非生产株 1:1 共包被实现 100% 的"
         "表型特异性，结合全基因组 CRISPRa/i 文库与多轮 FADS，筛出 15 个候选靶点、10 个经摇瓶"
         "验证有效，其中 ΔHMO1 突变株的 β-胡萝卜素滴度达 33.71 mg/L，比亲本提高 149.15%[[guo]]。"
         "在放线菌中，Zhao 等用双色生物传感器液滴平台精准筛选红霉素高产株[[zhao]]；Tu 等建立了"
         "面向链霉菌的液滴高通量筛选平台[[tu]]；Hagen 等则用固定液滴阵列把生长、活性与质谱鉴定"
         "放在同一张玻片上[[hagen]]。这些工作共同说明：检测模态的选择，往往比液滴本身更能决定"
         "一次筛选的成败。")
    caption(doc, "表 2  液滴/微流控筛选提升产量的代表性研究")
    make_table(
        doc,
        ["宿主", "目标产物", "筛选策略", "检测/分选", "效果", "文献"],
        [
            ["酿酒酵母", "分泌型蛋白", "液滴筛选 + 全基因组测序", "荧光底物",
             "定位分泌相关突变", "[[huang]]"],
            ["酿酒酵母", "工业酶", "液滴 + 荧光底物", "荧光", "建立宿主筛选路线", "[[sjostrom]]"],
            ["酿酒酵母", "孕酮（甾体转化）", "ARTP 建库 + 生长偶联传感器 + FADS", "生长/荧光",
             "滴度提高 2.0–3.37 倍", "[[hu]]"],
            ["酿酒酵母", "色胺、血清素", "GPCR 自分泌 + 双乳液 FACS", "荧光",
             "富集高产株", "[[saleski]]"],
            ["酿酒酵母", "分泌型多肽", "GPCR 液滴 + 图像判读", "荧光 + 机器学习",
             "检出摇瓶漏检的稀有阳性", "[[asama]]"],
            ["工程酵母底盘", "β-胡萝卜素", "CRISPRa/i 文库 + 多轮 FADS", "自发荧光",
             "滴度提高 149.15%", "[[guo]]"],
            ["红色糖多孢菌", "红霉素", "双色生物传感器液滴平台", "双色荧光",
             "精准筛高产株", "[[zhao]]"],
            ["链霉菌", "放线菌素等天然产物", "固定液滴阵列", "MALDI-TOF 质谱",
             "单液滴鉴定", "[[hagen]]"],
        ],
        widths=[2.2, 2.4, 4.2, 2.8, 2.6, 1.4],
    )
    note(doc, "注：表中“效果”按原文摘要表述；工程酵母底盘指 Guo 等使用的 YsL4，并非酿酒酵母。")

    heading(doc, "6  与育种体系的整合")
    body(doc,
         "液滴筛选并非孤立技术，它在三条育种路线上扮演不同角色。其一是随机诱变：ARTP、紫外或化学"
         "诱变产生的 10⁵–10⁶ 量级文库，恰好匹配液滴的通量，Xu 等对此类“诱变 + 液滴高通量筛选”"
         "体系做了系统综述[[xu]]，这也是工业菌株改良中成本最低、最通用的组合。其二是理性设计与"
         "文库构建：定点突变库或启动子库配合液滴筛选，前提是传感器对目标产物足够特异。其三是"
         "CRISPR 文库：Guo 等的工作把筛选对象从单基因扩展到全基因组的调控网络[[guo]]。")
    body(doc,
         "在更宏观的层面，Martinez 与 Speight 把液滴放回生物铸造厂的“设计—构建—测试—学习”循环中"
         "考察，认为液滴是测试环节的通量放大器[[martinez]]；Mika 等则给出了耶氏酵母与红法夫酵母的"
         "具体操作细节[[mika]]。这些工作共同指向一个判断：液滴不替代发酵罐，它把进入复筛的候选株"
         "从 10³ 提升到 10⁶，从而改变漏斗上层的形状。")

    heading(doc, "7  关键挑战")
    body(doc,
         "（1）串扰与假阳性。乙醇与弱酸的跨液滴转移会系统性高估产量，多分散液滴放大该效应[[fecker]]。"
         "这是当前最需要在实验设计层面解决的问题，而非靠算法校正。")
    body(doc,
         "（2）多分散性与定量。直径 CV 直接进入接种分布、产物浓度与界面分配三个环节；缺少在线"
         "直径质控时，“荧光强度—产量”的换算关系会随批次漂移。")
    body(doc,
         "（3）供氧、培养时长与生长代价。高产突变常伴随生长减慢，生长偶联筛选若培养时间不足，会把"
         "“长得慢但产量高”的克隆误判为阴性；延长培养又加剧串扰与蒸发。这一矛盾没有通用解，只能"
         "按产物逐一标定。")
    body(doc,
         "（4）破乳与回收。酵母细胞壁坚韧，化学破乳与电破乳对细胞活性的影响需逐株评估；分选后直接"
         "打点至微孔板，或采用双乳液体系，是目前较稳妥的两条路径。")
    body(doc,
         "（5）传感器性能与检测通量的错配。生物传感器开发周期长、动态范围有限，而无标记方法（SERS、"
         "质谱）通量偏低；二者之间的“中间地带”——例如自发荧光产物与通用化学显色——仍然稀缺。")
    body(doc,
         "（6）与真实发酵条件的差距。液滴是批式、无搅拌、pH 与溶氧不可控的微环境，初筛结果必须在"
         "微孔板与小试发酵罐中复验；把液滴定位为“漏斗上层”而非“结论”，是使用它的正确姿势。")

    heading(doc, "8  展望")
    body(doc,
         "第一，单分散性的闭环工程。把液滴直径的在线测量与泵流量控制闭成回路，使 CV 成为可报告、"
         "可追溯的质量属性，是让液滴筛选从“方法学演示”走向“可重复工艺”的第一步。")
    body(doc,
         "第二，多模态检测的并行化。把荧光、自发荧光、拉曼与低通量质谱串在同一条流程上：先用"
         "高通量荧光或自发荧光初筛，再用 SERS 或质谱做确定性确认，可以在通量与特异性之间取得"
         "更好的平衡[[sers|hagen]]。")
    body(doc,
         "第三，分选后单细胞组学。把 FADS 分选的液滴直接接入单细胞测序或培养组学，可把“表型—"
         "基因型”闭环压缩到一次实验，减少反复建库的成本。")
    body(doc,
         "第四，统计与建模。以液滴体积为已知量做绝对定量，用混合效应模型把生物学异质性与技术"
         "噪声分离，可以让“液滴里的高产”具备统计意义上的可判别性。")
    body(doc,
         "第五，与图像分析和自动化的结合。Asama 等已示范用机器学习判读液滴内荧光图像[[asama]]；"
         "把形态、出芽状态等维度纳入筛选，可能为“产量—生长—形态”的联合优化提供新的选择压力。")

    heading(doc, "9  结论")
    body(doc,
         "液滴微流控在酿酒酵母上的证据链已相对完整：液滴培养与摇瓶在平均生长上一致[[liu]]，"
         "区室化失效的边界与机制清晰[[fecker]]，多条筛选路线给出了可复现的产量提升——分泌蛋白的"
         "突变定位[[huang]]、自分泌小分子的稀有阳性检出[[saleski|asama]]、甾体转化的 2.0–3.37 倍"
         "滴度提升[[hu]]。而支撑这些结果的，是检测技术的进步：生物传感器把不可见的产量变成可读的"
         "荧光，无标记方法把“没有传感器”的产物也纳入筛选，分选技术则决定这些读数能否被兑现成"
         "菌株。")
    body(doc,
         "因此，该领域的瓶颈已经从“能不能筛”转向“筛得准不准”：单分散性、区室化完整性与检测"
         "正交性，构成三个可以量化、也应当写进筛选流程的三项工程指标。对于以液滴直径精确控制为"
         "核心能力的系统而言，把直径 CV 与串扰对照纳入质量控制，是把方法学优势转化为菌株产量的"
         "现实路径。")

    heading(doc, "参考文献")
    for i, key in enumerate(ORDER, start=1):
        text, url = REFS[key]
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        style_run(p.add_run("[%d] %s " % (i, text)), size=Pt(10.5))
        add_hyperlink(p, url, url)

    doc.save(OUT)
    print("saved:", OUT)
    print("refs:", len(ORDER), "->", ORDER)


if __name__ == "__main__":
    build()
