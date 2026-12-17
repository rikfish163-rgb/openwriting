"""Zero-bloat HTML5 Studio Web UI (stdlib ThreadingHTTPServer) with optional Gradio launcher."""

from __future__ import annotations

import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping
import html as _html

from PIL import Image

from openwriting.app.engine import (
    VALID_INKFLOW_MODES,
    VALID_MODES,
    VALID_PENS,
    VALID_ROUTES,
    VALID_TEMPLATES,
    GenerationRequest,
    OpenWritingService,
    build_sample_reference_photo,
)
from openwriting.compiler import (
    FullPhysicsLabReportSpec,
    default_full_lab_plot,
    default_full_lab_table,
)


def _default_ui_payload(default_route: str = "motorfield") -> dict[str, Any]:
    spec = FullPhysicsLabReportSpec()
    tbl = default_full_lab_table()
    plt = default_full_lab_plot()
    csv_lines = [",".join(tbl.headers)] + [",".join(r) for r in tbl.rows]
    plot_lines = [
        f"{x}, {y}, {e}"
        for (x, y), e in zip(plt.data_points, plt.y_errors or [0.0] * len(plt.data_points))
    ]
    return {
        "routes": list(VALID_ROUTES),
        "inkflow_modes": list(VALID_INKFLOW_MODES),
        "pen_types": list(VALID_PENS),
        "output_modes": list(VALID_MODES),
        "template_kinds": list(VALID_TEMPLATES),
        "defaults": {
            "template_kind": "full_lab_report",
            "title": spec.title,
            "prose_text": "\n".join(
                [spec.purpose_text, spec.principle_text, spec.procedure_text, spec.analysis_text]
            ),
            "formulas_text": spec.display_formula,
            "table_csv": "\n".join(csv_lines),
            "plot_points_text": "\n".join(plot_lines),
            "route": default_route,
            "inkflow_mode": "elastic",
            "pen_type": "gel",
            "ink_color": "#141928",
            "baseline_wobble": 0.25,
            "cell_squeeze": 0.20,
            "cross_out_prob": 0.0,
            "casualness": 1.0,
            "enable_adapt": False,
            "adapt_budget_seconds": 15.0,
            "output_mode": "print",
            "dpi": 150,
            "seed": 42,
        },
    }


def render_sufficiency_card_html(report: Mapping[str, Any] | None) -> str:
    """Render a standalone HTML card summarizing UploadSufficiencyReport (for Gradio & tests)."""
    if not report:
        return (
            '<div style="border:1px solid #dfd9ce;border-radius:8px;padding:12px;background:#faf8f4;'
            'font-size:13px;color:#5a6475;">'
            '<div style="font-weight:700;color:#171c26;margin-bottom:4px;">字迹充分度与预期相似度</div>'
            '请上传 1 张或多张日常手写白纸正拍照片（建议 20–50 字），系统将自动评估 96 基元覆盖率、'
            '预期相似度区间与补传建议。</div>'
        )

    grade = str(report.get("confidence_grade", "D"))
    grade_colors = {
        "A": ("#15803d", "#dcfce7"),
        "B+": ("#0f766e", "#ccfbf1"),
        "B": ("#1d4ed8", "#dbeafe"),
        "C": ("#b45309", "#fef3c7"),
        "D": ("#b91c1c", "#fee2e2"),
    }
    fg, bg = grade_colors.get(grade, ("#334155", "#e2e8f0"))
    lo = float(report.get("expected_similarity_low_pct", 0.0))
    hi = float(report.get("expected_similarity_high_pct", 0.0))
    n_chars = int(report.get("n_valid_chars", 0))
    n_lines = int(report.get("n_lines", 0))
    prim = float(report.get("primitive_coverage_pct", 0.0))
    qual = float(report.get("image_quality_score", 0.0))
    dh = float(report.get("entropy_reduction_bits", 0.0))
    cats = report.get("category_coverage") or {}
    missing_set = set(report.get("missing_categories") or [])
    recs = report.get("recommendations_zh") or []

    bars_html: list[str] = []
    for cat_name, frac in cats.items():
        pct = max(0.0, min(100.0, float(frac) * 100.0))
        is_miss = cat_name in missing_set or pct < 65.0
        bar_col = "#d97706" if is_miss else "#1d4ed8"
        label_col = "#b45309" if is_miss else "#171c26"
        bars_html.append(
            f'<div style="margin:5px 0;">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;color:{label_col};">'
            f'<span>{_html.escape(str(cat_name))}{"（偏弱）" if is_miss else ""}</span>'
            f'<span style="font-variant-numeric:tabular-nums;font-weight:600;">{pct:.0f}%</span></div>'
            f'<div style="height:6px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin-top:2px;">'
            f'<div style="height:100%;width:{pct:.1f}%;background:{bar_col};border-radius:999px;"></div>'
            f'</div></div>'
        )

    recs_html = "".join(
        f'<li style="margin:3px 0;">{_html.escape(str(r))}</li>' for r in recs
    )
    return (
        f'<div style="border:1px solid #dfd9ce;border-radius:9px;padding:12px 14px;background:#faf8f4;font-size:12.5px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
        f'<span style="font-weight:700;font-size:13px;color:#171c26;">字迹充分度与预期相似度</span>'
        f'<span style="padding:2px 10px;border-radius:999px;font-weight:700;font-size:12px;color:{fg};background:{bg};">评级 {_html.escape(grade)}</span>'
        f'</div>'
        f'<div style="display:flex;align-items:baseline;gap:10px;margin-bottom:8px;">'
        f'<span style="font-size:22px;font-weight:800;color:#171c26;font-variant-numeric:tabular-nums;">{lo:.1f}% – {hi:.1f}%</span>'
        f'<span style="font-size:12px;color:#5a6475;">预期个人笔迹相似度</span>'
        f'</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;font-size:11.5px;color:#334155;">'
        f'<span style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:2px 7px;">识别 {n_chars} 字 · {n_lines} 行</span>'
        f'<span style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:2px 7px;">96基元覆盖 {prim:.1f}%</span>'
        f'<span style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:2px 7px;">拍摄质量 {qual:.0f}/100</span>'
        f'<span style="background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:2px 7px;">ΔH {dh:.2f} bits</span>'
        f'</div>'
        f'<div style="margin-bottom:8px;">{"".join(bars_html)}</div>'
        f'<ul style="margin:6px 0 0;padding-left:18px;color:#334155;line-height:1.45;">{recs_html}</ul>'
        f'</div>'
    )


def build_studio_html(*, default_route: str = "motorfield") -> str:
    """Return a clean, zero-CDN interactive HTML5 Studio SPA."""
    presets_json = json.dumps(_default_ui_payload(default_route=default_route), ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OpenWriting Studio — Physics-Grounded Handwriting Synthesis</title>
<style>
  :root {{
    --bg: #f6f4ef;
    --panel: #ffffff;
    --ink: #171c26;
    --muted: #5a6475;
    --border: #dfd9ce;
    --accent: #1d4ed8;
    --accent-dark: #153ca8;
    --ok: #15803d;
    --fail: #b91c1c;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: system-ui, -apple-system, "Noto Sans CJK SC", sans-serif;
    background: var(--bg); color: var(--ink);
  }}
  header {{
    background: var(--ink); color: #f8fafc; padding: 14px 22px;
    display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap;
  }}
  header h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.3px; }}
  header .tag {{ font-size: 12px; color: #93c5fd; }}
  .header-right {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .lang-switch {{
    display: inline-flex; border: 1px solid #334155; border-radius: 999px;
    background: #0f172a; padding: 2px; gap: 2px;
  }}
  .lang-btn {{
    border: none; background: transparent; color: #cbd5e1; font-size: 12px; font-weight: 600;
    padding: 4px 10px; border-radius: 999px; cursor: pointer; transition: all 0.15s ease;
  }}
  .lang-btn.active {{ background: #2563eb; color: #ffffff; }}
  .lang-btn:hover:not(.active) {{ color: #ffffff; }}
  .field-hint {{
    font-size: 11.5px; color: var(--muted); line-height: 1.45; margin-top: 4px;
  }}
  .layout {{
    display: grid; grid-template-columns: 430px 1fr; gap: 18px;
    max-width: 1440px; margin: 18px auto; padding: 0 18px 28px;
  }}
  @media (max-width: 980px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }}
  .section-title {{
    font-size: 13px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.6px; color: var(--muted); margin: 14px 0 8px;
    border-bottom: 1px solid var(--border); padding-bottom: 4px;
  }}
  .section-title:first-child {{ margin-top: 0; }}
  label {{ display: block; font-size: 12px; font-weight: 600; margin: 8px 0 4px; }}
  input[type="text"], input[type="number"], select, textarea {{
    width: 100%; padding: 7px 9px; border: 1px solid #cbd5e1;
    border-radius: 6px; font-size: 13px; font-family: inherit; background: #fff;
  }}
  textarea {{ resize: vertical; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; }}
  .row2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .row3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }}
  .btn {{
    display: inline-block; padding: 10px 16px; border: none; border-radius: 7px;
    background: var(--accent); color: #fff; font-weight: 600; font-size: 14px;
    cursor: pointer; width: 100%; margin-top: 14px;
  }}
  .btn:hover {{ background: var(--accent-dark); }}
  .btn:disabled {{ opacity: 0.6; cursor: wait; }}
  .btn-secondary {{
    display: inline-block; padding: 7px 12px; border: 1px solid var(--border);
    border-radius: 6px; background: #fff; color: var(--ink); font-size: 12px;
    text-decoration: none; font-weight: 600; cursor: pointer;
  }}
  .preview-bar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    justify-content: space-between; margin-bottom: 12px;
  }}
  .pill {{
    display: inline-block; padding: 3px 9px; border-radius: 999px;
    font-size: 12px; font-weight: 600; background: #e2e8f0; color: var(--ink);
  }}
  .pill.ok {{ background: #dcfce7; color: var(--ok); }}
  .pill.fail {{ background: #fee2e2; color: var(--fail); }}
  .preview-frame {{
    background: #e9e5dc; border-radius: 8px; padding: 14px;
    min-height: 460px; display: flex; justify-content: center; align-items: center;
  }}
  .preview-frame img {{
    max-width: 100%; height: auto; box-shadow: 0 8px 24px rgba(0,0,0,0.14);
    border-radius: 3px; background: #fff;
  }}
  pre.metrics {{
    background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 7px;
    font-size: 12px; overflow-x: auto; max-height: 220px; margin-top: 12px;
  }}
  .suff-card {{
    margin-top: 10px; padding: 11px 12px; border: 1px solid var(--border);
    border-radius: 8px; background: #faf8f4; font-size: 12px;
  }}
  .suff-head {{
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;
  }}
  .suff-title {{ font-weight: 700; font-size: 12.5px; color: var(--ink); }}
  .suff-sim {{
    font-size: 20px; font-weight: 800; color: var(--ink);
    font-variant-numeric: tabular-nums; margin: 2px 0 6px;
  }}
  .suff-stats {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }}
  .suff-chip {{
    background: #fff; border: 1px solid #e2e8f0; border-radius: 5px;
    padding: 2px 6px; font-size: 11px; color: #334155;
  }}
  .cov-row {{ margin: 4px 0; }}
  .cov-meta {{ display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; }}
  .cov-track {{ height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
  .cov-fill {{ height: 100%; border-radius: 999px; transition: width 0.25s ease; }}
  .suff-recs {{ margin: 7px 0 0; padding-left: 16px; color: #334155; line-height: 1.45; }}
  .grade-badge {{ padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 11.5px; }}
  .grade-A {{ background: #dcfce7; color: #15803d; }}
  .grade-Bp {{ background: #ccfbf1; color: #0f766e; }}
  .grade-B {{ background: #dbeafe; color: #1d4ed8; }}
  .grade-C {{ background: #fef3c7; color: #b45309; }}
  .grade-D {{ background: #fee2e2; color: #b91c1c; }}
</style>
</head>
<body>
<header>
  <h1>OpenWriting Studio</h1>
  <div class="header-right">
    <span class="tag" data-i18n="headerTag">物理约束个性化中文手写合成 · Phase 4 RLHF · R1.5/R2 纸墨仿真</span>
    <div id="langToggle" class="lang-switch" role="group" aria-label="Language Switcher">
      <button type="button" class="lang-btn active" data-lang="zh" onclick="setLang('zh')">中文</button>
      <button type="button" class="lang-btn" data-lang="en" onclick="setLang('en')">EN</button>
    </div>
  </div>
</header>
<div class="layout">
  <div class="card">
    <div class="section-title" data-i18n="sec1">1. 笔迹录入（建议 20–50 字）</div>
    <label data-i18n="lblRefPhotos">日常手写照片（支持多张上传，留空则使用内置 24 字示例）</label>
    <div style="display:flex; gap:6px; align-items:center;">
      <input id="refFile" type="file" accept="image/*" multiple onchange="assessUploads()" style="flex:1;" />
      <button type="button" class="btn-secondary" onclick="assessUploads()" data-i18n="btnAssess">评估字迹</button>
    </div>
    <div style="margin-top:8px; padding:9px 10px; border:1px dashed var(--border); border-radius:7px; background:#fbfaf7;">
      <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
        <input id="profileName" type="text" placeholder="笔迹档案名（如：我的行楷）" style="flex:1; min-width:120px;" />
        <button type="button" class="btn-secondary" onclick="enrollProfileV2()" data-i18n="btnSaveProfile">记住笔迹 (.owprofile)</button>
      </div>
      <div style="display:flex; gap:6px; align-items:center; margin-top:6px;">
        <label style="margin:0; white-space:nowrap; font-size:11.5px;" data-i18n="lblLoadProfile">加载档案：</label>
        <input id="profileFile" type="file" accept=".owprofile" style="flex:1; font-size:11.5px;" />
      </div>
      <div id="profileStatus" class="field-hint" data-i18n="profileHint">支持纯数据 .owprofile v2（无 pickle），一次录入后可长期复用个人笔迹。</div>
    </div>
    <div id="sufficiencyCard" class="suff-card">
      <div class="suff-head">
        <span class="suff-title" data-i18n="suffTitle">字迹充分度与预期相似度</span>
        <span id="suffGrade" class="grade-badge" style="background:#e2e8f0;color:#475569;" data-i18n="suffPending">待上传</span>
      </div>
      <div id="suffBody" style="color:var(--muted); line-height:1.45;" data-i18n="suffIdleBody">
        上传 1 张或多张清晰手写照片后，将立即计算识别字数、96 运笔基元覆盖率、6 大类别进度条、预期相似度区间与补传建议。
      </div>
    </div>
    <div class="row2" style="margin-top:8px; align-items:center;">
      <label style="display:flex; gap:6px; align-items:center; margin:0; cursor:pointer;" data-i18n-title="ttaTooltip">
        <input id="enableAdapt" type="checkbox" /> <span data-i18n="lblEnableTta">开启笔迹临时微调（Latent TTA）</span>
      </label>
      <div>
        <label style="margin:0 0 2px;" data-i18n="lblTtaBudget">微调耗时上限（秒）</label>
        <input id="adaptBudget" type="number" min="0.5" max="30" step="0.5" value="15" />
      </div>
    </div>
    <div class="field-hint" data-i18n="ttaHint">
      提示：勾选后会在生成前花几秒针对你上传的照片精调笔迹特征，字迹更像本人但耗时稍长；不勾选则直接零样本秒出。
    </div>

    <div class="section-title" data-i18n="sec2">2. 文档内容与模板</div>
    <div class="row2">
      <div>
        <label data-i18n="lblTemplatePreset">模板预设</label>
        <select id="templateKind">
          <option value="full_lab_report" data-i18n="optTmplFull">大学物理实验报告（整页 200+ 字）</option>
          <option value="vertical_slice" data-i18n="optTmplSlice">精简物理实验单页</option>
          <option value="lined_essay" data-i18n="optTmplLined">横线作文纸 / 笔记本</option>
          <option value="grid_notebook" data-i18n="optTmplGrid">方格稿纸 / 作文纸</option>
          <option value="custom" data-i18n="optTmplCustom">上传自定义空白模板（PDF / PNG）</option>
        </select>
      </div>
      <div>
        <label data-i18n="lblTemplateUpload">上传空白模板 PDF / PNG（可选）</label>
        <input id="templateFile" type="file" accept=".pdf,image/*" onchange="if(this.files && this.files.length) document.getElementById('templateKind').value='custom';" />
      </div>
    </div>
    <label data-i18n="lblTitle">文档标题</label>
    <input id="title" type="text" />
    <label data-i18n="lblProse">手写正文（每行一段）</label>
    <textarea id="proseText" rows="5"></textarea>
    <label data-i18n="lblFormulas">独立数学公式（LaTeX）</label>
    <textarea id="formulasText" rows="2"></textarea>
    <label data-i18n="lblTableCsv">实验数据表格（CSV 格式）</label>
    <textarea id="tableCsv" rows="4"></textarea>
    <label data-i18n="lblPlotPoints">坐标散点图数据（x, y[, 误差]）</label>
    <textarea id="plotPoints" rows="4"></textarea>

    <div class="section-title" data-i18n="sec3">3. 生成模型、笔具材质与真人细节</div>
    <div class="row3">
      <div>
        <label data-i18n="lblRoute">生成路线</label>
        <select id="route">
          <option value="inkflow_v2" data-i18n="optRouteInkFlow">InkFlow v2 · Stage 3 弹性连续行（推荐 · 高仿个人笔迹）</option>
          <option value="motorhybrid" data-i18n="optRouteHybrid">MotorHybrid（笔画清秀）</option>
          <option value="motorflow" data-i18n="optRouteFlow">MotorFlow（轨迹生成）</option>
          <option value="motorfield" data-i18n="optRouteField">MotorField（基础底座）</option>
          <option value="motorcode" data-i18n="optRouteCode">MotorCode（程序轨迹）</option>
        </select>
      </div>
      <div>
        <label data-i18n="lblPenType">笔具类型</label>
        <select id="penType">
          <option value="gel" data-i18n="optPenGel">中性笔</option>
          <option value="ballpoint" data-i18n="optPenBallpoint">圆珠笔</option>
          <option value="fountain" data-i18n="optPenFountain">钢笔</option>
          <option value="pencil" data-i18n="optPenPencil">铅笔</option>
        </select>
      </div>
      <div>
        <label data-i18n="lblInkColor">墨水颜色</label>
        <input id="inkColor" type="color" value="#141928" style="height:33px; padding:2px;" />
      </div>
    </div>
    <div>
      <label data-i18n="lblInkflowMode">InkFlow v2 书写风格模式</label>
      <select id="inkflowMode">
        <option value="elastic" data-i18n="optInkflowElastic">自然连笔整行（Stage 3 弹性连笔 · 行气连贯）</option>
        <option value="neat" data-i18n="optInkflowNeat">工整行楷模式（Stage 2A 清晰字形 · 极近本人结构）</option>
      </select>
    </div>
    <div class="row3">
      <div>
        <label data-i18n="lblWobble">行基线微颤</label>
        <input id="wobble" type="number" min="0" max="1" step="0.05" value="0.25" />
      </div>
      <div>
        <label data-i18n="lblSqueeze">表格边界挤压</label>
        <input id="squeeze" type="number" min="0" max="1" step="0.05" value="0.20" />
      </div>
      <div>
        <label data-i18n="lblCrossOut">自然涂改概率</label>
        <input id="crossOut" type="number" min="0" max="0.5" step="0.05" value="0.0" />
      </div>
    </div>
    <div>
      <label style="display:flex; justify-content:space-between; align-items:center;">
        <span data-i18n="lblCasualness">手写随意度（越小越工整，越大越随性）</span>
        <span id="casualnessVal" style="font-variant-numeric:tabular-nums; color:var(--accent);">1.00</span>
      </label>
      <input id="casualness" type="range" min="0" max="1.8" step="0.05" value="1.0" style="width:100%;" oninput="document.getElementById('casualnessVal').textContent = parseFloat(this.value).toFixed(2)" />
    </div>
    <div class="row3">
      <div>
        <label data-i18n="lblOutputMode">输出模式</label>
        <select id="outputMode">
          <option value="print" data-i18n="optModePrint">高清打印版（PDF + PNG）</option>
          <option value="photo" data-i18n="optModePhoto">手机实拍风（PNG）</option>
        </select>
      </div>
      <div>
        <label data-i18n="lblDpi">分辨率（DPI）</label>
        <input id="dpi" type="number" min="72" max="600" step="10" value="150" />
      </div>
      <div>
        <label data-i18n="lblSeed">随机种子</label>
        <input id="seed" type="number" step="1" value="42" />
      </div>
    </div>
    <button id="runBtn" class="btn" onclick="runGenerate()" data-i18n="btnGenerate">生成手写文档</button>
  </div>

  <div class="card">
    <div class="preview-bar">
      <div id="statusPills"><span class="pill" data-i18n="statusReady">就绪</span></div>
      <div style="display:flex; gap:8px;">
        <a id="dlPng" class="btn-secondary" style="display:none;" download="openwriting_output.png" data-i18n="btnDlPng">下载 PNG</a>
        <a id="dlPdf" class="btn-secondary" style="display:none;" download="openwriting_output.pdf" data-i18n="btnDlPdf">下载 PDF</a>
      </div>
    </div>
    <div class="preview-frame" id="previewFrame">
      <span id="previewPlaceholder" style="color:#64748b; font-size:14px;" data-i18n="previewPlaceholder">点击左侧「生成手写文档」开始合成预览。</span>
    </div>
    <pre class="metrics" id="metricsBox" data-i18n="metricsWaiting">等待生成结果...</pre>
  </div>
</div>
<script>
const BOOTSTRAP = {presets_json};
const I18N = {{
  zh: {{
    pageTitle: 'OpenWriting Studio — 物理约束个性化手写合成',
    headerTag: '物理约束个性化中文手写合成 · Phase 4 RLHF · R1.5/R2 纸墨仿真',
    sec1: '1. 笔迹录入（建议 20–50 字）',
    lblRefPhotos: '日常手写照片（支持多张上传，留空则使用内置 24 字示例）',
    btnAssess: '评估字迹',
    btnSaveProfile: '记住笔迹 (.owprofile)',
    lblLoadProfile: '加载档案：',
    profileHint: '支持纯数据 .owprofile v2（无 pickle），一次录入后可长期复用个人笔迹。',
    suffTitle: '字迹充分度与预期相似度',
    suffPending: '待上传',
    suffAssessing: '评估中...',
    suffFailed: '评估失败',
    suffIdleBody: '上传 1 张或多张清晰手写照片后，将立即计算识别字数、96 运笔基元覆盖率、6 大类别进度条、预期相似度区间与补传建议。',
    suffGradePrefix: '评级 ',
    suffExpected: '预期相似度',
    suffWeak: '（偏弱）',
    suffChars: (c, l) => '识别 ' + c + ' 字 · ' + l + ' 行',
    suffPrims: p => '96基元 ' + p + '%',
    suffQual: q => '质量 ' + q + '/100',
    lblEnableTta: '开启笔迹临时微调（Latent TTA）',
    ttaTooltip: 'Test-Time Adaptation：生成前短暂微调个人笔迹特征向量，不改动模型主体参数',
    lblTtaBudget: '微调耗时上限（秒）',
    ttaHint: '提示：勾选后会在生成前花几秒针对你上传的照片精调笔迹特征，字迹更像本人但耗时稍长；不勾选则直接零样本秒出。',
    sec2: '2. 文档内容与模板',
    lblTemplatePreset: '模板预设',
    optTmplFull: '大学物理实验报告（整页 200+ 字）',
    optTmplSlice: '精简物理实验单页',
    optTmplLined: '横线作文纸 / 笔记本',
    optTmplGrid: '方格稿纸 / 作文纸',
    optTmplCustom: '上传自定义空白模板（PDF / PNG）',
    lblTemplateUpload: '上传空白模板 PDF / PNG（可选）',
    lblTitle: '文档标题',
    lblProse: '手写正文（每行一段）',
    lblFormulas: '独立数学公式（LaTeX）',
    lblTableCsv: '实验数据表格（CSV 格式）',
    lblPlotPoints: '坐标散点图数据（x, y[, 误差]）',
    sec3: '3. 生成模型、笔具材质与真人细节',
    lblRoute: '生成路线',
    optRouteInkFlow: 'InkFlow v2 · Stage 3 弹性连续行（推荐 · 高仿个人笔迹）',
    optRouteHybrid: 'MotorHybrid（笔画清秀）',
    optRouteFlow: 'MotorFlow（推荐 · 最像本人）',
    optRouteField: 'MotorField（基础底座）',
    optRouteCode: 'MotorCode（程序轨迹）',
    lblInkflowMode: 'InkFlow v2 书写风格模式',
    optInkflowElastic: '自然连笔整行（Stage 3 弹性连笔 · 行气连贯）',
    optInkflowNeat: '工整行楷模式（Stage 2A 清晰字形 · 极近本人结构）',
    lblPenType: '笔具类型',
    optPenGel: '中性笔',
    optPenBallpoint: '圆珠笔',
    optPenFountain: '钢笔',
    optPenPencil: '铅笔',
    lblInkColor: '墨水颜色',
    lblWobble: '行基线微颤',
    lblSqueeze: '表格边界挤压',
    lblCrossOut: '自然涂改概率',
    lblCasualness: '手写随意度（越小越工整，越大越随性）',
    lblOutputMode: '输出模式',
    optModePrint: '高清打印版（PDF + PNG）',
    optModePhoto: '手机实拍风（PNG）',
    lblDpi: '分辨率（DPI）',
    lblSeed: '随机种子',
    btnGenerate: '生成手写文档',
    btnDlPng: '下载 PNG',
    btnDlPdf: '下载 PDF',
    statusReady: '就绪',
    statusRunning: '正在合成中...',
    statusError: '生成失败',
    contractPass: '物理与版面校验：9/9 通过',
    contractFail: '物理与版面校验：未通过',
    previewPlaceholder: '点击左侧「生成手写文档」开始合成预览。',
    metricsWaiting: '等待生成结果...',
    catMap: {{
      '横竖基础': '横竖基础',
      '撇捺舒展': '撇捺舒展',
      '折钩转角': '折钩转角',
      '复杂左右偏旁': '复杂左右偏旁',
      '上下包围结构': '上下包围结构',
      '数字标点与连笔': '数字标点与连笔',
    }},
  }},
  en: {{
    pageTitle: 'OpenWriting Studio — Physics-Grounded Handwriting Synthesis',
    headerTag: 'Frozen Contract v1.0 · Phase 4 RLHF · R1.5/R2 Ink & Paper Physics',
    sec1: '1. Writer Enrollment (20–50 chars)',
    lblRefPhotos: 'Casual Handwriting Photo(s) (multi-upload supported; leave empty for 24-char sample)',
    btnAssess: 'Assess Photos',
    btnSaveProfile: 'Remember Style (.owprofile)',
    lblLoadProfile: 'Load Profile:',
    profileHint: 'Pure-data .owprofile v2 (zero pickle). Enroll once and reuse across sessions.',
    suffTitle: 'Upload Sufficiency & Expected Similarity',
    suffPending: 'Pending',
    suffAssessing: 'Assessing...',
    suffFailed: 'Failed',
    suffIdleBody: 'Upload 1 or more clear handwriting photos to inspect detected char count, 96-primitive coverage, 6 stroke-family bars, expected similarity range, and suggestions.',
    suffGradePrefix: 'Grade ',
    suffExpected: 'Expected Similarity',
    suffWeak: ' (Weak)',
    suffChars: (c, l) => c + ' chars · ' + l + ' lines',
    suffPrims: p => '96-Prim ' + p + '%',
    suffQual: q => 'Quality ' + q + '/100',
    lblEnableTta: 'Enable Latent TTA',
    ttaTooltip: 'Test-Time Adaptation: briefly optimizes your personal style latent before generation without modifying model weights',
    lblTtaBudget: 'TTA Budget (s)',
    ttaHint: 'Tip: Refines your style latent on the uploaded photo before synthesis for closer likeness (adds a few seconds); leave unchecked for instant zero-shot synthesis.',
    sec2: '2. Document & Template',
    lblTemplatePreset: 'Template Preset',
    optTmplFull: 'Full University Physics Lab (200+ chars)',
    optTmplSlice: 'Compact Vertical Slice (Single Lab Page)',
    optTmplLined: 'Lined Essay / Notebook',
    optTmplGrid: 'Grid Manuscript Paper',
    optTmplCustom: 'Custom Uploaded PDF / PNG Template',
    lblTemplateUpload: 'Upload Blank PDF / PNG (optional)',
    lblTitle: 'Title',
    lblProse: 'Chinese Lab Prose (1 paragraph per line)',
    lblFormulas: 'Display LaTeX Formula(s)',
    lblTableCsv: 'Measurement Table (CSV)',
    lblPlotPoints: 'Scientific Plot Points (x, y[, y_err])',
    sec3: '3. Generator, Pen Material & Imperfections',
    lblRoute: 'Route',
    optRouteInkFlow: 'InkFlow v2 (Rec · Personal Style + Continuous Lines)',
    optRouteHybrid: 'MotorHybrid (Clean Strokes)',
    optRouteFlow: 'MotorFlow (Rec · Closest Writer Match)',
    optRouteField: 'MotorField (Base Backbone)',
    optRouteCode: 'MotorCode (Programmatic Trajectory)',
    lblInkflowMode: 'InkFlow v2 Writing Mode',
    optInkflowElastic: 'Natural Cursive Lines (Stage 3 Elastic Flow)',
    optInkflowNeat: 'Neat Semi-Regular (Stage 2A Crisp Glyphs)',
    lblPenType: 'Pen Type',
    optPenGel: 'Gel',
    optPenBallpoint: 'Ballpoint',
    optPenFountain: 'Fountain',
    optPenPencil: 'Pencil',
    lblInkColor: 'Ink Color',
    lblWobble: 'Baseline Wobble',
    lblSqueeze: 'Cell Squeeze',
    lblCrossOut: 'Cross-out Prob',
    lblCasualness: 'Human Casualness (0 = Neat, 1.8 = Expressive)',
    lblOutputMode: 'Output Mode',
    optModePrint: 'Print (PDF + PNG)',
    optModePhoto: 'Photo (Camera PNG)',
    lblDpi: 'DPI',
    lblSeed: 'Seed',
    btnGenerate: 'Synthesize Handwritten Document',
    btnDlPng: 'Download PNG',
    btnDlPdf: 'Download PDF',
    statusReady: 'Ready',
    statusRunning: 'Running...',
    statusError: 'Error',
    contractPass: 'Contract v1.0: 9/9 PASS',
    contractFail: 'Contract v1.0: FAIL',
    previewPlaceholder: 'Click "Synthesize Handwritten Document" to render.',
    metricsWaiting: 'Waiting for generation...',
    catMap: {{
      '横竖基础': 'Basic H/V Strokes',
      '撇捺舒展': 'Slanted & Sweeps',
      '折钩转角': 'Corners & Hooks',
      '复杂左右偏旁': 'Complex Radicals',
      '上下包围结构': 'Top-Bottom & Enclosures',
      '数字标点与连笔': 'Digits, Punct & Cursive',
    }},
  }},
}};

let currentLang = 'zh';
let lastSufficiencyReport = null;
let lastStatusState = {{ mode: 'ready' }};
let hasGeneratedMetrics = false;

function t(key) {{
  const dict = I18N[currentLang] || I18N.zh;
  return dict[key] !== undefined ? dict[key] : (I18N.zh[key] || key);
}}

function renderStatusPills() {{
  const box = document.getElementById('statusPills');
  if (!box) return;
  if (lastStatusState.mode === 'ready') {{
    box.innerHTML = '<span class="pill">' + escapeHtml(t('statusReady')) + '</span>';
  }} else if (lastStatusState.mode === 'running') {{
    box.innerHTML = '<span class="pill">' + escapeHtml(t('statusRunning')) + '</span>';
  }} else if (lastStatusState.mode === 'error') {{
    box.innerHTML = '<span class="pill fail">' + escapeHtml(t('statusError')) + '</span>';
  }} else if (lastStatusState.mode === 'done') {{
    const ok = !!lastStatusState.ok;
    const pills = [
      '<span class="pill ' + (ok ? 'ok' : 'fail') + '">' + escapeHtml(ok ? t('contractPass') : t('contractFail')) + '</span>',
      '<span class="pill">' + escapeHtml(lastStatusState.route) + ' · ' + escapeHtml(lastStatusState.penType) + '</span>',
      '<span class="pill">' + escapeHtml(lastStatusState.elapsedMs) + ' ms</span>',
    ];
    box.innerHTML = pills.join(' ');
  }}
}}

function setLang(lang) {{
  currentLang = (lang === 'en') ? 'en' : 'zh';
  try {{ localStorage.setItem('ow_studio_lang', currentLang); }} catch (_) {{}}
  document.documentElement.lang = currentLang === 'en' ? 'en' : 'zh-CN';
  document.title = t('pageTitle');
  document.querySelectorAll('#langToggle .lang-btn').forEach(btn => {{
    btn.classList.toggle('active', btn.getAttribute('data-lang') === currentLang);
  }});
  document.querySelectorAll('[data-i18n]').forEach(el => {{
    const key = el.getAttribute('data-i18n');
    if (el.id === 'suffGrade' && lastSufficiencyReport) return;
    if (el.id === 'suffBody' && lastSufficiencyReport) return;
    if (el.id === 'metricsBox' && hasGeneratedMetrics) return;
    const val = t(key);
    if (typeof val === 'string') el.textContent = val;
  }});
  document.querySelectorAll('[data-i18n-title]').forEach(el => {{
    const key = el.getAttribute('data-i18n-title');
    const val = t(key);
    if (typeof val === 'string') el.title = val;
  }});
  if (lastSufficiencyReport) {{
    renderSufficiencyCard(lastSufficiencyReport);
  }}
  renderStatusPills();
}}

(function init() {{
  const d = BOOTSTRAP.defaults;
  document.getElementById('templateKind').value = d.template_kind;
  document.getElementById('title').value = d.title;
  document.getElementById('proseText').value = d.prose_text;
  document.getElementById('formulasText').value = d.formulas_text;
  document.getElementById('tableCsv').value = d.table_csv;
  document.getElementById('plotPoints').value = d.plot_points_text;
  document.getElementById('route').value = d.route;
  document.getElementById('inkflowMode').value = d.inkflow_mode || 'elastic';
  document.getElementById('penType').value = d.pen_type;
  document.getElementById('inkColor').value = d.ink_color;
  document.getElementById('casualness').value = d.casualness;
  document.getElementById('casualnessVal').textContent = Number(d.casualness).toFixed(2);
  let savedLang = 'zh';
  try {{
    const stored = localStorage.getItem('ow_studio_lang');
    if (stored === 'en' || stored === 'zh') savedLang = stored;
  }} catch (_) {{}}
  setLang(savedLang);
}})();

function fileToBase64(file) {{
  return new Promise((resolve, reject) => {{
    if (!file) return resolve(null);
    const reader = new FileReader();
    reader.onload = () => {{
      const s = String(reader.result || '');
      resolve(s.includes(',') ? s.split(',')[1] : s);
    }};
    reader.onerror = reject;
    reader.readAsDataURL(file);
  }});
}}

function escapeHtml(s) {{
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}}

function renderSufficiencyCard(rep) {{
  if (!rep) return;
  lastSufficiencyReport = rep;
  const grade = String(rep.confidence_grade || 'D');
  const gradeClass = grade === 'B+' ? 'grade-Bp' : ('grade-' + grade);
  const badge = document.getElementById('suffGrade');
  badge.className = 'grade-badge ' + gradeClass;
  badge.style = '';
  badge.textContent = t('suffGradePrefix') + grade;

  const lo = Number(rep.expected_similarity_low_pct || 0).toFixed(1);
  const hi = Number(rep.expected_similarity_high_pct || 0).toFixed(1);
  const cats = rep.category_coverage || {{}};
  const missing = new Set(rep.missing_categories || []);
  const catMap = t('catMap') || {{}};
  let bars = '';
  for (const [k, v] of Object.entries(cats)) {{
    const pct = Math.max(0, Math.min(100, Number(v) * 100));
    const weak = missing.has(k) || pct < 65;
    const col = weak ? '#d97706' : '#1d4ed8';
    const tcol = weak ? '#b45309' : '#171c26';
    const displayCat = catMap[k] || k;
    bars += '<div class="cov-row">'
      + '<div class="cov-meta" style="color:' + tcol + ';"><span>' + escapeHtml(displayCat) + (weak ? escapeHtml(t('suffWeak')) : '') + '</span><b>' + pct.toFixed(0) + '%</b></div>'
      + '<div class="cov-track"><div class="cov-fill" style="width:' + pct.toFixed(1) + '%;background:' + col + ';"></div></div>'
      + '</div>';
  }}
  const recs = (rep.recommendations_zh || []).map(r => '<li>' + escapeHtml(r) + '</li>').join('');
  document.getElementById('suffBody').innerHTML =
    '<div class="suff-sim">' + lo + '% – ' + hi + '% <span style="font-size:11.5px;font-weight:500;color:#5a6475;">' + escapeHtml(t('suffExpected')) + '</span></div>'
    + '<div class="suff-stats">'
    + '<span class="suff-chip">' + escapeHtml(t('suffChars')(rep.n_valid_chars || 0, rep.n_lines || 0)) + '</span>'
    + '<span class="suff-chip">' + escapeHtml(t('suffPrims')(Number(rep.primitive_coverage_pct || 0).toFixed(1))) + '</span>'
    + '<span class="suff-chip">' + escapeHtml(t('suffQual')(Number(rep.image_quality_score || 0).toFixed(0))) + '</span>'
    + '<span class="suff-chip">ΔH ' + Number(rep.entropy_reduction_bits || 0).toFixed(2) + ' bits</span>'
    + '</div>'
    + bars
    + '<ul class="suff-recs">' + recs + '</ul>';
}}

async function assessUploads() {{
  const refInput = document.getElementById('refFile');
  const files = refInput && refInput.files ? Array.from(refInput.files) : [];
  if (!files.length) return;
  const badge = document.getElementById('suffGrade');
  badge.className = 'grade-badge';
  badge.textContent = t('suffAssessing');
  try {{
    const imagesB64 = await Promise.all(files.map(f => fileToBase64(f)));
    const resp = await fetch('/api/assess', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        images_base64: imagesB64,
        seed: parseInt(document.getElementById('seed').value || '42', 10),
      }}),
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
    renderSufficiencyCard(data);
  }} catch (err) {{
    badge.className = 'grade-badge grade-D';
    badge.textContent = t('suffFailed');
    document.getElementById('suffBody').textContent = String(err);
  }}
}}

async function enrollProfileV2() {{
  const refInput = document.getElementById('refFile');
  const statusEl = document.getElementById('profileStatus');
  const files = refInput && refInput.files ? Array.from(refInput.files) : [];
  if (!files.length) {{
    statusEl.textContent = currentLang === 'en' ? 'Please upload handwriting photo(s) first.' : '请先上传手写照片，再点击「记住笔迹」。';
    return;
  }}
  statusEl.textContent = currentLang === 'en' ? 'Encoding .owprofile v2...' : '正在提取个人笔迹并生成 .owprofile v2...';
  try {{
    const imagesB64 = await Promise.all(files.map(f => fileToBase64(f)));
    const displayName = (document.getElementById('profileName').value || '').trim() || 'My Handwriting';
    const enableAdapt = !!document.getElementById('enableAdapt').checked;
    const adaptBudget = parseFloat(document.getElementById('adaptBudget').value || '20');
    const inkflowMode = (document.getElementById('inkflowMode') || {{ value: 'elastic' }}).value;
    const resp = await fetch('/api/profile/enroll', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        images_base64: imagesB64,
        display_name: displayName,
        enable_adapt: enableAdapt,
        adapt_budget_seconds: adaptBudget,
        inkflow_mode: inkflowMode,
      }}),
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));
    const a = document.createElement('a');
    a.href = 'data:application/octet-stream;base64,' + data.profile_base64;
    a.download = (data.info.profile_id || 'my_handwriting') + '.owprofile';
    document.body.appendChild(a);
    a.click();
    a.remove();
    statusEl.textContent = (currentLang === 'en' ? 'Saved profile: ' : '已保存纯数据档案：')
      + data.info.profile_id + ' (' + data.info.num_patches + ' patches, OCR=' + data.info.num_ocr_matched + ')';
  }} catch (err) {{
    statusEl.textContent = String(err);
  }}
}}

async function runGenerate() {{
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  lastStatusState = {{ mode: 'running' }};
  renderStatusPills();
  try {{
    const refInput = document.getElementById('refFile');
    const tmplInput = document.getElementById('templateFile');
    const profInput = document.getElementById('profileFile');
    const refFiles = refInput && refInput.files ? Array.from(refInput.files) : [];
    const refImagesB64 = refFiles.length ? await Promise.all(refFiles.map(f => fileToBase64(f))) : null;
    const refB64 = refImagesB64 && refImagesB64.length ? refImagesB64[0] : null;
    const tmplB64 = await fileToBase64(tmplInput.files[0]);
    const profB64 = profInput && profInput.files && profInput.files[0] ? await fileToBase64(profInput.files[0]) : null;
    const payload = {{
      template_kind: document.getElementById('templateKind').value,
      title: document.getElementById('title').value,
      prose_text: document.getElementById('proseText').value,
      formulas_text: document.getElementById('formulasText').value,
      table_csv: document.getElementById('tableCsv').value,
      plot_points_text: document.getElementById('plotPoints').value,
      template_base64: tmplB64,
      template_filename: tmplInput.files[0] ? tmplInput.files[0].name : null,
      reference_base64: refB64,
      reference_images_base64: refImagesB64,
      profile_base64: profB64,
      profile_name: (document.getElementById('profileName').value || '').trim() || null,
      route: document.getElementById('route').value,
      inkflow_mode: document.getElementById('inkflowMode').value,
      pen_type: document.getElementById('penType').value,
      ink_color: document.getElementById('inkColor').value,
      baseline_wobble: parseFloat(document.getElementById('wobble').value),
      cell_squeeze: parseFloat(document.getElementById('squeeze').value),
      cross_out_prob: parseFloat(document.getElementById('crossOut').value),
      casualness: parseFloat(document.getElementById('casualness').value),
      enable_adapt: document.getElementById('enableAdapt').checked,
      adapt_budget_seconds: parseFloat(document.getElementById('adaptBudget').value),
      output_mode: document.getElementById('outputMode').value,
      dpi: parseInt(document.getElementById('dpi').value, 10),
      seed: parseInt(document.getElementById('seed').value, 10),
    }};
    const resp = await fetch('/api/generate', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify(payload),
    }});
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || ('HTTP ' + resp.status));

    const pngUrl = 'data:image/png;base64,' + data.png_base64;
    document.getElementById('previewFrame').innerHTML = '<img src="' + pngUrl + '" alt="Synthesized Document" />';
    const dlPng = document.getElementById('dlPng');
    dlPng.href = pngUrl;
    dlPng.style.display = 'inline-block';

    const dlPdf = document.getElementById('dlPdf');
    if (data.pdf_base64) {{
      dlPdf.href = 'data:application/pdf;base64,' + data.pdf_base64;
      dlPdf.style.display = 'inline-block';
    }} else {{
      dlPdf.style.display = 'none';
    }}

    const ok = data.validation && data.validation.passed;
    lastStatusState = {{
      mode: 'done',
      ok: ok,
      route: data.metadata.route,
      penType: data.metadata.pen_type,
      elapsedMs: data.metadata.elapsed_ms,
    }};
    renderStatusPills();
    if (data.metadata && data.metadata.upload_sufficiency) {{
      renderSufficiencyCard(data.metadata.upload_sufficiency);
    }}
    hasGeneratedMetrics = true;
    document.getElementById('metricsBox').textContent = JSON.stringify({{
      metadata: data.metadata,
      validation_metrics: data.validation.metrics,
    }}, null, 2);
  }} catch (err) {{
    lastStatusState = {{ mode: 'error' }};
    renderStatusPills();
    hasGeneratedMetrics = true;
    document.getElementById('metricsBox').textContent = String(err);
  }} finally {{
    btn.disabled = false;
  }}
}}
</script>
</body>
</html>"""


def _parse_json_request(body: dict[str, Any]) -> GenerationRequest:
    ref_b64 = body.get("reference_base64")
    ref_list_raw = body.get("reference_images_base64") or body.get("images_base64")
    ref_images_bytes: list[bytes] | None = None
    if isinstance(ref_list_raw, list):
        decoded = [base64.b64decode(item) for item in ref_list_raw if item]
        if decoded:
            ref_images_bytes = decoded
    tmpl_b64 = body.get("template_base64")
    prof_b64 = body.get("profile_base64")
    return GenerationRequest(
        template_kind=str(body.get("template_kind", "full_lab_report")),
        title=body.get("title"),
        prose_text=body.get("prose_text"),
        formulas_text=body.get("formulas_text"),
        table_csv=body.get("table_csv"),
        plot_points_text=body.get("plot_points_text"),
        template_bytes=base64.b64decode(tmpl_b64) if tmpl_b64 else None,
        template_filename=body.get("template_filename"),
        reference_image_bytes=base64.b64decode(ref_b64) if ref_b64 else None,
        reference_images_bytes=ref_images_bytes,
        profile_bytes=base64.b64decode(prof_b64) if prof_b64 else None,
        profile_name=body.get("profile_name"),
        route=str(body.get("route", "motorfield")),
        inkflow_mode=str(body.get("inkflow_mode", "elastic")),
        pen_type=str(body.get("pen_type", "gel")),
        ink_color=str(body.get("ink_color", "#141928")),
        baseline_wobble=float(body.get("baseline_wobble", 0.25)),
        cell_squeeze=float(body.get("cell_squeeze", 0.20)),
        cross_out_prob=float(body.get("cross_out_prob", 0.0)),
        casualness=float(body.get("casualness", 1.0)),
        enable_adapt=bool(body.get("enable_adapt", False)),
        adapt_budget_seconds=float(body.get("adapt_budget_seconds", 15.0)),
        ode_steps=int(body.get("ode_steps", 16)),
        residual_scale=float(body.get("residual_scale", 1.0)),
        cfg_scale=float(body["cfg_scale"]) if body.get("cfg_scale") is not None else None,
        content_cfg_scale=float(body["content_cfg_scale"]) if body.get("content_cfg_scale") is not None else None,
        output_mode=str(body.get("output_mode", "print")),
        dpi=int(body.get("dpi", 150)),
        seed=int(body.get("seed", 42)),
    )


def create_http_server(
    service: OpenWritingService,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer bound to (host, port) serving OpenWriting Studio."""
    default_route = "inkflow_v2" if service.registry.find_checkpoint("inkflow_v2") is not None else "motorfield"
    html_bytes = build_studio_html(default_route=default_route).encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # Keep logs clean and silent in tests/CLI

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if self.path == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "preset": service.default_preset,
                        "device": service.device,
                        "checkpoints": service.checkpoint_status(),
                    },
                )
                return

            if self.path == "/api/presets":
                self._send_json(HTTPStatus.OK, _default_ui_payload(default_route=default_route))
                return

            if self.path == "/api/sample-reference":
                arr = build_sample_reference_photo(seed=42)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                raw = buf.getvalue()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path not in ("/api/generate", "/api/assess", "/api/profile/enroll"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    raise ValueError(f"Invalid Content-Length: {length}")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))

                if self.path == "/api/profile/enroll":
                    imgs_raw = body.get("images_base64") or body.get("reference_images_base64")
                    photo_bytes: list[bytes] = []
                    if isinstance(imgs_raw, list):
                        photo_bytes = [base64.b64decode(x) for x in imgs_raw if x]
                    else:
                        single = body.get("reference_base64") or body.get("image_base64")
                        if single:
                            photo_bytes = [base64.b64decode(single)]
                    if not photo_bytes:
                        raise ValueError("POST /api/profile/enroll requires 'images_base64' or 'reference_base64'.")
                    prof_raw, prof_info = service.enroll_profile_v2(
                        photo_bytes,
                        display_name=str(body.get("display_name") or "My Handwriting"),
                        profile_id=body.get("profile_id"),
                        use_ocr=bool(body.get("use_ocr", True)),
                        inkflow_mode=str(body.get("inkflow_mode", "elastic")),
                        enable_adapt=bool(body.get("enable_adapt", False)),
                        adapt_budget_seconds=float(body.get("adapt_budget_seconds", 20.0)),
                        seed=int(body.get("seed", 42)),
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "profile_base64": base64.b64encode(prof_raw).decode("ascii"),
                            "info": prof_info,
                        },
                    )
                    return

                if self.path == "/api/assess":
                    imgs_raw = body.get("images_base64") or body.get("reference_images_base64")
                    photo_bytes: list[bytes] = []
                    if isinstance(imgs_raw, list):
                        photo_bytes = [base64.b64decode(x) for x in imgs_raw if x]
                    else:
                        single = body.get("reference_base64") or body.get("image_base64")
                        if single:
                            photo_bytes = [base64.b64decode(single)]
                    if not photo_bytes:
                        raise ValueError(
                            "POST /api/assess requires 'images_base64' (list) or 'reference_base64' (string)."
                        )
                    seed = int(body.get("seed", 42))
                    report = service.assess_reference_photos(photo_bytes, seed=seed)
                    self._send_json(HTTPStatus.OK, report)
                    return

                req = _parse_json_request(body)
                res = service.generate(req)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "png_base64": base64.b64encode(res.png_bytes).decode("ascii"),
                        "pdf_base64": (
                            base64.b64encode(res.pdf_bytes).decode("ascii")
                            if res.pdf_bytes is not None
                            else None
                        ),
                        "validation": res.validation,
                        "metadata": res.metadata,
                    },
                )
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

    return ThreadingHTTPServer((host, int(port)), StudioHandler)


def launch_gradio_if_available(
    service: OpenWritingService,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> bool:
    """Launch an optional Gradio interface when gradio is installed; returns False if unavailable."""
    try:
        import gradio as gr
    except Exception:
        return False

    default_route = "inkflow_v2" if service.registry.find_checkpoint("inkflow_v2") is not None else "motorfield"
    defaults = _default_ui_payload(default_route=default_route)["defaults"]

    def _normalize_filepaths(files: Any) -> list[str]:
        if not files:
            return []
        if isinstance(files, (list, tuple)):
            return [str(f) for f in files if f]
        return [str(files)]

    def _assess_gradio(ref_files: Any, seed: int) -> tuple[str, str]:
        paths = _normalize_filepaths(ref_files)
        if not paths:
            return render_sufficiency_card_html(None), "{}"
        report = service.assess_reference_photos(paths, seed=int(seed))
        return (
            render_sufficiency_card_html(report),
            json.dumps(report, ensure_ascii=False, indent=2),
        )

    def _run_gradio(
        ref_files: Any,
        template_kind: str,
        template_path: str | None,
        title: str,
        prose_text: str,
        formulas_text: str,
        table_csv: str,
        plot_points_text: str,
        route: str,
        pen_type: str,
        ink_color: str,
        baseline_wobble: float,
        cell_squeeze: float,
        cross_out_prob: float,
        casualness: float,
        enable_adapt: bool,
        adapt_budget: float,
        output_mode: str,
        dpi: int,
        seed: int,
    ) -> tuple[Image.Image, str, str]:
        ref_paths = _normalize_filepaths(ref_files)
        ref_bytes_list = [open(p, "rb").read() for p in ref_paths] if ref_paths else None
        req = GenerationRequest(
            template_kind="custom" if template_path else template_kind,
            title=title,
            prose_text=prose_text,
            formulas_text=formulas_text,
            table_csv=table_csv,
            plot_points_text=plot_points_text,
            template_bytes=open(template_path, "rb").read() if template_path else None,
            template_filename=template_path,
            reference_image_bytes=ref_bytes_list[0] if ref_bytes_list else None,
            reference_images_bytes=ref_bytes_list,
            route=route,
            pen_type=pen_type,
            ink_color=ink_color,
            baseline_wobble=float(baseline_wobble),
            cell_squeeze=float(cell_squeeze),
            cross_out_prob=float(cross_out_prob),
            casualness=float(casualness),
            enable_adapt=bool(enable_adapt),
            adapt_budget_seconds=float(adapt_budget),
            output_mode=output_mode,
            dpi=int(dpi),
            seed=int(seed),
        )
        res = service.generate(req)
        img = Image.open(io.BytesIO(res.png_bytes)).convert("RGB")
        suff_html = render_sufficiency_card_html(res.metadata.get("upload_sufficiency"))
        summary = json.dumps(
            {"metadata": res.metadata, "validation_passed": res.validation["passed"], "metrics": res.validation["metrics"]},
            ensure_ascii=False,
            indent=2,
        )
        return img, suff_html, summary

    with gr.Blocks(title="OpenWriting Studio") as demo:
        gr.Markdown("# OpenWriting Studio\n物理约束个性化中文手写合成 · 实时字迹充分度与预期相似度评估")
        with gr.Row():
            with gr.Column(scale=1):
                ref_files = gr.File(
                    label="1. Reference Handwriting Photo(s) (支持多张上传)",
                    file_count="multiple",
                    type="filepath",
                )
                suff_card = gr.HTML(value=render_sufficiency_card_html(None), label="字迹充分度与预期相似度")
                suff_json = gr.Code(language="json", label="Upload Sufficiency JSON", visible=False)
                template_kind = gr.Dropdown(
                    list(VALID_TEMPLATES),
                    value=defaults["template_kind"],
                    label="2. Built-in Template Preset (or upload custom PDF/PNG below)",
                )
                template_file = gr.File(label="Custom PDF / PNG Template (optional)", type="filepath")
                title_in = gr.Textbox(value=defaults["title"], label="Title")
                prose_in = gr.Textbox(value=defaults["prose_text"], lines=5, label="Chinese Prose")
                formulas_in = gr.Textbox(value=defaults["formulas_text"], lines=2, label="LaTeX Formulas")
                table_in = gr.Textbox(value=defaults["table_csv"], lines=4, label="Table CSV")
                plot_in = gr.Textbox(value=defaults["plot_points_text"], lines=4, label="Plot Points (x,y[,err])")
                route_in = gr.Dropdown(list(VALID_ROUTES), value=defaults["route"], label="Generative Route")
                pen_in = gr.Dropdown(list(VALID_PENS), value=defaults["pen_type"], label="Pen Type")
                ink_in = gr.ColorPicker(value=defaults["ink_color"], label="Ink Color")
                wobble_in = gr.Slider(0.0, 1.0, value=0.25, label="Baseline Wobble")
                squeeze_in = gr.Slider(0.0, 1.0, value=0.20, label="Cell Squeeze")
                cross_in = gr.Slider(0.0, 0.5, value=0.0, label="Cross-out Probability")
                cas_in = gr.Slider(0.0, 1.8, value=1.0, step=0.05, label="Human Casualness")
                adapt_in = gr.Checkbox(value=False, label="Enable 15s Latent TTA")
                budget_in = gr.Number(value=15.0, label="Adaptation Budget (s)")
                mode_in = gr.Dropdown(list(VALID_MODES), value="print", label="Output Mode")
                dpi_in = gr.Slider(72, 300, value=150, step=10, label="DPI")
                seed_in = gr.Number(value=42, precision=0, label="Seed")
                run_btn = gr.Button("Synthesize Handwritten Document", variant="primary")
            with gr.Column(scale=1):
                out_img = gr.Image(label="Synthesized Output")
                out_report = gr.Code(language="json", label="Report")

        ref_files.change(fn=_assess_gradio, inputs=[ref_files, seed_in], outputs=[suff_card, suff_json])
        run_btn.click(
            fn=_run_gradio,
            inputs=[
                ref_files,
                template_kind,
                template_file,
                title_in,
                prose_in,
                formulas_in,
                table_in,
                plot_in,
                route_in,
                pen_in,
                ink_in,
                wobble_in,
                squeeze_in,
                cross_in,
                cas_in,
                adapt_in,
                budget_in,
                mode_in,
                dpi_in,
                seed_in,
            ],
            outputs=[out_img, suff_card, out_report],
        )
    demo.launch(server_name=host, server_port=int(port), share=share)
    return True


def serve_web_app(
    service: OpenWritingService,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    backend: str = "auto",
    share: bool = False,
) -> None:
    """Serve OpenWriting Studio using Gradio (when available & requested) or stdlib HTML5 server."""
    if backend in ("auto", "gradio"):
        launched = launch_gradio_if_available(service, host=host, port=port, share=share)
        if launched:
            return
        if backend == "gradio":
            raise RuntimeError("Gradio backend requested, but gradio is not installed.")

    server = create_http_server(service, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"[OpenWriting Studio] Serving HTML5 UI at http://{host}:{actual_port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
