"""Zero-bloat HTML5 Studio Web UI (stdlib ThreadingHTTPServer) with optional Gradio launcher."""

from __future__ import annotations

import base64
import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from PIL import Image

from openwriting.app.engine import (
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


def _default_ui_payload() -> dict[str, Any]:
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
            "route": "motorfield",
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


def build_studio_html() -> str:
    """Return a clean, zero-CDN interactive HTML5 Studio SPA."""
    presets_json = json.dumps(_default_ui_payload(), ensure_ascii=False)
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
    display: flex; justify-content: space-between; align-items: center;
  }}
  header h1 {{ margin: 0; font-size: 18px; letter-spacing: 0.3px; }}
  header .tag {{ font-size: 12px; color: #93c5fd; }}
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
</style>
</head>
<body>
<header>
  <h1>OpenWriting Studio</h1>
  <span class="tag">Frozen Contract v1.0 · MotorField / MotorHybrid / MotorFlow / MotorCode · R1/R2 Physics</span>
</header>
<div class="layout">
  <div class="card">
    <div class="section-title">1. Writer Enrollment (20–50 chars)</div>
    <label>Casual Handwriting Photo (optional — uses built-in 24-char sample if blank)</label>
    <input id="refFile" type="file" accept="image/*" />
    <div class="row2" style="margin-top:6px; align-items:center;">
      <label style="display:flex; gap:6px; align-items:center; margin:0;">
        <input id="enableAdapt" type="checkbox" /> Enable 15s Latent TTA
      </label>
      <div>
        <label style="margin:0 0 2px;">TTA Budget (s)</label>
        <input id="adaptBudget" type="number" min="0.5" max="30" step="0.5" value="15" />
      </div>
    </div>

    <div class="section-title">2. Document & Template</div>
    <div class="row2">
      <div>
        <label>Template Preset</label>
        <select id="templateKind">
          <option value="full_lab_report">Full University Physics Lab (200+ chars)</option>
          <option value="vertical_slice">Compact Vertical Slice</option>
          <option value="custom">Custom Uploaded PDF / PNG</option>
        </select>
      </div>
      <div>
        <label>Upload Blank PDF / PNG (optional)</label>
        <input id="templateFile" type="file" accept=".pdf,image/*" />
      </div>
    </div>
    <label>Title</label>
    <input id="title" type="text" />
    <label>Chinese Lab Prose (1 paragraph per line)</label>
    <textarea id="proseText" rows="5"></textarea>
    <label>Display LaTeX Formula(s)</label>
    <textarea id="formulasText" rows="2"></textarea>
    <label>Measurement Table (CSV)</label>
    <textarea id="tableCsv" rows="4"></textarea>
    <label>Scientific Plot Points (x, y[, y_err])</label>
    <textarea id="plotPoints" rows="4"></textarea>

    <div class="section-title">3. Generator, Pen Material & Imperfections</div>
    <div class="row3">
      <div>
        <label>Route</label>
        <select id="route">
          <option value="motorfield">MotorField (Route C)</option>
          <option value="motorhybrid">MotorHybrid (Route C+A)</option>
          <option value="motorflow">MotorFlow (Route A)</option>
          <option value="motorcode">MotorCode (Route B)</option>
        </select>
      </div>
      <div>
        <label>Pen Type</label>
        <select id="penType">
          <option value="gel">Gel</option>
          <option value="ballpoint">Ballpoint</option>
          <option value="fountain">Fountain</option>
          <option value="pencil">Pencil</option>
        </select>
      </div>
      <div>
        <label>Ink Color</label>
        <input id="inkColor" type="color" value="#141928" style="height:33px; padding:2px;" />
      </div>
    </div>
    <div class="row3">
      <div>
        <label>Baseline Wobble</label>
        <input id="wobble" type="number" min="0" max="1" step="0.05" value="0.25" />
      </div>
      <div>
        <label>Cell Squeeze</label>
        <input id="squeeze" type="number" min="0" max="1" step="0.05" value="0.20" />
      </div>
      <div>
        <label>Cross-out Prob</label>
        <input id="crossOut" type="number" min="0" max="0.5" step="0.05" value="0.0" />
      </div>
    </div>
    <div>
      <label style="display:flex; justify-content:space-between; align-items:center;">
        <span>Human Casualness (MotorField / MotorHybrid)</span>
        <span id="casualnessVal" style="font-variant-numeric:tabular-nums; color:var(--accent);">1.00</span>
      </label>
      <input id="casualness" type="range" min="0" max="1.8" step="0.05" value="1.0" style="width:100%;" oninput="document.getElementById('casualnessVal').textContent = parseFloat(this.value).toFixed(2)" />
    </div>
    <div class="row3">
      <div>
        <label>Output Mode</label>
        <select id="outputMode">
          <option value="print">Print (PDF + PNG)</option>
          <option value="photo">Photo (Camera PNG)</option>
        </select>
      </div>
      <div>
        <label>DPI</label>
        <input id="dpi" type="number" min="72" max="600" step="10" value="150" />
      </div>
      <div>
        <label>Seed</label>
        <input id="seed" type="number" step="1" value="42" />
      </div>
    </div>
    <button id="runBtn" class="btn" onclick="runGenerate()">Synthesize Handwritten Document</button>
  </div>

  <div class="card">
    <div class="preview-bar">
      <div id="statusPills"><span class="pill">Ready</span></div>
      <div style="display:flex; gap:8px;">
        <a id="dlPng" class="btn-secondary" style="display:none;" download="openwriting_output.png">Download PNG</a>
        <a id="dlPdf" class="btn-secondary" style="display:none;" download="openwriting_output.pdf">Download PDF</a>
      </div>
    </div>
    <div class="preview-frame" id="previewFrame">
      <span style="color:#64748b; font-size:14px;">Click "Synthesize Handwritten Document" to render.</span>
    </div>
    <pre class="metrics" id="metricsBox">Waiting for generation...</pre>
  </div>
</div>
<script>
const BOOTSTRAP = {presets_json};
(function init() {{
  const d = BOOTSTRAP.defaults;
  document.getElementById('templateKind').value = d.template_kind;
  document.getElementById('title').value = d.title;
  document.getElementById('proseText').value = d.prose_text;
  document.getElementById('formulasText').value = d.formulas_text;
  document.getElementById('tableCsv').value = d.table_csv;
  document.getElementById('plotPoints').value = d.plot_points_text;
  document.getElementById('route').value = d.route;
  document.getElementById('penType').value = d.pen_type;
  document.getElementById('inkColor').value = d.ink_color;
  document.getElementById('casualness').value = d.casualness;
  document.getElementById('casualnessVal').textContent = Number(d.casualness).toFixed(2);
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

async function runGenerate() {{
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  document.getElementById('statusPills').innerHTML = '<span class="pill">Running...</span>';
  try {{
    const refInput = document.getElementById('refFile');
    const tmplInput = document.getElementById('templateFile');
    const refB64 = await fileToBase64(refInput.files[0]);
    const tmplB64 = await fileToBase64(tmplInput.files[0]);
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
      route: document.getElementById('route').value,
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
    const pills = [
      '<span class="pill ' + (ok ? 'ok' : 'fail') + '">Contract v1.0: ' + (ok ? '9/9 PASS' : 'FAIL') + '</span>',
      '<span class="pill">' + data.metadata.route + ' · ' + data.metadata.pen_type + '</span>',
      '<span class="pill">' + data.metadata.elapsed_ms + ' ms</span>',
    ];
    document.getElementById('statusPills').innerHTML = pills.join(' ');
    document.getElementById('metricsBox').textContent = JSON.stringify({{
      metadata: data.metadata,
      validation_metrics: data.validation.metrics,
    }}, null, 2);
  }} catch (err) {{
    document.getElementById('statusPills').innerHTML = '<span class="pill fail">Error</span>';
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
    tmpl_b64 = body.get("template_base64")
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
        route=str(body.get("route", "motorfield")),
        pen_type=str(body.get("pen_type", "gel")),
        ink_color=str(body.get("ink_color", "#141928")),
        baseline_wobble=float(body.get("baseline_wobble", 0.25)),
        cell_squeeze=float(body.get("cell_squeeze", 0.20)),
        cross_out_prob=float(body.get("cross_out_prob", 0.0)),
        casualness=float(body.get("casualness", 1.0)),
        enable_adapt=bool(body.get("enable_adapt", False)),
        adapt_budget_seconds=float(body.get("adapt_budget_seconds", 15.0)),
        ode_steps=int(body.get("ode_steps", 4)),
        residual_scale=float(body.get("residual_scale", 1.0)),
        cfg_scale=float(body.get("cfg_scale", 1.5)),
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
    html_bytes = build_studio_html().encode("utf-8")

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
                self._send_json(HTTPStatus.OK, _default_ui_payload())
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
            if self.path != "/api/generate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 25 * 1024 * 1024:
                    raise ValueError(f"Invalid Content-Length: {length}")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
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

    defaults = _default_ui_payload()["defaults"]

    def _run_gradio(
        ref_path: str | None,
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
    ) -> tuple[Image.Image, str]:
        req = GenerationRequest(
            template_kind=template_kind,
            title=title,
            prose_text=prose_text,
            formulas_text=formulas_text,
            table_csv=table_csv,
            plot_points_text=plot_points_text,
            template_bytes=open(template_path, "rb").read() if template_path else None,
            template_filename=template_path,
            reference_image_bytes=open(ref_path, "rb").read() if ref_path else None,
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
        summary = json.dumps(
            {"metadata": res.metadata, "validation_passed": res.validation["passed"], "metrics": res.validation["metrics"]},
            ensure_ascii=False,
            indent=2,
        )
        return img, summary

    demo = gr.Interface(
        fn=_run_gradio,
        inputs=[
            gr.File(label="Reference Handwriting Photo", type="filepath"),
            gr.Dropdown(list(VALID_TEMPLATES), value=defaults["template_kind"], label="Template"),
            gr.File(label="Custom PDF / PNG Template", type="filepath"),
            gr.Textbox(value=defaults["title"], label="Title"),
            gr.Textbox(value=defaults["prose_text"], lines=5, label="Chinese Prose"),
            gr.Textbox(value=defaults["formulas_text"], lines=2, label="LaTeX Formulas"),
            gr.Textbox(value=defaults["table_csv"], lines=4, label="Table CSV"),
            gr.Textbox(value=defaults["plot_points_text"], lines=4, label="Plot Points (x,y[,err])"),
            gr.Dropdown(list(VALID_ROUTES), value=defaults["route"], label="Generative Route"),
            gr.Dropdown(list(VALID_PENS), value=defaults["pen_type"], label="Pen Type"),
            gr.ColorPicker(value=defaults["ink_color"], label="Ink Color"),
            gr.Slider(0.0, 1.0, value=0.25, label="Baseline Wobble"),
            gr.Slider(0.0, 1.0, value=0.20, label="Cell Squeeze"),
            gr.Slider(0.0, 0.5, value=0.0, label="Cross-out Probability"),
            gr.Slider(0.0, 1.8, value=1.0, step=0.05, label="Human Casualness"),
            gr.Checkbox(value=False, label="Enable 15s Latent TTA"),
            gr.Number(value=15.0, label="Adaptation Budget (s)"),
            gr.Dropdown(list(VALID_MODES), value="print", label="Output Mode"),
            gr.Slider(72, 300, value=150, step=10, label="DPI"),
            gr.Number(value=42, precision=0, label="Seed"),
        ],
        outputs=[gr.Image(label="Synthesized Output"), gr.Code(language="json", label="Report")],
        title="OpenWriting Studio",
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
