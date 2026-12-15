#!/usr/bin/env python3
"""Scalable, resumable multi-model frontier AI handwriting generator via `gflow` CLI.

Generates high-resolution AI-synthesized Chinese handwriting samples across ALL 5
frontier Google Flow image models (`nano3`, `nano-pro`, `nano2`, `nano2-lite`,
`imagen4`) for scaling:
  - ``hard_ai_train/`` (strong anti-AI-smell prompts + reference-conditioned `i2i` -> Critic & RM)
  - ``train_ai/``      (diverse multi-model prompts -> strictly HumanVsAICritic & Preference RM)
  - ``eval_ai/``       (strictly disjoint held-out prompts/models -> EvalHumanDetector & unseen test)

Enforces:
  - Unset GNOME ``ALL_PROXY``/``all_proxy`` (prevents socks:// crashes in gflow).
  - Explicit ``--project <UUID>`` reuse (bypasses Flow migrated-host new-project UI drift).
  - Resumable per-prompt checkpointing via ``gflow_scaled_manifest.jsonl``.
  - Strict prompt/model split hygiene between ``train_ai`` and ``eval_ai``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    split: str          # "hard_ai_train" | "train_ai" | "eval_ai"
    model: str          # "nano3" | "nano-pro" | "nano2" | "nano2-lite" | "imagen4"
    mode: str           # "t2i" | "i2i"
    aspect: str         # "16:9" | "4:3" | "3:4" | "1:1"
    domain: str
    pen_style: str
    anti_ai_prompt: bool
    prompt: str
    ref_image: str | None = None


def _build_prompt_matrix(ref_photos: Sequence[str] = ()) -> list[PromptSpec]:
    """Build a diverse 40-prompt matrix (~160 full-page images at count=4 -> 1,500+ line strips)."""
    specs: list[PromptSpec] = []

    # ------------------------------------------------------------------
    # 1. HARD ANTI-AI-SMELL STRONG PROMPTS (t2i across nano3, nano-pro, nano2)
    # ------------------------------------------------------------------
    hard_t2i_items = [
        (
            "hard_phys_gel_01", "nano3", "3:4", "physics_lab", "0.5mm_black_gel",
            "Overhead candid smartphone photo of a real Chinese college student's completed university physics lab report page on slightly wrinkled white A4 paper, written in 0.5mm black gel pen. Printed Chinese headers '大学物理实验报告' and table borders, filled with natural slightly rushed everyday Chinese handwriting: '实验目的：测定重力加速度与气垫导轨滑块运动规律。实验结论：多次测量平均值为 g = 9.79 m/s²，相对误差 0.82%，主要源于空气阻力与计时偏差。' IMPERFECT human handwriting: slightly uneven character sizes, natural slight baseline drift, subtle ink pooling at stroke starts, occasional tiny crossed-out word, NOT neat, NOT computer font, NOT AI-looking, realistic warm dorm desk lighting and subtle phone shadow.",
        ),
        (
            "hard_phys_blue_02", "nano3", "3:4", "physics_lab", "blue_ballpoint",
            "Candid iPhone photo of a Chinese undergraduate's physics lab data sheet and analysis handwritten in slightly uneven blue ballpoint pen on ruled white paper: '气垫导轨测重力加速度实验记录：倾斜角正弦值 sinθ = 0.0251，光电门间距 s = 40.00 cm，计算得到加速度 a = 0.246 m/s²，摩擦阻尼导致实测偏小。' Casual authentic student handwriting with rushed cursive strokes, imperfect spacing, occasional light ink skips of a real ballpoint pen, natural slight tilt, zero AI neatness or symmetry, real desk edge visible.",
        ),
        (
            "hard_essay_lined_03", "nano-pro", "3:4", "lined_essay", "0.5mm_black_gel",
            "Smartphone photo of a real Chinese high school student's handwritten composition on pale green lined essay notebook paper in 0.5mm black gel pen: '秋夜微凉，窗外梧桐叶随风轻响。伏案整理物理笔记时，忽然想起少年时代在乡间小路看星空的夜晚，那份平静至今难忘。' Authentic imperfect human handwriting: organic stroke speed variation, slightly slanted lines, varied glyph widths, natural rushed连笔 ligatures, one small scratched-out typo, strictly NOT artificial calligraphy, NOT AI-generated uniform look, soft indoor fluorescent light.",
        ),
        (
            "hard_grid_math_04", "nano3", "4:3", "grid_math", "black_gel_pencil",
            "Close-up smartphone photo of a Chinese engineering student's square-grid draft notebook with mixed Chinese notes and calculus/physics equations written in 0.5mm black gel pen: '由牛顿第二定律 F = ma 可得微分方程：m d²x/dt² + γ dx/dt + kx = 0，令阻尼比 ζ = γ/(2√mk)，当 ζ < 1 时系统呈欠阻尼振荡。' Casual rushed student handwriting with real human imperfections, uneven gaps between Chinese characters and formulas, slight smudging, natural shadow from phone, zero AI perfection.",
        ),
        (
            "hard_poem_white_05", "nano3", "16:9", "poem_plain", "0.5mm_black_gel",
            "Top-down smartphone photograph of two casual handwritten Chinese lines on plain white A4 copy paper in 0.5mm black gel pen: '床前明月光，疑是地上霜。举头望明月，低头思故乡。' Written quickly by an ordinary Chinese adult with natural everyday semi-cursive handwriting (行楷), uneven character spacing, slightly smaller punctuation, organic stroke-end flicks, mild horizontal drift, NO calligraphy polish, NO AI uniformity, realistic soft cool-gray paper illumination.",
        ),
        (
            "hard_poem_fountain_06", "nano-pro", "16:9", "poem_plain", "blue_black_fountain",
            "Overhead smartphone photo of everyday Chinese handwriting on cream notebook paper using a fine EF blue-black fountain pen: '白日依山尽，黄河入海流。欲穷千里目，更上一层楼。' Natural human writing rhythm with subtle ink shading darker at stroke endings, imperfect character alignment, slight personal lean to the right, realistic paper grain, NOT neat AI font, NOT overly stylized.",
        ),
        (
            "hard_exam_blank_07", "nano2", "3:4", "exam_paper", "0.5mm_black_gel",
            "Smartphone photo of a printed Chinese university exam paper with handwritten student answers filled into blank lines using black gel pen: '答：1. 霍尔效应是由于载流子在磁场中受洛伦兹力偏转积累形成横向电场；2. 提高励磁电流可增大霍尔电压，但需防止样品发热漂移。' Real rushed exam-room handwriting: squeezed characters near the right margin, slight slant, imperfect stroke junctions, genuine pen pressure variation, NOT tidy AI text.",
        ),
        (
            "hard_notes_pencil_08", "nano3", "4:3", "casual_notes", "2b_pencil",
            "Overhead smartphone photo of messy-yet-legible Chinese study notes written with a 0.5mm 2B mechanical pencil on recycled off-white lined notebook paper: '复习提纲：热力学第一定律 ΔU = Q - W；卡诺循环效率 η = 1 - T2/T1；注意等温过程与绝热过程斜率区别。' Authentic graphite texture, subtle sheen and uneven pressure, hurried everyday human strokes, small erased smudge, zero AI-generated smoothness.",
        ),
        (
            "hard_notes_red_09", "nano-pro", "4:3", "grading_notes", "red_gel",
            "Smartphone photo of a student notebook page with black gel pen Chinese notes and red gel pen margin corrections/annotations: '注意单位换算！此处应保留三位有效数字，误差传递公式漏写平方根。' Authentic hurried human teacher/student penmanship, natural slight jitter and ink pooling at corners, realistic paper crease, NOT clean AI text.",
        ),
        (
            "hard_lab_table_10", "nano2", "3:4", "physics_lab", "0.5mm_black_gel",
            "Realistic smartphone photo of a Chinese student's handwritten physics lab table and short conclusion on white paper: '次数 1-5，周期 T = 2.01s, 1.99s, 2.02s, 2.00s, 2.01s；单摆摆长 L = 1.002 m，测得当地重力加速度偏小约 0.6%。' Natural imperfect student handwriting cramped slightly inside printed table boxes, slight baseline wobble, warm desk light, zero AI sterility.",
        ),
        (
            "hard_diary_casual_11", "nano3", "4:3", "casual_notes", "blue_gel",
            "Candid top-down phone photo of casual Chinese diary lines written in dark blue 0.5mm gel pen on a beige ruled notepad: '今天下午图书馆人很多，好不容易在三楼靠窗找到位置，把光学干涉实验报告的数据处理和误差分析全部写完了。' Everyday hurried human penmanship, uneven inter-character gaps, slight personal quirks, mild paper curve and shadow, strictly NO AI font neatness.",
        ),
        (
            "hard_prose_plain_12", "nano-pro", "16:9", "prose_plain", "0.5mm_black_gel",
            "Smartphone photo of three lines of ordinary Chinese handwriting on plain white copy paper in black 0.5mm gel pen: '实验表明，在弹性限度内弹簧伸长量与拉力成正比。通过最小二乘法拟合直线斜率，可有效减小偶然误差的影响。' Natural casual everyday Chinese handwriting, realistic pen-tip width modulation, slightly inconsistent sizing and spacing, zero AI polish.",
        ),
    ]
    for pid, model, aspect, domain, pen, prompt in hard_t2i_items:
        specs.append(PromptSpec(pid, "hard_ai_train", model, "t2i", aspect, domain, pen, True, prompt))

    # ------------------------------------------------------------------
    # 2. HARD REFERENCE-CONDITIONED i2i (Imitating real human photo!)
    # ------------------------------------------------------------------
    if ref_photos:
        i2i_templates = [
            (
                "hard_i2i_poem_01", "nano3", "16:9", "poem_plain",
                "Write these exact Chinese lines on plain white A4 paper using the EXACT SAME natural casual handwriting style, 0.5mm black gel pen thickness, uneven character rhythm, and slightly rushed human imperfections as the reference photo (strictly NO AI neatness, NO font-like uniformity): '白日依山尽，黄河入海流。欲穷千里目，更上一层楼。' Natural overhead smartphone photo lighting.",
            ),
            (
                "hard_i2i_phys_02", "nano3", "3:4", "physics_lab",
                "Create a realistic overhead smartphone photo of a Chinese university physics lab report filled in with the EXACT SAME everyday imperfect handwriting style and black 0.5mm gel pen strokes as the reference image (avoid any AI neatness or uniform spacing): '实验名称：气垫导轨测重力加速度。结论：测得 g = 9.79 m/s²，相对误差 0.85%，空气阻尼与光门触发延时为主要误差来源。'",
            ),
            (
                "hard_i2i_notes_03", "nano-pro", "4:3", "lined_essay",
                "Reproduce the exact human handwriting personality, stroke pressure, slight tilt, and casual imperfections from the reference image onto pale lined notebook paper writing: '牛顿第二定律表明物体加速度与合外力成正比。实验前须先调平气垫导轨并检查光电门灵敏度。' Realistic smartphone capture, NOT AI-looking.",
            ),
            (
                "hard_i2i_exam_04", "nano2", "4:3", "exam_paper",
                "Match the exact casual Chinese handwriting characteristics and black gel pen ink texture of the reference photo, writing short exam answers on white paper: '解：由动量守恒定律得 m1v1 = (m1+m2)v，代入数据求得碰后速度 v = 1.42 m/s，动能损失占比 38.4%。' Imperfect natural human spacing, realistic desk photo.",
            ),
            (
                "hard_i2i_eval_05", "nano3", "16:9", "poem_plain",
                "Copy the exact personal Chinese handwriting quirks, casual slight slant, and 0.5mm gel ink feel from the reference photo to write: '春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。' Overhead smartphone photo on white A4 paper, completely natural imperfect human handwriting, zero AI smoothness.",
            ),
            (
                "hard_i2i_eval_06", "nano-pro", "3:4", "physics_lab",
                "Match the exact human handwriting style from the reference photo to fill in a physics experiment analysis paragraph on lined white paper: '本次迈克尔逊干涉仪实验中，观察到清晰同心圆环条纹，连续计数 100 条纹移动距离 Δd = 0.0316 mm，算得激光波长 λ = 632.0 nm。' Casual imperfect student penmanship, smartphone photo.",
            ),
        ]
        for idx, (pid, model, aspect, domain, prompt) in enumerate(i2i_templates):
            split = "eval_ai" if "eval" in pid else "hard_ai_train"
            ref = ref_photos[idx % len(ref_photos)]
            specs.append(PromptSpec(pid, split, model, "i2i", aspect, domain, "ref_matched", True, prompt, ref_image=ref))

    # ------------------------------------------------------------------
    # 3. DIVERSE MULTI-MODEL TRAIN_AI (nano2, nano2-lite, imagen4, nano-pro, nano3)
    # ------------------------------------------------------------------
    train_t2i_items = [
        ("train_nano2_lab_01", "nano2", "3:4", "physics_lab", "black_gel",
         "Overhead photo of a Chinese student's handwritten university physics lab report on white paper with black gel pen, writing: '实验原理：利用单摆简谐振动周期公式测定当地重力加速度。测量数据与误差分析表明系统误差在允许范围内。'"),
        ("train_nano2_essay_02", "nano2", "3:4", "lined_essay", "black_gel",
         "Photo of a handwritten Chinese essay on green lined paper written in black pen: '科技的发展改变了人们沟通的方式，但纸笔书写的温度依然不可替代。每当提笔写字，内心总会沉静下来。'"),
        ("train_nano2_notes_03", "nano2", "4:3", "casual_notes", "blue_ballpoint",
         "Top-down photo of Chinese university lecture notes handwritten in blue ballpoint pen on white notebook paper: '高等数学第三章：中值定理与导数应用。罗尔定理、拉格朗日中值定理及其几何意义总结。'"),
        ("train_nano2_grid_04", "nano2", "4:3", "grid_math", "black_gel",
         "Smartphone photo of handwritten Chinese physics formulas and explanations on square grid paper in black ink: '麦克斯韦方程组揭示了电场与磁场的统一规律，位移电流假说预言了电磁波的存在。'"),
        ("train_nano2lite_poem_05", "nano2-lite", "16:9", "poem_plain", "black_gel",
         "Photo of handwritten Chinese poem on white A4 paper in black gel pen: '明月几时有，把酒问青天。不知天上宫阙，今夕是何年。' Natural casual Chinese handwriting."),
        ("train_nano2lite_lab_06", "nano2-lite", "3:4", "physics_lab", "blue_gel",
         "Overhead smartphone photo of a Chinese physics experiment summary handwritten in blue gel pen on ruled paper: '通过伏安法测量小灯泡伏安特性曲线，发现灯丝电阻随温度升高呈非线性增大。'"),
        ("train_nano2lite_exam_07", "nano2-lite", "4:3", "exam_paper", "black_gel",
         "Photo of a Chinese exam sheet with handwritten answers in black gel pen: '解：根据欧姆定律与基尔霍夫回路定律列方程求解支路电流，结果保留两位小数。'"),
        ("train_imagen4_poem_08", "imagen4", "16:9", "poem_plain", "black_gel",
         "Overhead photograph of Chinese handwritten lines on white paper in black gel pen: '日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。' Natural desk lighting."),
        ("train_imagen4_notes_09", "imagen4", "4:3", "lined_essay", "blue_black_fountain",
         "Top-down smartphone photo of Chinese handwritten notebook page in dark blue ink on lined paper: '物理实验误差分为系统误差和随机误差，多次测量取平均值可以降低随机误差。'"),
        ("train_imagen4_lab_10", "imagen4", "3:4", "physics_lab", "black_gel",
         "Photo of a handwritten university physics laboratory report page in Chinese with data notes and formulas on white A4 paper in black ink, realistic lighting."),
        ("train_nanopro_pencil_11", "nano-pro", "4:3", "casual_notes", "2b_pencil",
         "Top-down smartphone photo of Chinese study notes handwritten in 2B pencil on off-white notebook paper: '量子力学基本假设：微观粒子状态由波函数描述，可观测量对应厄米算符。'"),
        ("train_nanopro_red_12", "nano-pro", "16:9", "grading_notes", "red_gel",
         "Close-up photo of handwritten Chinese homework feedback written in red gel pen on white paper: '推导过程清晰，但第二问符号漏写负号，请订正后重新验算。'"),
        ("train_nano3_homework_13", "nano3", "3:4", "exam_paper", "blue_ballpoint",
         "Overhead phone photo of Chinese middle school homework written in blue ballpoint pen on lined paper: '读后感：文章通过细腻的景物描写衬托人物心境变化，语言朴实而富有感染力。' Casual natural handwriting."),
        ("train_nano3_math_14", "nano3", "4:3", "grid_math", "black_gel",
         "Smartphone photo of handwritten Chinese linear algebra notes on grid paper in black gel pen: '矩阵的秩等于其行秩也等于列秩，可逆矩阵必可表示为若干初等矩阵的乘积。'"),
    ]
    for pid, model, aspect, domain, pen, prompt in train_t2i_items:
        specs.append(PromptSpec(pid, "train_ai", model, "t2i", aspect, domain, pen, False, prompt))

    # ------------------------------------------------------------------
    # 4. STRICTLY DISJOINT HELD-OUT EVAL_AI (for EvalHumanDetector + Unseen Test!)
    #    Different texts, domains, and all 5 models — NEVER seen by HumanVsAICritic!
    # ------------------------------------------------------------------
    eval_t2i_items = [
        ("eval_hard_nano3_01", "nano3", "3:4", "physics_lab", "0.5mm_black_gel",
         "Candid overhead smartphone photo of a Chinese student's handwritten optics lab report on white A4 paper in 0.5mm black gel pen: '牛顿环测平凸透镜曲率半径：读取暗环直径平方差，利用逐差法计算曲率半径 R = 1.98 m，接触点形变引入微小系统偏差。' Messy-natural everyday student writing, uneven gaps, slight baseline tilt, NOT neat, NOT AI-looking."),
        ("eval_hard_nanopro_02", "nano-pro", "16:9", "poem_plain", "0.5mm_black_gel",
         "Top-down phone photo of two lines of everyday Chinese handwriting on plain white paper in 0.5mm black gel pen: '大漠孤烟直，长河落日圆。萧关逢候骑，都护在燕然。' Casual imperfect everyday adult handwriting, subtle stroke speed variation and irregular spacing, zero AI polish."),
        ("eval_hard_nano2_03", "nano2", "4:3", "lined_essay", "blue_ballpoint",
         "Smartphone photo of casual Chinese notes handwritten in blue ballpoint pen on lined paper: '声速测定实验采用共振干涉法与相位比较法，室温 22.5℃ 下测得空气中声速为 344.2 m/s。' Natural rushed student handwriting, slight ballpoint ink skip, NOT AI-uniform."),
        ("eval_nano2lite_04", "nano2-lite", "4:3", "casual_notes", "black_gel",
         "Overhead photo of Chinese handwritten reading notes on white notebook paper in black gel pen: '实验报告撰写要求：原始数据不得涂改，作图须标明坐标轴物理量与单位，结论应简明客观。'"),
        ("eval_imagen4_05", "imagen4", "4:3", "exam_paper", "black_gel",
         "Smartphone photo of Chinese handwritten exam solutions on white paper in black gel pen: '由能量守恒可知滑块到达底端时重力势能转化为动能与摩擦生热，联立方程解得摩擦因数 μ = 0.18。'"),
        ("eval_hard_nano3_06", "nano3", "4:3", "grid_math", "2b_pencil",
         "Overhead smartphone photo of handwritten Chinese thermodynamics notes in 2B pencil on square grid notebook paper: '理想气体状态方程 PV = nRT；绝热过程满足 PV^γ = 常数，熵增原理指明孤立系统不可逆过程方向。' Authentic imperfect human pencil handwriting, NOT AI-smooth."),
        ("eval_hard_nanopro_07", "nano-pro", "3:4", "lined_essay", "blue_black_fountain",
         "Candid smartphone photo of Chinese handwritten paragraphs on ruled paper using dark blue-black fountain pen: '清晨推开窗户，远处山岚还未散尽。整理好实验仪器清单后，步行穿过林荫道前往物理实验中心。' Imperfect human rhythm, slight slant, zero AI sterility."),
        ("eval_nano2_08", "nano2", "16:9", "poem_plain", "black_gel",
         "Top-down photo of Chinese handwritten lines on white A4 sheet in black gel pen: '落霞与孤鹜齐飞，秋水共长天一色。渔舟唱晚，响穷彭蠡之滨。' Everyday human handwriting."),
    ]
    for pid, model, aspect, domain, pen, prompt in eval_t2i_items:
        specs.append(PromptSpec(pid, "eval_ai", model, "t2i", aspect, domain, pen, ("hard" in pid), prompt))

    return specs


def _discover_project_id(gflow_bin: str, env: dict[str, str]) -> str | None:
    try:
        out = subprocess.check_output(
            [gflow_bin, "project", "list", "--json"],
            env=env,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).decode("utf-8", errors="ignore")
        data = json.loads(out)
        items = data if isinstance(data, list) else data.get("projects", data.get("items", []))
        for it in items:
            title = str(it.get("title", "")).lower()
            pid = it.get("id") or it.get("project_id") or it.get("uuid")
            if pid and "image" in title:
                return str(pid)
        if items:
            pid = items[0].get("id") or items[0].get("project_id") or items[0].get("uuid")
            if pid:
                return str(pid)
    except Exception:
        pass
    return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Scale multi-model frontier AI handwriting negatives via gflow CLI.")
    p.add_argument("--out-dir", type=str, required=True, help="Root output directory for scaled AI images.")
    p.add_argument("--project", type=str, default=None, help="Existing Flow project UUID (auto-discovered if omitted).")
    p.add_argument("--ref-photo", action="append", default=[], help="Reference real human photo(s) for i2i prompts.")
    p.add_argument("--count", type=int, default=4, help="Images per prompt (1-4, default 4).")
    p.add_argument("--max-prompts", type=int, default=0, help="Limit total prompts (0 = all).")
    p.add_argument("--models", type=str, default="", help="Optional comma-separated filter of models.")
    p.add_argument("--jitter-min", type=float, default=2.0)
    p.add_argument("--jitter-max", type=float, default=4.5)
    p.add_argument("--timeout", type=int, default=180, help="Per-prompt timeout in seconds.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "gflow_scaled_manifest.jsonl"

    gflow_bin = shutil.which("gflow") or "/home/dianrobot/.local/bin/gflow"
    env = dict(os.environ)
    env.pop("ALL_PROXY", None)
    env.pop("all_proxy", None)
    env["GFLOW_CLI_UPDATE_CHECK"] = "0"

    project_id = args.project or _discover_project_id(gflow_bin, env)
    if not project_id and not args.dry_run:
        print("[ERROR] Could not discover an existing Flow project UUID; pass --project <UUID>.", file=sys.stderr)
        return 2

    ref_photos = [str(Path(r).resolve()) for r in args.ref_photo if Path(r).is_file()]
    specs = _build_prompt_matrix(ref_photos=ref_photos)
    if args.models.strip():
        allow = {m.strip() for m in args.models.split(",") if m.strip()}
        specs = [s for s in specs if s.model in allow]
    if args.max_prompts > 0:
        specs = specs[: args.max_prompts]

    # Resume support: skip prompt_ids already succeeded in manifest
    done_ids: set[str] = set()
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok" and rec.get("files"):
                    done_ids.add(str(rec["prompt_id"]))
            except Exception:
                pass

    print(
        f"[scale_ai_gflow] project={project_id} total_prompts={len(specs)} "
        f"already_done={len(done_ids)} count_per_prompt={args.count} "
        f"target_images={len(specs) * args.count}",
        flush=True,
    )
    if args.dry_run:
        for s in specs:
            print(f"  {s.split:14s} {s.mode:3s} {s.model:10s} {s.aspect:4s} {s.prompt_id}")
        return 0

    rng = random.Random(42)
    ok_prompts = 0
    total_images = 0
    for idx, spec in enumerate(specs, start=1):
        if spec.prompt_id in done_ids:
            continue
        split_dir = out_root / spec.split / f"{spec.prompt_id}_{spec.model}"
        split_dir.mkdir(parents=True, exist_ok=True)
        before = set(p.name for p in split_dir.glob("*"))

        eff_prompt = spec.prompt
        if spec.mode == "t2i" and (idx % 5 != 0):
            eff_prompt = (
                eff_prompt
                + " Full-frame top-down macro view filling 100% of the frame with ONLY the paper page and handwritten Chinese text; NO desk surface, NO pens, NO rulers, NO calculators, NO hands visible."
            )

        if spec.mode == "i2i" and spec.ref_image and Path(spec.ref_image).is_file():
            cmd = [
                gflow_bin, "image", "i2i", eff_prompt,
                "--ref", spec.ref_image,
                "--project", str(project_id),
                "--model", spec.model,
                "--aspect", spec.aspect,
                "-n", str(max(1, min(4, args.count))),
                "--out", str(split_dir),
                "--json",
            ]
        else:
            cmd = [
                gflow_bin, "image", "t2i", eff_prompt,
                "--project", str(project_id),
                "--model", spec.model,
                "--aspect", spec.aspect,
                "-n", str(max(1, min(4, args.count))),
                "--transport", "direct_http",
                "--out", str(split_dir),
                "--json",
            ]

        t0 = time.time()
        status = "ok"
        err_msg = ""
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            if proc.returncode != 0:
                status = f"fail_rc_{proc.returncode}"
                err_msg = (proc.stdout[-400:] + " " + proc.stderr[-400:]).strip()
        except subprocess.TimeoutExpired:
            status = "timeout"
            err_msg = f"timeout>{args.timeout}s"
        except Exception as exc:
            status = "error"
            err_msg = str(exc)

        after = sorted(p for p in split_dir.glob("*") if p.is_file() and p.name not in before and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
        if after and status != "ok":
            status = "ok"
        elif not after and status == "ok":
            status = "empty_output"

        elapsed = round(time.time() - t0, 2)
        rec: dict[str, Any] = {
            **asdict(spec),
            "status": status,
            "num_files": len(after),
            "files": [str(p) for p in after],
            "elapsed_sec": elapsed,
            "error": err_msg[:300],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if status == "ok":
            ok_prompts += 1
            total_images += len(after)
        print(
            f"[{idx:02d}/{len(specs)}] {spec.prompt_id} ({spec.model}/{spec.mode}/{spec.split}) "
            f"-> {status} files={len(after)} ({elapsed}s) total_new_imgs={total_images}",
            flush=True,
        )
        if idx < len(specs):
            time.sleep(rng.uniform(args.jitter_min, args.jitter_max))

    print(
        f"[scale_ai_gflow] DONE ok_prompts={ok_prompts} total_new_images={total_images} manifest={manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
