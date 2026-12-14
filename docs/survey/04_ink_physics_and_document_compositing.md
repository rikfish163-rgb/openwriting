# Track 4 Literature Survey: Physical Pen/Ink/Graphite Simulation, Paper Optics, Camera Synthesis & Document Template Layout Analysis (1986–2026)

> **Scope & Epistemic Standard**: Primary-source survey supporting OpenWriting's architecture and target-setting before committing A100 training compute. Every cited paper, venue, parameter set, and benchmark number below was verified against primary publications or official repositories; unverified or unpublished sub-metrics are explicitly marked **"not reported"**.

---

## Executive Summary & Top-5 Sharpest Insights

1. **40 years of graphics physics modeled fine art — almost nobody modeled everyday student stationery.** Landmark physical renderers (*Strassmann '86*, *Curtis '97*, *Sousa & Buchanan '00*, *Baxter '01/'04*, *MoXi '05*) focused on hairy *maobi* brushes, wet watercolor, impasto oil paint, and artistic graphite sketching. Modern neural-online bridges like **OnOff (ECCV 2026)** collapse pen appearance into 6 isotropic surrogate parameters and outsource material realism to a frozen diffusion refiner. **0.5 mm rollerball gel pooling (*顿笔*) & high-speed railroading, tungsten-carbide ballpoint drag/blobs/grooves, nib-angle-locked fountain pen anisotropy & dye shading, and mechanical pencil tooth on 80 gsm copy paper remain an unaddressed research gap.**
2. **Differentiable physics + Beer-Lambert / Kubelka-Munk beats diffusion-refiner post-processing for full-page scientific documents.** Relying on a frozen zero-shot diffusion refiner (as in OnOff) to add paper texture destroys exact millimeter registration, risks hallucinating/corrupting printed table grids and decimal digits, and cannot produce vector-preserving printable PDFs. A **three-tier differentiable physical engine** (R0 tiled coverage -> R1 resampling-invariant anisotropic deposition + Sousa-Buchanan graphite -> R2 overflow-free finite-layer Kubelka-Munk + indentation normal relief + Fresnel specular) gives exact gradients for training/enrollment, nonlinear darkening at stroke crossings, and crisp exact-mm PDFs.
3. **Naive "paste transparent handwriting PNG onto a scanned template" fails 5 simultaneous forensic cues.** Lessons from **Doc3D / DewarpNet (ICCV 2019)**, **Augraphy (ICDAR 2023)**, **UVDoc (SIGGRAPH Asia 2023)**, and **DocReal (WACV 2024)** prove that 3D page geometry couples projection distortion with illumination shading, optical MTF/PSF, CMOS noise, and JPEG block grids. Photorealistic synthesis *must* composite handwriting onto the paper + template in **linear reflectance space first**, then run ONE unified physical camera pipeline over the entire sheet.
4. **SOTA document parsers (DocLayout-YOLO, MinerU, PP-StructureV3, LayoutLMv3, Surya/Marker) parse *existing content*, not *empty fillable regions*.** While PP-StructureV3 reaches **86.73 Overall** on OmniDocBench (Table TEDS **81.68**, Formula CDM **85.79**) and DocLayout-YOLO hits **79.7% mAP** on DocLayNet at **85.5+ FPS**, none natively extract the four core primitives of blank Chinese university lab reports: (i) inline underlined blanks (`姓名：____ 学号：____`), (ii) empty/three-line (`三线表`) physics measurement tables, (iii) calibrated empty coordinate-paper plot axes/ticks, and (iv) pixel-soft printed-vs-handwritten separation on shadowed phone photos.
5. **Highest-leverage engineering closures for OpenWriting are concrete and low-cost:** (a) add ink-meniscus normal ridges, lateral chromatic aberration, corner-varying PSF, and coupled 3D crease geometry + empirical macro-photo parameter calibration in `openwriting/renderer/`; (b) upgrade `openwriting/compiler/pdf_parser.py` with native PDF vector path (`lines`/`rects`/`curves`) extraction, adaptive local illumination thresholding, inline underline blank splitting, `plot_area` axis/tick detection, and an optional DocLayout-YOLO / PP-StructureV3 plug-in backend.

---

## 1. Digital Ink, Brush & Graphite Physical Rendering

### 1.1 Comparative Landscape of Physical & Differentiable Rendering Models

| System / Paper | Authors & Venue | Physical Mechanism | Differentiable? | Target Medium | Core Strengths | Key Limitations for Everyday Chinese Lab Reports |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hairy Brushes** | Strassmann (SIGGRAPH 1986) | Individual bristle bundle kinematics, ink load & drying along stroke | No | Sumi-e / East Asian ink brush | Pioneered physical bristle dynamics beyond rubber-stamp brushes | Artistic calligraphy brush only; no pen/ink optics, no paper tooth, non-differentiable |
| **Kubelka-Munk in CG** | Haase & Meyer (ACM TOG 1992) | Two-flux turbid-media $(K, S)$ absorption + scattering reflectance | Analytic (yes) | Layered pigmented paints | Physically exact subtractive mixing & finite-layer hiding over substrates | Pure optical model; requires separate deposition & surface-relief engines |
| **Computer-Generated Watercolor** | Curtis et al. (SIGGRAPH 1997) | Shallow-water fluid PDE + paper height/capillary wetness + Kubelka-Munk glazing | No | Wet watercolor on cold-press paper | Backruns, edge darkening, granulation, translucent glaze compositing | Slow PDE fluid stepping; wrong wet-spreading regime for 80 gsm laser copy paper |
| **Graphite Pencil Materials** | Sousa & Buchanan (GI 1999; *CGF* 19(1):27–49, Mar 2000) | Micro-level paper tooth heightfield + graphite/clay/wax particle abrasion + blenders & kneaded erasers | Analytic formulation adaptable | Graphite pencils (9H–9B) on drawing paper | Gold-standard dry-medium physics: peak-first transfer, pressure valley fill, smudging/erasing | Originally CPU procedural / non-differentiable; does not cover liquid inks or camera optics |
| **DAB / IMPaSTo** | Baxter et al. (SIGGRAPH 2001; NPAR 2004) | 3D deformable spring-mass virtual brush + viscous paint heightfield + K-M optical model | No | Thick oil & acrylic paint | Realistic 3D bristle footprint, haptic interaction, thick paint ridges | Engineered for impasto paints, not sub-millimeter writing nibs or paper fiber wicking |
| **Droplet Brush / e-Brush / Mei et al.** | Mi et al. (2004); Xu et al. (Graphical Models 2004); Xing Mei et al. | Droplet cross-section / skeletal-surface 3D brush deformation + rice-paper diffusion | No | Chinese *maobi* calligraphy | Expressive *fei bai* (flying white), torsion, bristle splitting | Traditional brush-on-*Xuan*-paper domain; ignores ballpoint/gel/fountain/pencil stationery |
| **MoXi** | Chu & Tai (SIGGRAPH 2005, ACM TOG) | Real-time 2D Lattice Boltzmann Method (LBM) fluid percolation in porous paper fibers | No (unrolled LBM too heavy) | Wet ink dispersion in absorbent *Xuan* paper | Organic capillary feathering & fiber percolation in real time | Modeled for high-absorbency unsized *Shengxuan* paper; severe overkill & wrong bleed length for everyday student paper |
| **DiffVG** | Li et al. (SIGGRAPH Asia 2020, ACM TOG) | Pre-filtered analytical anti-aliasing + boundary gradient integration over SVG/Bézier paths | **Yes** (exact boundary grads) | Clean 2D vector graphics / SVG | Exact gradients wrt Bézier control points, stroke width, RGBA color | Flat homogeneous RGBA polygons: zero fluid pooling, zero anisotropic nib/paper physics, zero K-M substrate blending; heavy on 1,000-stroke 600 DPI pages |
| **Mixbox** | Sochorová & Jamriška (SIGGRAPH 2021, ACM TOG) | Kubelka-Munk latent 4-primary pigment space embedded in RGB pipelines | Yes | Digital painterly pigment mixing | Real-time subtractive mixing (blue + yellow -> green) drop-in for RGB tools | Designed for artistic brush color mixing rather than arbitrary linear-RGB dye/ink reflectance inference from casual enrollment photos |
| **OnOff** | Park et al. (ECCV 2026, `arXiv:2608.03198`) | 6-param differentiable brush renderer + Brush Parameter Observer + frozen zero-shot diffusion refiner | **Yes** (renderer stage) | Online <-> offline handwriting bridge | Unifies trajectory dynamics with offline appearance; executable on robotic calligraphy | 6 isotropic surrogate params; relies on frozen diffusion refiner for paper/texture (breaks exact-mm PDF & printed template preservation); weak on distinct gel/ballpoint/pencil physics |

### 1.2 Deep Technical Audit of OnOff (`arXiv:2608.03198`) vs. OpenWriting's Physics Engine

**OnOff** is the closest contemporary work bridging online motor trajectories and offline rendered handwriting via differentiable rendering. Its compact brush model exposes exactly **six parameters**:
$$\theta_{\text{OnOff}} = \big\{w_{\text{base}},\; k_{\text{spread}},\; \rho_{\text{ink}},\; \sigma_{\text{sharp}},\; p_{\min},\; p_{\max}\big\}$$
mapping base stroke width ($w_{\text{base}}$), pressure-driven spread ($k_{\text{spread}}$), scalar ink density ($\rho_{\text{ink}}$), edge falloff sharpness ($\sigma_{\text{sharp}}$), and velocity-derived pressure proxy bounds ($[p_{\min}, p_{\max}]$).

**Four fundamental limits of OnOff (confirmed in the paper's own limitations and architecture):**
1. **Isotropic surrogate parameterization**: $\theta_{\text{OnOff}}$ has no nib-orientation tensor $Q_j(\theta_{\text{nib}})$ and no tilt-driven shading ellipse — it cannot natively reproduce fountain-pen thick/thin directional stroke contrast or tilted-pencil side shading.
2. **Single-medium abstraction**: As noted in OnOff's limitations, its 6 surrogate parameters cannot capture distinct dry-out dynamics of colored inks, particulate graphite/paper-tooth abrasion (zero liquid pooling vs wet ink pooling), or glossy gel/ballpoint specular micro-relief without material-specific sub-renderers.
3. **Resampling & velocity coupling**: Pressure is mapped heuristically from speed between $[p_{\min}, p_{\max}]$ rather than combining explicit physical pressure channels with strictly monotonic $t(s)$-derived kinematics and arc-length quadrature $\Delta s_j$.
4. **Dependence on a frozen zero-shot diffusion refiner**: Because the 6-parameter renderer itself lacks paper texture, local ink micro-fluctuations, and camera optics, OnOff passes rendered lines through a frozen off-the-shelf diffusion model to synthesize offline realism. For OpenWriting's target (full-page Chinese physics lab reports with printed tables, equations, and plots), a pixel-space diffusion refiner introduces three fatal risks: (i) corrupting exact printed template pixels/table grid lines, (ii) non-deterministic glyph/digit drift on dense small numerals (`0.50`, `1.25`), and (iii) inability to output crisp vector-preserved printable A4 PDFs.

### 1.3 Optical Mixing: Finite-Layer Kubelka-Munk vs. Linear-RGB Beer-Lambert

Everyday student stationery spans a physical continuum from **transparent aqueous dyes** to **semi-opaque pigments and dry particulates**:

- **Linear-RGB Beer-Lambert Law** ($R(u) = R_{\text{paper}}(u) \cdot \exp(-D(u) \cdot k)$, where $k = -\ln R_{\text{ink}}$):
  - **Physically exact** for transparent dye-based fountain pen and low-scattering rollerball inks on white or printed paper.
  - Naturally produces **nonlinear darkening at stroke intersections** ($D_{\text{total}} = D_1 + D_2 \implies R_{\text{cross}} = R_{\text{single}}^2 / R_{\text{paper}}$) and physically multiplies over printed table borders / ruling lines without chalky haloing.
  - **Failure mode**: Cannot represent opaque or semi-opaque media (pigment gel ink, metallic graphite, colored pencil, or white correction fluid) — over a black printed line ($R_{\text{paper}} \approx 0.05$), pure Beer-Lambert always yields $R \le 0.05$, whereas real pigment gel or graphite scatters incident light back to the camera!
- **Overflow-Free Finite-Layer Kubelka-Munk Two-Flux Mixing**:
  - With two-flux absorption $K \ge 0$, scattering $S \ge 0$, optical thickness $X = D(u)$, $bS = \sqrt{K^2 + 2KS + \epsilon^2}$, and $e = \exp(-2 bS X) \in (0, 1]$:
    $$R_{\text{KM}}(X) = \frac{S(1-e) - R_g \big((S+K)(1-e) - bS(1+e)\big)}{(S+K)(1-e) + bS(1+e) - R_g S(1-e)}$$
  - **Unifying property**: As $S \to 0$ with $K = \frac{1}{2} k_{\text{BL}}$, $R_{\text{KM}}(X)$ reduces **analytically** to exact Beer-Lambert $R_g e^{-k_{\text{BL}} X}$; as $S > 0, X \to \infty$, it converges smoothly to infinite-thickness hiding reflectance $R_\infty = 1 + K/S - \sqrt{(K/S)^2 + 2K/S}$ over arbitrarily dark printed substrates.
  - **Critical numerical trap**: When interpolating between transparent dye ($S=0$) and opaque pigment ($S = \alpha S_0$), $K$ must satisfy $K = (1 - \alpha)(\frac{1}{2} k_{\text{BL}}) + S \cdot \frac{(1 - R_\infty)^2}{2 R_\infty}$ (NOT $\alpha S \cdot \frac{(1-R_\infty)^2}{2 R_\infty}$), otherwise intermediate opacity creates an artificial light-gray reflectance floor on dark black gel ink!

### 1.4 What Prior Renderers Miss for Everyday Chinese Student Stationery

| Instrument (80 gsm Student Paper) | Dominant Physical Micro-Phenomena | Prior Graphics Coverage | Visual Forensic Tell If Omitted |
| :--- | :--- | :--- | :--- |
| **0.5 mm Gel Pen (中性笔)** | Flat-top super-Gaussian crisp edge (~0.5–1 px at 300 DPI); dense dark core ($R_{\text{lin}} \le 0.03$); start/stop/sharp-turn fluid pooling (**顿笔**); pressure-release lifting taper (**笔锋/出锋**); high-speed rollerball centerline micro-railroading/skip; smooth dielectric meniscus specular gloss | Essentially none in differentiable pipelines | Wide Gaussian skirts look like blurry airbrush gray; uniform line endpoints look like vector plotter/TTF fonts |
| **Ballpoint Pen (圆珠笔)** | Strong nonlinear pressure-to-coverage transfer ($p^{\gamma}, \gamma \approx 1.5$); narrow firm tungsten-carbide tip; viscous oil-paste directional drag striations; localized ink blob deposited at sharp direction reversals; deepest focal paper indentation groove; waxy grazing gloss | Rare ad-hoc filters; no differentiable physical model | Renders too uniform & too dark at light pressure; misses characteristic scratchy entry & sharp-corner ink bead |
| **Fountain Pen (钢笔)** | Calligraphic nib-angle orientation anisotropy ($Q_j$ locked to $\theta_{\text{nib}}$, independent of tangent $\hat{T}$); chromatographic dye pooling / end-stroke shading (lighter mid-stroke, dark pooled lift); short-range anisotropic capillary wicking into cellulose fibers | Mostly *maobi* brush models; few italic nib physics models | Strokes lack directional thick/thin rhythm; uniform tone misses iconic blue-black fountain shading |
| **Pencil / Graphite (铅笔)** | **Zero wet liquid pooling**; Sousa-Buchanan micro-roughness paper-tooth peak abrasion (valleys stay white at low/medium pressure); tilt-driven broad side shading; light hand-drag graphite dust smudge; metallic charcoal reflectance floor ($R_{\text{lin}} \ge 0.11$) | Sousa & Buchanan (2000) offline; absent from neural handwriting engines | Modeling pencil as low-alpha gray ink immediately fails inspection (looks like faded printer toner instead of crystalline tooth grain) |
| **Paper Relief & Back-Indentation** | Cellulose micro-relief normal map + nib pressure groove indentation + grazing-angle specular glints on raised wet-ink meniscus / grooved walls | Rare in handwriting synthesis (mostly 3D paint height in IMPaSTo) | Flat shading under angled smartphone desk light gives away synthetic digital overlay |

---

## 2. Photorealistic Document Acquisition & Camera Degradation

### 2.1 Primary Literature & Benchmarks

| System / Dataset | Authors & Venue | Core Formulation & Scale | Strengths | Gaps for Unified Handwriting + Template Synthesis |
| :--- | :--- | :--- | :--- | :--- |
| **DocUNet** | Ma et al. (CVPR 2018) | Stacked U-Net predicting dense 2D forward-unwarping grid; standard DocUNet real benchmark | Pioneered deep document rectification; established standard real-photo dewarping benchmark | Rectification (inverse) only; 2D displacement grid does not model lighting/shading |
| **DewarpNet & Doc3D** | Das et al. (ICCV 2019) | 3D shape + 2D backward-map networks; **Doc3D** dataset of **>100,000** synthetic 3D document meshes (3D coords, surface normals, UV maps, albedo, illumination) | Proved that **3D page surface geometry jointly determines both geometric warp AND illumination/shadow shading** | Offline Blender mesh rendering (non-differentiable, slow per page); textures are flat pre-rendered scans without physical pen/ink specular layers |
| **Augraphy** | Groleau, Chee, Larson, Maini & Boarman (ICDAR 2023) | Modular open-source Python 3-phase pipeline: **Ink Phase** (bleed, low ink, dust) -> **Paper Phase** (texture, folds, stains) -> **Post Phase** (blur, noise, JPEG, shadows) | Rich library of real office/scanner/phone degradation primitives for OCR training | Purely 2D OpenCV heuristic filters; non-differentiable; geometric folds and lighting shadows are not 3D-coupled; ink phase operates blindly on flat pixels without motor kinematics |
| **UVDoc** | Verhoeven, Magne & Sorkine-Hornung (SIGGRAPH Asia 2023) | Dual-task FCN predicting coarse 3D grid + 2D UV map; pseudo-photorealistic synthetic document dataset | Fast, smooth grid-based geometric unwarping with reduced hallucination vs dense pixel warps | Focused on inverse dewarping rather than forward pen-ink-camera synthesis |
| **DocReal** | Yu, Xie, Wu et al. (WACV 2024) | ENet background clutter removal + Attention-Enhanced Control Point (AECP) dewarping on real unconstrained smartphone photos | Explicitly tackles messy real-life smartphone desk backgrounds and localized paper creases/folds | Inverse rectification benchmark; highlights that real phone photos feature strong localized creases, cluttered desk borders, and severe perspective |

### 2.2 Why Naive "Paste PNG onto Scanned PDF" Is Instantly Spotted by Humans

When commercial tools or naive scripts render handwriting to a transparent PNG and paste it onto a photographed/scanned template, human observers (and forensic detectors) immediately spot **five physical consistency violations**:

1. **Geometric Warp & Crease Mismatch**: Flat pasted strokes cut straight across curved paper baselines, spine curls, handheld perspective foreshortening, and sharp paper fold creases visible in the printed table lines underneath.
2. **Optical MTF / Lens PSF & Chromatic Aberration Mismatch**: A crisp 300 DPI digital overlay sits on top of a lens-softened smartphone image whose modulation transfer function (MTF) rolls off radially toward the corners with subtle lateral R/B chromatic fringe.
3. **Illumination, Shading & Color-Temperature Mismatch**: Real desk lamps create smooth linear-irradiance gradients, fold-crease shadow bands, warm/cool white-balance casts (4200–6500 K), and angle-dependent Fresnel glints on glossy gel/ballpoint ink. Pasted strokes maintain uniform synthetic black/blue brightness regardless of local shadow.
4. **Sensor Noise & JPEG Block-Grid Mismatch**: Smartphone CMOS sensors add signal-dependent Poisson shot noise + dark Gaussian read noise followed by 8×8 YCbCr 4:2:0 JPEG DCT quantization. Pasted overlays either lack matching sensor noise or introduce a second misaligned JPEG compression grid.
5. **Substrate Interaction Mismatch**: Simple alpha-over compositing violates Beer-Lambert/Kubelka-Munk physics where handwritten ink intersects printed grid lines/table rules and omits nib-indentation micro-relief normals.

**Non-negotiable architectural law**: In `"photo"` mode, handwriting, paper micro-relief, and printed template MUST be composited together in **linear reflectance space** FIRST, and then the **entire unified sheet** must traverse a single physically coupled 3D-curl/crease + perspective + lens-distortion/PSF/CA + linear irradiance + CMOS noise + JPEG pipeline.

---

## 3. Document Template Parsing & Form-Filling Layout AI

### 3.1 Primary Benchmarks & SOTA Systems (2022–2026)

| System / Framework | Authors / Org & Year | Architecture & Training | Verified Published Benchmarks | Speed / Footprint | Primary Strengths | Gaps on Blank Chinese Lab Report Templates |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LayoutLMv3** | Huang et al. (ACM MM 2022) | Multimodal Transformer (unified text + image patch masking + word-patch alignment) | PubLayNet **95.1 mAP** (Base); FUNSD **90.29 F1**; CORD **96.56 F1** | Heavy (requires upstream OCR + ViT-style backbone) | Strong semantic key-value linking on filled English forms/receipts | Trained on already-filled forms; relies on external OCR; does not detect empty blank rules or graph axes |
| **DocLayout-YOLO** | Zhao et al. (arXiv 2024) | Vision-centric YOLO + Global-to-Local Adaptive Perception, pretrained on synthetic *DocSynth-300K* | DocLayNet **79.7% mAP** (`AP50 93.4%`, `77.7%` scratch); D4LA **70.3% mAP**; DocStructBench **78.8% mAP** | **~85.5+ FPS** (real-time, lightweight) | Fast, accurate heterogeneous layout detection across papers/reports | Taxonomy covers *filled* blocks (`Title`, `Text`, `Table`, `Figure`, `Formula`) — NO class for empty underlined blanks, empty table cells, or empty coordinate axes |
| **MinerU / Magic-PDF** | OpenDataLab (2024–2025; v1.x / v2.5) | Modular PDF-to-Markdown/JSON pipeline + specialized VLM hybrid (DocLayout-YOLO + formula/table models) | OmniDocBench top-tier pipeline (~**90.67 Overall** in newer v1.x/2.x reports; Text Edit ~0.133 on earlier v0.9/1.3 pipeline; exact sub-metrics vary by release version) | Moderate (GPU preferred for formula/table models) | Strong complex scientific formula extraction & cross-page table parsing | Built for *reading* filled PDFs into Markdown, not *writing back* into empty fillable template geometry (drops blank lines & empty graph boxes) |
| **PP-StructureV3 (PaddleOCR 3.0)** | Baidu PaddlePaddle (Mid-2025) | Lightweight (<100M) modular pipeline: layout + table + `PP-FormulaNet` + chart + reading order | OmniDocBench v1.5 **86.73 Overall** (`Text Edit = 0.073`, `Formula CDM = 85.79`, `Table TEDS = 81.68`; split reports ~0.145 EN / ~0.206 ZH edit dist.) | High throughput, <100M modular pipeline | Best open-source lightweight Chinese+English coordinate-preserving parser; exact cell boxes | Still content-centric: empty rows/cells in three-line physics tables (`三线表`), blank underlined answer prompts, and empty coordinate grids are not output as fillable geometric targets |
| **Surya + Marker** | Vik Paruchuri / Datalab (2024–2025) | Vision line/layout/OCR models (>90 languages) orchestrated into PDF-to-Markdown | OmniDocBench ~**71.3 Overall** (`Text Edit = 0.296` on v1.2/1.8 reports; newer commercial/pro releases not reported identically on v1.5) | Fast local CPU/light-GPU execution | Clean digital books/papers in 90+ languages | Historically weaker on dense Chinese handwritten notes, nested scientific tables, and empty form geometry |
| **Exam / HPTS Benchmarks** | **BNU-Exam-Dataset** (IEEE TPAMI); **ExamInkBench / ExamInk-Evo** (2026); ICDAR Chinese Exam Competitions; HPTS Review (MDPI Data) | End-to-end mixed printed-question + handwritten-answer benchmarks on real Chinese exams | Page-level line extraction + printed/handwritten separation + transcription (standardized public leaderboard across all engines not yet unified) | N/A (benchmarks) | Explicitly benchmark printed vs. handwritten separation under exam grids, overlapping strokes, and irregular baselines | Confirm that rigid printed-text OCR/DLA pipelines suffer sharp degradation when handwriting overlaps printed lines/formulas/boxes |

*(OmniDocBench v1.5 formula verified from OpenDataLab repository: $\text{Overall} = \frac{(1 - \text{Text Edit Distance})\times 100 + \text{Table TEDS} + \text{Formula CDM}}{3}$.)*

### 3.2 Four Unsolved Template-Parsing Gaps Specific to Chinese University Lab Reports

Even combining DocLayout-YOLO + PP-StructureV3 leaves **four structural blind spots** when a student uploads a blank Chinese university physics/chemistry/engineering lab report template (PDF or smartphone photo):

1. **Inline & Multi-Line Underlined Blanks (`实验名称：________  日期：____年__月__日`)**:
   - Standard layout detectors classify horizontal underlines either as decorative separators or merge them into a single `Text` bounding box.
   - OpenWriting needs exact **fillable baseline spans** `(x0_mm, x1_mm, baseline_y_mm, max_height_mm)` linked semantically to the preceding printed Chinese prompt (`姓名：`, `学号：`, `实验结论：`).
2. **Empty & Three-Line Scientific Data Tables (`三线表` & Nested Merged Headers)**:
   - Chinese physics lab tables frequently combine merged 2-row headers (physical quantity + SI unit) with 4–10 *completely empty* numeric data rows, or omit vertical interior borders (`三线表`).
   - Content-driven table recognizers often collapse empty rows or fail to infer column centers when cells contain zero text tokens; exact grid-line geometry (from native PDF vector paths + image projection) is required.
3. **Empty Graph-Paper / Coordinate-Plot Regions (`坐标纸` / `x-t` / `U-I` Axes)**:
   - Standard DLA labels an empty axis box or millimeter graph paper simply as `Figure` (or misses it as blank space).
   - Constrained scientific curve generation (`plot_compiler.py`) requires exact **physical axis origin `(x0_mm, y0_mm)`**, **axis lengths**, **tick pixel/mm positions**, and **numeric tick labels** so handwritten markers and GP-projected curves lock onto the template ticks within `<= 0.05 tick`.
4. **Printed vs. Handwritten Separation on Messy Casual Enrollment Photos**:
   - Student reference photos contain dark printed exam questions, blue/gray notebook ruling lines, overlapping handwritten characters, faint 2B pencil strokes, and cast smartphone shadows.
   - Hard early binarization destroys faint pencil strokes; naive RGB encoders leak printed font and paper background into the writer embedding. Continuous pixel-level soft modality segmentation (`handwriting`, `printed_text`, `ruling_grid`, `background`, `occlusion`) trained with counterfactual synthetic lab/homework composites directly solves this bottleneck.

---

## 4. Actionable Implications for OpenWriting

To achieve **unmistakable visual and structural superiority** over both commercial image generators (GPT Image, Nano Banana, Seedream — which drift on dense 300-char Chinese, corrupt printed tables, and fail personal style cloning) and TTF-jitter simulators (`handright` — which reuse identical glyphs with zero pen physics), we recommend closing the following concrete, prioritized gaps in our existing codebase.

### 4.1 Concrete Upgrades for `openwriting/renderer/`

| Priority | Target File | Current Status in Codebase | Concrete Gap to Close | Expected Visual & Quantitative Impact |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | `r2_kubelka_munk.py` | Surface normal map uses paper relief minus blurred tip indentation (`compute_surface_normal_map`). | Add **ink-meniscus positive height relief** (`+h_meniscus * D(u)`) for wet gel/ballpoint strokes so raised glossy ink rims catch crisp micro-specular highlights along stroke edges under angled light. | Authentic macro-level glossy gel/ballpoint ink dimension without washing out flat stroke interiors. |
| **P0** | `camera.py` | Smooth sine page curl + separate lighting-only horizontal fold shadow (`crease_mod`); uniform Gaussian PSF; no chromatic aberration; flat `desk_rgb_linear` margin. | (1) Couple a localized $C^1$ **geometric fold crease** into `_build_camera_sampling_grid` so printed table lines and handwritten strokes visibly bend together across the fold; (2) add subtle radial **lateral chromatic aberration** (0.3–0.7 px R/B corner shift) + radially varying corner PSF; (3) add optional soft cast phone/hand shadow & textured desk margin. | Eliminates the last subtle macro-zoom tells in `"photo"` mode; matches Doc3D-grade geometric-photometric coupling at <2.5 s/page. |
| **P1** | `r1_deposition.py` & `graphite.py` | Calibrated super-Gaussian profiles, 笔锋/顿笔 cues, 4 distinct pen models, Kubelka-Munk fix verified (`15/15` tests, black gel `sRGB ~24/255`). | **Empirical parameter calibration**: Collect 40–80 real macro scans/photos of Chinese 0.5 mm black/blue gel, ballpoint, fountain, and 2B pencil strokes on 80 gsm paper; fit `MaterialPosterior.params[24]` and per-pen baseline constants directly via differentiable R1/R2 LPIPS + edge-MTF loss. | Grounds physical parameters in measured real stationery instead of hand-tuned defaults; bridges sim-to-real gap for E05 enrollment. |
| **P1** | `compositor.py` | Clean warm-white blank paper (`_make_blank_paper_linear`) + world-space heightmap relief. | Add subtle **paper substrate variation** (low-frequency off-white paper tint unevenness + optional ultra-faint 1–2% reverse-side show-through ghosting in `"photo"` mode). | Breaks sterile flat-white digital look on full A4 lab reports. |
| **P2** | `pdf_export.py` | Vector-preserving overlay via `pymupdf` / `pypdf+reportlab`, with built-in exact-mm PDF 1.4 image fallback. | Add optional **vector-clipped / multi-page PDF batch export** (handling multi-page lab report PDFs where pages 1..K all receive transparent high-DPI handwriting overlays while preserving original PDF vector text/tables). | Production-ready multi-page university lab report PDF filling with crisp 600 DPI printable output. |

### 4.2 Concrete Upgrades for `openwriting/compiler/pdf_parser.py`

Auditing our current [pdf_parser.py](file:///home/dianrobot/openwriting/openwriting/compiler/pdf_parser.py) against Track 4 literature reveals five high-leverage gaps:

| Priority | Location in `pdf_parser.py` | Current Implementation | Concrete Gap to Close |
| :--- | :--- | :--- | :--- |
| **P0** | `_parse_pdf_with_pdfplumber` (`L74–L116`) | Only reads `page.extract_words()` and `page.find_tables()`. | Inspect native PDF vector primitives (`page.lines`, `page.rects`, `page.curves`) to extract exact millimeter **underlined blanks**, **three-line tables (`三线表`)**, and **vector coordinate axes/ticks** directly from digital lab-report PDFs with sub-0.1 mm accuracy! |
| **P0** | `parse_image_template` (`L329`) | Fixed global threshold `dark = gray < 0.75`. | Replace with **adaptive local illumination normalization** (morphological closing / Sauvola local thresholding, matching `enrollment/preprocess.py`) so photographed blank templates with desk shadows don't break line/table detection. |
| **P0** | `parse_image_template` (`L359–L408`) | Only flags full-width bands (`> 0.35 * w_mm`) as `"rule"` / `"fillable_line"`; inline blanks (`姓名：____ 学号：____`) are swallowed as `"printed_text"`. | Add **connected-component / morphological horizontal-line extraction** inside mixed text+underline lines to detect short inline blanks and attach each blank to its left-adjacent printed prompt label. |
| **P1** | `_detect_grid_table_regions` (`L204–L296`) & `TemplateRegion` (`L34`) | Declares `kind="plot_area"` at `L34`, but **never emits a `"plot_area"` region** anywhere in the file; table detector requires vertical borders (`len(v_pos) >= 2`). | Add (1) **`_detect_plot_area_regions`** detecting perpendicular L-shaped axes + regular tick marks / fine millimeter graph-paper grids with calibrated axis origin & tick spacing; (2) **three-line table (`三线表`)** support using horizontal rules + column-aligned header words when vertical borders are absent. |
| **P1** | `parse_template` (`L427–L470`) | Heuristic projection + `pdfplumber`/`pypdf` only. | Add an **optional pluggable neural DLA backend** (`DocLayout-YOLO` or `PP-StructureV3`, both lightweight & already compatible with our Colab stack) fused with our geometric blank-line/grid extractor so arbitrary messy real-world PDFs and photos parse reliably without sacrificing zero-dependency local fallback. |

---

## References (Primary Sources Verified)

1. **Park, S., Shin, S., Misra, V., Shin, D., Shin, U., Oh, J., & Jeon, H.-G.** (2026). *OnOff: Bridging Online and Offline Handwriting via Differentiable Physical Rendering*. ECCV 2026 / `arXiv:2608.03198`.
2. **Li, T.-M., Lukáč, M., Gharbi, M., & Ragan-Kelley, J.** (2020). *Differentiable Vector Graphics Rasterization for Editing and Learning (DiffVG)*. ACM Transactions on Graphics (SIGGRAPH Asia 2020).
3. **Chu, N. S. H., & Tai, C.-L.** (2005). *MoXi: Real-Time Ink Dispersion in Absorbent Paper*. ACM Transactions on Graphics (SIGGRAPH 2005).
4. **Sousa, M. C., & Buchanan, J. W.** (2000). *Observational Models of Graphite Pencil Materials*. Computer Graphics Forum, 19(1), 27–49 (building on Graphics Interface 1999).
5. **Strassmann, S.** (1986). *Hairy Brushes*. ACM SIGGRAPH Computer Graphics, 20(4), 225–232.
6. **Baxter, W., Scheib, V., Lin, M. C., & Manocha, D.** (2001). *DAB: Interactive Haptic Painting with 3D Virtual Brushes*. ACM SIGGRAPH 2001; and **Baxter, W., Wendt, J., & Lin, M. C.** (2004). *IMPaSTo: A Realistic, Interactive Model for Paint*. NPAR 2004.
7. **Mi, X., Tang, M., Xu, J., & Dong, J.** (2004). *Droplet Virtual Brush for Chinese Calligraphic Character Modeling*; **Xu, S., Lau, F. C. M., et al.** (2004). *e-Brush*. Graphical Models.
8. **Haase, C. S., & Meyer, G. W.** (1992). *Modeling Pigmented Materials for Realistic Image Synthesis*. ACM Transactions on Graphics, 11(4), 305–335.
9. **Curtis, C. J., Anderson, S. E., Seims, J. E., Fleischer, K. W., & Salesin, D. H.** (1997). *Computer-Generated Watercolor*. ACM SIGGRAPH 1997.
10. **Sochorová, Š., & Jamriška, O.** (2021). *Practical Pigment Mixing for Digital Painting (Mixbox)*. ACM Transactions on Graphics (SIGGRAPH 2021).
11. **Groleau, A., Chee, K. W., Larson, S., Maini, S., & Boarman, J.** (2023). *Augraphy: A Data Augmentation Library for Document Images*. ICDAR 2023.
12. **Ma, K., Shu, Z., Bai, X., Wang, J., & Samaras, D.** (2018). *DocUNet: Document Image Unwarping via a Stacked U-Net*. IEEE/CVF CVPR 2018.
13. **Das, S., Ma, K., Shu, Z., Samaras, D., & Shilkrot, R.** (2019). *DewarpNet: Single-Image Document Unwarping With Stacked 3D and 2D Regression Networks* (introducing **Doc3D**). IEEE/CVF ICCV 2019.
14. **Verhoeven, F., Magne, T., & Sorkine-Hornung, O.** (2023). *UVDoc: Neural Grid-based Document Unwarping*. ACM SIGGRAPH Asia 2023.
15. **Yu, F., Xie, Y., Wu, L., et al.** (2024). *DocReal: Robust Document Dewarping of Real-Life Images via Attention-Enhanced Control Point Prediction*. IEEE/CVF WACV 2024.
16. **Zhao, Z., et al.** (2024). *DocLayout-YOLO: Enhancing Document Layout Analysis through Diverse Synthetic Data and Global-to-Local Adaptive Perception*. `arXiv` 2024.
17. **OpenDataLab** (2024–2025). *MinerU (Magic-PDF)* & *OmniDocBench* (CVPR 2025).
18. **Baidu PaddlePaddle** (2025). *PaddleOCR 3.0 Technical Report / PP-StructureV3*. `arXiv` 2025.
19. **Huang, Y., Lv, T., Cui, L., Lu, Y., & Wei, F.** (2022). *LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking*. ACM Multimedia 2022.
20. **Paruchuri, V. / Datalab** (2024–2025). *Surya* & *Marker* Open-Source Document Parsing Toolkits.
21. **BNU-Exam-Dataset** (*Bridging the Gap in Exam Handwritten Text Recognition*, IEEE TPAMI); **ExamInkBench / ExamInk-Evo** (2026); *A Review of Handwritten and Printed Text Segmentation* (MDPI Data).
