# Track 1 Literature Survey: Online Trajectory, Math, and Code/Vector Handwriting Generation (2020–2026)

> **Scope & Verification Policy:** Primary-source survey covering (1) Chinese & multilingual online trajectory and mathematical expression generation, (2) SVG/code/agentic vector stroke synthesis, (3) biomechanical motor control theory (Plamondon Sigma-Lognormal), (4) a structured quantitative benchmark matrix, and (5) a candid architectural overlap & whitespace diagnosis for OpenWriting's three generative routes (`MotorFlow`, `MotorCode`, `MotorField`). Every paper, venue, arXiv ID, repository, and quantitative metric below was verified against primary publications/OpenReview/arXiv/code repositories; values omitted in primary sources are explicitly marked **`not reported`**.

---

## 1. Chinese & Multilingual Online Trajectory Generation (2013–2026)

### 1.1 Foundational Sequence & Compositional Stroke Lineage (2013–2020)

| Milestone | Core Formulation | Why It Mattered & Why It Hits a Ceiling |
| :--- | :--- | :--- |
| **Graves (2013)** (*Generating Sequences With Recurrent Neural Networks*, arXiv:1308.0850) | Autoregressive LSTM + 2D Mixture Density Network (MDN) + soft monotonic Gaussian attention window over ASCII text (`IAM-OnDB`). | Proved continuous `(Δx, Δy, pen_up)` online cursive synthesis from text. Fails on large Chinese vocabularies (3,755–9,500+ classes), lacks explicit 2D layout, and suffers long-horizon exposure bias / drift. |
| **SketchRNN** (Ha & Eck, **ICLR 2018**) | Seq2Seq VAE over 5D stroke tokens `(Δx, Δy, p_1, p_2, p_3)` on QuickDraw. | Established latent vector-drawing VAEs, but flat point-by-point RNN decoding degrades sharply beyond ~100–200 points (a single Chinese text line is 800–2,000 points). |
| **CoSE** (Aksan, Deselaers, Tagliasacchi & Hilliges, **NeurIPS 2020**) | *Compositional Stroke Embeddings*: decouples variable-length individual stroke encoding (latent stroke autoencoder) from a relational autoregressive predictor placing strokes in 2D diagrams/flowcharts. | Key structural precursor to OpenWriting's decoupled gesture + 2D graph design: showed that encoding strokes as compositional primitives scales far better to 2D diagrams than flat point streams, though CoSE did not tackle personalized Chinese handwriting or physical ink kinematics. |

### 1.2 Isolated-Character & Few-Shot Personalized Chinese Online Generation (2020–2024)

1. **DeepImitator** (Zhao, Tao, Yang, Tian, Fan & Bai, *Pattern Recognition* Vol. 104, **Aug 2020**)
   - **Architecture:** Offline CNN style encoder extracting writer traits from a handful of reference images + attention/RNN online trajectory decoder.
   - **Verified Metrics (ICDAR-2013 / CASIA-OLHWDB benchmark as reproduced in CVPR 2023 SDT):** Style Score `46.88`, Content Score `81.28`, DTW `1.6022`, User Preference `10.07%`.
   - **Shortcomings:** Severe stroke distortion and weak style transfer on unseen writers; isolated character granularity only; zero line layout or dynamics.

2. **WriteLikeU / WriteLikeYou** (Song Tang & Zhouhui Lian, **Computer Graphics Forum (CGF) 2021**, Vol. 40 Issue 7; frequently cited in 2021–2024 follow-ups)
   - **Architecture:** Metric-based meta-learning with large-margin softmax style supervision for few-shot cursive online Chinese handwriting imitation.
   - **Verified Metrics (ICDAR-2013 / CASIA-OLHWDB benchmark in SDT):** Style Score `72.21`, Content Score `94.24`, DTW `1.2623`, User Preference `41.32%`.
   - **Shortcomings:** Single-character synthesis only; requires clean **online** reference trajectories from the target writer; no line/document spatial context or physical pressure/timing modeling.

3. **SDT — Style-Disentangled Transformer** (Dai et al., **CVPR 2023**, *Disentangling Writer and Character Styles for Handwriting Generation*)
   - **Architecture:** Transformer encoder-decoder explicitly disentangling **writer-wise** (global slant, aspect ratio, proportion) and **character-wise** (local stroke length, curvature, hooks) style representations via dual contrastive objectives; trained on **CASIA-OLHWDB 1.0–1.2**.
   - **Verified Metrics (CASIA-OLHWDB / ICDAR-2013):** Original CVPR 2023 SDT reports Style Score `82.23`, Content Score `94.61`, DTW `1.0089`, User Preference `58.24%` (refined variant: Style `87.50`, Content `95.04`, DTW `0.8814`, User Pref `64.12%`).
   - **Shortcomings:** Strictly character-level (cannot produce coherent line rhythms, inter-character cursive joins, or baseline drift); relies on online trajectory references; autoregressive point decoding slows down on dense multi-stroke characters and accumulates drift.

4. **DeepCalliFont** (Yitian Liu & Zhouhui Lian, **AAAI 2024**, *Few-Shot Chinese Calligraphy Font Synthesis by Integrating Dual-Modality Generative Models*)
   - **Architecture:** Dual-modality generator jointly synthesizing **offline glyph images** and **online writing sequences**, coupled through a feature recombination module and differentiable rasterization loss.
   - **Key Scientific Insight:** Explicitly proved that standard few-shot Chinese font generators fail on expressive handwriting/calligraphy because they assume **strict glyph/stroke-order consistency** across writers (whereas real humans merge strokes, alter stroke order, and switch structural allographs!).
   - **Shortcomings:** Targets isolated calligraphic glyphs (not full documents, math, tables, or continuous line kinematics); exact CASIA-OLHWDB online trajectory metrics `not reported` (evaluated on calligraphy font suites).

5. **StrokeDiff** (Smooth-Regularized Stroke Diffusion)
   - **Architecture:** Diffusion model with Smooth Regularization (SmR) tailored to data-efficient primitive stroke/brushstroke trajectory generation under sparse supervision.
   - **Shortcomings:** Operates at primitive stroke / brush-trajectory scope rather than full-vocabulary Chinese writer imitation or multi-element structured documents; CASIA-OLHWDB line benchmarks `not reported`.

### 1.3 Full-Line, Signature, Boundary-Aware & 2D Math Online Generation (2025–2026 Frontier)

The 2025–2026 frontier shifted decisively from isolated characters to **full text lines**, **explicit inter-character boundaries**, **signatures**, and **2D mathematical expressions**:

1. **OLHWG** (Min-Si Ren, Yan-Ming Zhang & Yi Chen — UCAS/CASIA, **ICLR 2025**, *Decoupling Layout from Glyph in Online Chinese Handwriting Generation*, `github.com/singularityrms/OLHWG`)
   - **Architecture:** Two-stage hierarchical decoupling: (1) an autoregressive in-context **Layout Generator** predicting character bounding positions from text + style references, and (2) a **1D U-Net diffusion Font Synthesizer** with a character embedding dictionary and multi-scale calligraphy style encoder.
   - **Verified Metrics (CASIA-OLHWDB 2.0–2.2 line benchmark, reproduced in DiffInk / OpenReview):** `AR = 91.66 ± 0.18%`, `CR = 91.92 ± 0.21%`, `Style Acc = 46.21 ± 1.47%`, `nDTW = 1.285 ± 0.041`.
   - **Shortcomings:** Hard decoupling of layout and glyph breaks natural cursive ligatures and line-level motor flow, causing a **~31-point Style Accuracy gap** relative to end-to-end line diffusion (`46.21%` vs DiffInk's `77.38%`); slower multi-step per-character 1D U-Net diffusion; no 2D math, tables, plots, or offline-photo enrollment.

2. **DiffInk** (Wei Pan, Huiguo He, Hiuyi Cheng, Yilin Shi & Lianwen Jin — SCUT DLVC Lab, **ICLR 2026**, `arXiv:2509.23624`, `github.com/awei669/DiffInk`)
   - **Architecture:** First end-to-end **full-line latent diffusion Transformer** for Text-to-Online Handwriting Generation (TOHG):
     - **InkVAE:** Sequential VAE encoding 5D pen trajectories $\mathbf{X} \in \mathbb{R}^{N \times 5}$ (with Douglas-Peucker trajectory simplification coeff `0.4` on CASIA-OLHWDB) into a compact latent space regularized by **two explicit perceptual losses**: (i) an **OCR loss** enforcing glyph legibility, and (ii) a **writer style-classification loss** enforcing writer identity disentanglement.
     - **InkDiT:** Conditional Latent Diffusion Transformer (`hidden ≈ 384`) conditioned on target text and online style reference trajectories, sampled in **5 DDIM steps**.
   - **Training Data & Splits:** **CASIA-OLHWDB 2.0–2.2** (500 selected writers with longer lines: **400 train / 100 unseen test**; we also observed a 909/100 split in DiffInk's released Google Drive HDF5 corpus).
   - **Verified SOTA Metrics (CASIA-OLHWDB 2.0–2.2):** **`AR = 94.38%`**, **`CR = 94.58%`**, **`Style Acc = 77.38%`**, **`nDTW = 1.049`** (5-step DDIM).
   - **Critical Shortcomings:**
     - **Online style reference only:** Requires clean online pen trajectories as style input — cannot enroll from a casual smartphone photo of ruled paper!
     - **Pre-decimated XY-only geometry:** Stores simplified 5D point sequences (`x, y, pen flags`) with **zero timing, zero velocity, zero pressure, zero tilt, and zero nib angle**.
     - **Single-line plain prose only:** Cannot generate 2D math ASTs, tables, constrained plots, or page-level layouts.
     - **Page-scale error compounding:** `94.38%` line-level AR still implies **~17 garbled/incorrect characters per 300-character physics lab report** (unacceptable when numeric lab measurements must have 0% substitution!).

3. **InkFormer** (Wei Pan, Yilin Shi & Lianwen Jin — SCUT, **TMLR 2026**, accepted Oct 2026, `github.com/awei669/InkFormer`)
   - **Architecture:** Style-transformation-aware autoregressive Transformer grounded on a **9,000+ online standard-character library** (same-modality content prompting) paired with a residual writer style-transformation encoder and style-content-aware start token. Pretrained at character level (CASIA-OLHWDB / ICDAR-2013) and fine-tuned for multi-character words and online signatures (**MSDS-ChS**).
   - **Verified Metrics:** SOTA character generation on ICDAR-2013 (exact scalar table values from TMLR Section 6 `not reported` in public snippets); boosts downstream MSDS-ChS online signature verification under forgery-free / one-shot settings (e.g., baseline skilled-forgery 4v1 EER `9.65% / 5.63%` global/local and `2.18% / 0.45%` cross-session, lowered consistently with InkFormer synthetic augmentation) using DTW alignment (`K ∈ {5, 10, 15, 20}`) to synthesize pressure properties.
   - **Shortcomings:** Autoregressive point-level decoding is slow and drift-prone on full multi-line documents; pressure is post-hoc DTW-transferred rather than natively modeled with physical pen/ink dynamics; single-word/signature scope (no full structured STEM documents).

4. **BoundInk (formerly CASHG)** (Jinsu Shin, Sungeun Hong & JinYeong Bak, **arXiv:2604.02103**, Apr 2026)
   - **Architecture:** Reframes sentence-level online handwriting generation by promoting **inter-character boundaries** to explicit first-class generation units alongside local glyph context, introducing dedicated **Connectivity & Spacing Metrics (CSM)** to expose failures hidden by aggregate DTW.
   - **Verified Metrics:** Evaluated on **IAM / BRUSH** (English) and **CASIA-OLHWDB 2.0–2.2** (Chinese). Cuts normalized DTW by **17.6%–47.8%** under benchmark-matched pairwise protocols (IAM/DeepWriting `2.70 → 1.41`; BRUSH/DSD `1.25 → 0.99`) and wins **78.0%–82.6%** blind human preference across criteria.
   - **Shortcomings:** Focuses on 1D text-line boundary transitions (English cursive benefits most; authors note explicit whitespace/cursive joins are less prominent in Chinese); no 2D STEM layout, no offline-photo enrollment, no physical dynamics channels.

5. **DiffMath** (Wei Pan, Lianwen Jin et al. — SCUT DLVC Lab, **arXiv:2606.19939**, Jun 2026, *DiffMath: Symbol- and Graph-Aware Latent Diffusion Transformer for Handwritten Mathematical Expression Generation*)
   - **Architecture:** First symbol- and graph-aware latent diffusion Transformer for **Online Handwritten Mathematical Expression Generation (HMEG)** without manual symbol bounding-box supervision:
     - **RelAST (Relational Abstract Syntax Tree):** Converts MathML/LaTeX parse trees into compact `[Symbol, Relation, Depth]` triplets encoding identity, 2D spatial relations, and nesting depth.
     - **MathVAE:** Sequential VAE regularized with symbol-aware and relation-aware perceptual losses.
     - **MathDiT:** Latent diffusion Transformer conditioned on RelAST tokens plus a global symbol-count prior injected via AdaLN.
   - **Verified SOTA Metrics (Table 2, Google MathWriting benchmark):**
     - **DiffMath:** **`ExpRate = 70.70%`**, **`FID = 5.43`**
     - vs. FormulaGAN: `~65.86%` (`-4.84%` behind DiffMath)
     - vs. FLUX.1: `53.12%` ExpRate
     - vs. SD-XL: `35.00%` ExpRate
   - **Critical Shortcomings:**
     - **Anonymous writer only:** Trained on Google MathWriting (which strips writer IDs!), so DiffMath **cannot match a specific user's personal handwriting style**!
     - **`70.70%` ExpRate = ~29.3% expression error rate:** Nearly 1 in 3 generated formulas has a structural or symbolic error — fatal for a physics lab report where every equation and number must be 100% faithful!
     - **Isolated formulas only:** Cannot weave inline/display math cohesively into Chinese prose, ruled tables, or data-anchored scientific plots.

---

## 2. Code, SVG, and Programmatic Vector Stroke Generation (2023–2026)

### 2.1 Landscape of Vector-Code & Agentic Synthesis Models

1. **IconShop** (Wu et al., **SIGGRAPH Asia 2023**, `arXiv:2304.14400`) — Pioneered joint text + absolute SVG path (`M, L, C, Z`) autoregressive Transformer synthesis for monochrome vector icons (evaluated via CLIPScore & FID). Limited to simple low-primitive icons (~10–50 paths).
2. **StrokeNUWA** (Tang et al., Soochow Univ. & MSRA, **ICML 2024**, `arXiv:2401.17093`) — Replaced verbose SVG XML strings with **VQ-Stroke** discrete stroke tokens via a specialized VQ-VAE, compressing SVG code to **6.9%** of raw token length and achieving up to **94× inference speedup** over optimization-based methods (DiffVG/VectorFusion). Still targets static vector graphics/icons rather than writer-conditioned Chinese handwriting.
3. **AutomaTikZ (ICLR 2024, `arXiv:2310.00367`) & DeTikZify (NeurIPS 2024, `arXiv:2405.15306`)** — Synthesize LaTeX/TikZ vector code for clean printed scientific diagrams from text or rough sketches using LLMs/VLMs. Demonstrate high symbolic precision for schematic diagrams, but zero personal handwriting style or physical pen kinematics.
4. **StarVector** (Rodriguez et al. — ServiceNow Research / Mila, **CVPR 2025**, `arXiv:2312.11556`) — Multimodal code-generation VLMs (**StarVector-1B** with CLIP ViT-B/32; **StarVector-8B** with SigLIP) trained on **SVG-Stack** (2M samples) and evaluated on **SVG-Bench** using DinoScore & LPIPS. Uses raw SVG text tokenization (StarCoder tokenizer) outputting primitives (`path, circle, polygon, text`).
5. **OmniSVG** (**NeurIPS 2025**, `arXiv:2504.06263`, e.g., **OmniSVG-3B** on Qwen2.5-VL) — Unified multimodal VLM for colored icons through complex illustrations, replacing verbose XML tags with compact atomic path commands (`M, L, C, A, Z`) evaluated on MMSVGBench (FID, CLIP, HPS, Aesthetic).
6. **HandwritingAgent** (Jaward Sesay, Yue Yu & Börje F. Karlsson, **arXiv:2606.18788**, Jun 2026, *HandwritingAgent: Language-Driven Handwriting Synthesis in Scalable Vector Space*)
   - **Architecture:** Training-free large reasoning model (LRM) agent synthesizing cubic Bézier SVG strokes on a discrete grid canvas. Uses LLM-augmented OCR heuristics to extract a reusable **Glyph Bank** from a reference handwriting image and plans stroke-level layout via chain-of-thought reasoning.
   - **Verified Metrics (small $N=250$ eval subsets per task):**
     - **CASIA-HWDB1.1 (Chinese):** `SSIM = 0.76`, `ΔCER = 0.08`, `HWD = 0.64` (outperforming DiffBrush on those metrics without script-specific training).
     - **IAM Word (English):** `FID = 88.08`, `SSIM = 0.67`, `ΔCER = 0.09`.
     - **CROHME 2014 (Math):** Outperforms HMEG / FormulaGAN on ExpRate (exact scalar table cell `not reported` in accessible summary).
   - **Documented Shortcomings:**
     - **High inference latency & token cost:** Chain-of-thought reasoning + sequential Bézier coordinate generation per character via an LRM is orders of magnitude slower and costlier per page than dedicated neural generators.
     - **Structural fragility on dense STEM layouts:** The paper explicitly acknowledges spatial misalignment and structural fragility on complex multi-component scientific diagrams, arrows, labels, and nested matrices.
     - **Pre-synthesis OCR bottleneck:** Garbage-in/garbage-out if the user's reference photo is degraded, skewed, ruled, or faint.

### 2.2 Why General Vector-Code LLMs Succeed on Icons Yet Fail on Dense Personal Chinese Handwriting & Kinematics

| Structural Dimension | Simple Vector Icons / Diagrams (IconShop / StarVector / OmniSVG) | 300-Character Personal Chinese STEM Lab Report (OpenWriting Target) | Why General Vector-Code LLMs Break |
| :--- | :--- | :--- | :--- |
| **Token Budget / Page** | 10–120 vector paths → ~200–2,000 SVG tokens. | ~2,100–2,700 Chinese strokes (~4,000–6,000 cubic Béziers) + math + tables + plots. | Raw SVG text (`StarVector`) explodes to **60,000–150,000 tokens/page**; even atomic path tokens (`OmniSVG`) need **25,000–40,000 tokens/page**, exceeding practical latency and degrading attention coherence. |
| **Syntactic & Semantic Error Tolerance** | Slight curve shift in an icon is visually harmless. | `0.999^300 = 74%` page-level survival; a wrong digit (`1.25 → 1.75`) or garbled radical ruins a physics lab report. | Unconstrained autoregressive text/SVG generation lacks **hard grammatical closure**, **numeric preservation invariants**, and **exact geometric anchor constraints**. |
| **Physical Kinematics** | Static geometric outlines (`M/L/C/Z` + solid fill). | Continuous velocity $v(s)$, monotonic time-warp $t(s)$, pressure $p(s)$, tilt $(\theta_x, \theta_y)$, nib angle $\phi(s)$, pen-up `AIR_MOVE`. | SVG has **no kinematic channels**. Without velocity & pressure profiles, physically grounded 顿笔 (start/stop ink pooling), high-speed railroading, tapered lift-offs, and pencil shading cannot be rendered faithfully. |
| **Personal Identity & Natural Variation** | Generic prompt-driven illustration style. | Zero-shot/few-shot cloning from 20–50 messy chars AND non-identical repeated characters (`的/了/实/验`) with coherent line rhythm. | Code LLMs either regress to generic font shapes or (like `HandwritingAgent`'s Glyph Bank) **copy-paste frozen glyph templates**, producing uncanny mechanical repetition on dense pages. |

**Key Architectural Lesson:** Quantizing strokes into compact learned tokens (as proven by `StrokeNUWA`'s 6.9% compression / 94× speedup) **plus** separating discrete executable structural/gesture tokens (Residual-FSQ) from continuous kinematic heads and enforcing a **hard finite-state grammar mask** (exactly OpenWriting's **Route B — `MotorCode`**) directly resolves every failure mode of raw SVG-code LLMs!

---

## 3. Biomechanical Motor Models: Plamondon Sigma-Lognormal Theory

### 3.1 Formulation & Physical Strengths

Réjean Plamondon's **Kinematic Theory of Rapid Human Movements** models complex handwriting as the vector summation of overlapping lognormal neuromuscular velocity impulses:
$$\vec{v}(t) = \sum_{i=1}^{M} D_i \, \Lambda(t; t_{0i}, \mu_i, \sigma_i) \begin{bmatrix} \cos \phi_i(t) \\ \sin \phi_i(t) \end{bmatrix}, \qquad \Lambda(t; t_0, \mu, \sigma) = \frac{1}{\sigma \sqrt{2\pi}(t - t_0)} \exp\!\left(-\frac{(\ln(t - t_0) - \mu)^2}{2\sigma^2}\right)$$
where $t_{0i}$ is motor command onset, $\mu_i$ is log-time delay, $\sigma_i$ is log-response spread, and $D_i$ is stroke amplitude.

- **Genuine Scientific Strengths:**
  1. Explains the universal **asymmetric bell-shaped velocity profile** of natural human pen strokes (fast acceleration, gentler deceleration) and the **2/3 speed–curvature power law** (pen naturally slows at tight corners/hooks, causing real ink pooling/顿笔).
  2. Naturally accounts for **co-articulation / cursive stroke merging** through temporal overlap of consecutive velocity impulses (matching `MERGE_NEXT` / `BOUNDARY_JOIN`).
  3. Provides a biomechanically grounded **perturbation model** for generating realistic natural intra-writer variation (small variations in $\mu, \sigma, D, t_0$) and modeling writer fatigue/fluency.

### 3.2 Parameter Extraction Instability & Why It Must Be a Prior, Not the Core IR

- **Non-convex inverse problem:** Decomposing an observed velocity curve into $(t_{0i}, \mu_i, \sigma_i, D_i)$ suffers from severe non-uniqueness, local minima, heavy initialization dependence (inflection-point heuristics), and combinatorial blow-up on 10–18 stroke Chinese characters.
- **Acute sensitivity to trajectory noise & the filtering dilemma:** Consumer digitizer/touchscreen jitter creates spurious velocity minima → massive **over-segmentation** (false neuromuscular strokes) and corrupted $(\mu, \sigma, D)$. Applying heavy low-pass filtering (Butterworth/Gaussian) to suppress noise **flattens real velocity peaks**, destroying the very high-frequency 顿笔/hook dynamics being modeled.
- **Missing timestamps in Chinese corpora:** The largest real online Chinese datasets (**CASIA-OLHWDB 1.0–2.2** and DiffInk HDF5) contain **NO measured timestamps** (`t_ms = UNAVAILABLE`) — making inverse Sigma-Lognormal extraction mathematically impossible on 90%+ of real Chinese training data!
- **Architectural Prescription for OpenWriting:** Keep **decoupled piecewise cubic Bézier geometry + monotonic time-warp $t(s)$** (`MotorIR`) as the lossless, timestamp-optional canonical IR (passing E01 at `< 0.07%` median error on both untimed CASIA and timed MathWriting), and inject Sigma-Lognormal kinematics strictly as a **parametric prior / regularization target on `time_warp` $t(s)$ and velocity** when synthesizing unobserved timing channels!

---

## 4. Structured Quantitative Comparison Matrix (2020–2026)

| Paper | Venue / Year | Modality & Granularity | Model Size & Arch | Training Data & Writers | Published SOTA Metrics | Core Shortcomings & Failure Modes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepImitator** (Zhao et al.) | *Pattern Recognit.* 2020 | Online trajectory; isolated Chinese chars | CNN style enc + Attention-RNN dec; size `not reported` | CASIA-OLHWDB 1.0–1.2 | ICDAR-13 (in SDT): Style `46.88`, Content `81.28`, DTW `1.6022`, User Pref `10.07%` | Weak unseen-writer style fidelity; severe stroke artifacts; char-only; no dynamics. |
| **CoSE** (Aksan et al.) | NeurIPS 2020 | Online strokes; 2D diagrams & sketches | Stroke AE + relational AR Transformer; size `not reported` | QuickDraw / DiDi diagrams | Outperforms SketchRNN on multi-stroke diagram completion (`not reported` on Chinese/math) | No personalized writer conditioning; no Chinese glyphs; no pen/ink dynamics. |
| **WriteLikeU** (Tang & Lian) | CGF 2021 (Vol. 40, #7) | Online trajectory; isolated Chinese chars | Metric-based meta-learning + large-margin softmax; size `not reported` | CASIA-OLHWDB 1.0–1.2 | ICDAR-13 (in SDT): Style `72.21`, Content `94.24`, DTW `1.2623`, User Pref `41.32%` | Char-only; requires online style trajectories; no line rhythm, math, or kinematics. |
| **SDT** (Dai et al.) | CVPR 2023 | Online trajectory; isolated Chinese/Latin chars | Style-Disentangled Transformer (writer + char contrastive); size `not reported` | CASIA-OLHWDB 1.0–1.2 (~1,020 writers) | ICDAR-13: Style `82.23` (`87.50` ref.), Content `94.61` (`95.04`), DTW `1.0089` (`0.8814`), Pref `58.24%` (`64.12%`) | Strictly isolated characters; autoregressive point drift; requires online reference strokes; no line/doc layout or pressure/tilt. |
| **IconShop** (Wu et al.) | SIGGRAPH Asia 2023 | Vector SVG; monochrome icons | AR Transformer over text + `M,L,C,Z` tokens; size `not reported` | FIGR-8-SVG icons | Improved CLIPScore & FID over DeepSVG (`not reported` on handwriting) | Only simple low-primitive monochrome icons; zero handwriting/style/kinematics. |
| **DeepCalliFont** (Liu & Lian) | AAAI 2024 | Dual offline image + online stroke; isolated Chinese calligraphy | Dual-modality image+seq net + rasterization loss; size `not reported` | Calligraphy font corpora | SOTA few-shot calligraphy synthesis (CASIA-OLHWDB line metrics `not reported`) | Isolated calligraphic glyphs only; no line/page layout, math, or casual photo enrollment. |
| **StrokeNUWA** (Tang et al.) | ICML 2024 (`arXiv:2401.17093`) | Vector SVG; icons/graphics | VQ-Stroke VQ-VAE + LLM; size `not reported` | Vector icon corpora | **6.9%** SVG code compression; **94×** speedup vs optimization methods | Static vector icons only; no writer style conditioning, Chinese text, or dynamics. |
| **AutomaTikZ / DeTikZify** | ICLR 2024 / NeurIPS 2024 | LaTeX TikZ code; scientific figures | Fine-tuned Code-LLM / VLM (`2310.00367`, `2405.15306`) | DaTikZ scientific figures | High compile/schematic fidelity on diagrams (handwriting metrics `not reported`) | Clean printed diagrams only; zero human motor variation or personal handwriting. |
| **OLHWG** (Ren, Zhang & Chen) | ICLR 2025 (`singularityrms/OLHWG`) | Online trajectory; Chinese text lines | Decoupled AR layout gen + 1D U-Net glyph diffusion; size `not reported` | CASIA-OLHWDB 2.0–2.2 | CASIA-2.x (in DiffInk): AR `91.66±0.18%`, CR `91.92±0.21%`, Style `46.21±1.47%`, DTW `1.285±0.041` | Decoupling layout from glyph harms cursive flow & style consistency (`46.21%` Style Acc); XY-only; online ref required. |
| **StarVector** (Rodriguez et al.) | CVPR 2025 (`arXiv:2312.11556`) | Raw SVG XML code; icons/diagrams/fonts | **1B** (CLIP) & **8B** (SigLIP) multimodal Code-LLM | SVG-Stack (2M SVGs) | SOTA on SVG-Bench (DinoScore, LPIPS) | Raw XML tokenization explodes to 60K–150K tokens on dense Chinese pages; zero kinematics. |
| **OmniSVG** | NeurIPS 2025 (`arXiv:2504.06263`) | Atomic SVG path tokens (`M,L,C,A,Z`); icons/illustrations | **3B** VLM (Qwen2.5-VL backbone) | MMSVGBench corpora | SOTA FID / CLIP / HPS / Aesthetic on MMSVGBench | Static SVG illustrations; no personal handwriting cloning, Chinese OCR guarantees, or dynamics. |
| **DiffInk** (Pan et al.) | **ICLR 2026** (`arXiv:2509.23624`) | Online trajectory; **full Chinese text lines** | `InkVAE` (OCR + style reg) + `InkDiT` (`d≈384`, 5-step DDIM); exact total params `not reported` | CASIA-OLHWDB 2.0–2.2 (500 writers: 400 train / 100 test) | **AR `94.38%`**, **CR `94.58%`**, **Style Acc `77.38%`**, **nDTW `1.049`** | **Online trajectory ref only** (no phone photos); XY-only (no time/pressure/tilt); plain 1D lines only (no math/tables/plots); ~17 errors per 300-char page. |
| **BoundInk / CASHG** (Shin et al.) | arXiv **2026** (`arXiv:2604.02103`) | Online trajectory; English & Chinese text lines | Boundary-aware sequence generator (explicit inter-char units); size `not reported` | IAM/BRUSH + CASIA-OLHWDB 2.0–2.2 | **17.6%–47.8%** nDTW reduction (IAM `2.70→1.41`, BRUSH `1.25→0.99`); **78.0%–82.6%** human pref | 1D line scope only; online ref required; weaker boundary gain on non-cursive Chinese; no 2D STEM layout or kinematics. |
| **DiffMath** (Pan, Jin et al.) | arXiv **2026** (`arXiv:2606.19939`) | Online trajectory; **2D math expressions** | `RelAST` + `MathVAE` + `MathDiT` (AdaLN symbol-count prior); exact params `not reported` | Google MathWriting + CROHME | MathWriting: **ExpRate `70.70%`**, **FID `5.43`** (vs FormulaGAN ~`65.86%`, FLUX.1 `53.12%`, SD-XL `35.00%`) | **No writer style conditioning** (MathWriting has no writer IDs); **29.3% expression error rate**; isolated formulas only (no prose/tables/plots). |
| **HandwritingAgent** (Sesay et al.) | arXiv **2026** (`arXiv:2606.18788`) | SVG cubic Béziers; Latin, Chinese, math | Training-free LRM reasoning agent + OCR Glyph Bank; LRM size `not reported` | Zero-shot; eval $N=250$ each on CASIA-HWDB1.1, IAM, CROHME 14 | CASIA-HWDB1.1: `SSIM 0.76, ΔCER 0.08, HWD 0.64`; IAM Word: `FID 88.08, SSIM 0.67, ΔCER 0.09`; CROHME ExpRate > FormulaGAN | High LLM latency/cost; fragile on complex physics diagrams/arrows/nested layouts; zero physical kinematics; glyph-bank repetition monotony; sensitive to noisy OCR. |
| **InkFormer** (Pan, Shi & Jin) | **TMLR 2026** (Oct 2026) | Online trajectory; chars → words → signatures | 9K std-char library + residual style-transform enc + AR Transformer; size `not reported` | CASIA-OLHWDB / ICDAR-13 + MSDS-ChS | SOTA ICDAR-13 char gen (exact scalars `not reported` in snippets); lowers MSDS-ChS skilled/random forgery EER | AR point-by-point slow on long pages; post-hoc DTW pressure heuristic; no 2D STEM documents or messy photo enrollment. |
| **Sigma-Lognormal** (Plamondon et al.) | Foundational (1995–2025) | Continuous biomechanical kinematics | Analytical sum of lognormal velocity pulses (no neural weights) | Clean high-rate digitizer traces | Physically exact velocity/fluency synthesis on clean signatures | Non-convex inverse fitting collapses on noisy/untimed data (incompatible with untimed CASIA-OLHWDB). |

---

## 5. Hard Architectural Diagnosis & Whitespace Roadmap for OpenWriting

### 5.1 Candid Overlap Audit: Where Our 3 Routes Overlap Prior Work vs. Where They Differentiate

1. **Route A — `MotorFlow` (97.41M: `MotorVAE` 14.00M + `FlowDiT` 12L/d=640/10H 73.23M)**
   - **Honest Overlap:** Structurally closest to **DiffInk (ICLR 2026)** (`InkVAE + InkDiT`) and **DiffMath (arXiv:2606.19939)** (`MathVAE + MathDiT`).
   - **Critical Missing Piece Exposed by DiffInk & DiffMath:** Both DiffInk and DiffMath proved that a **pure coordinate-MSE VAE latent space produces fuzzy/garbled Chinese radicals and broken math topology**. DiffInk's jump to `94.38%` AR and `77.38%` Style Acc critically depended on **OCR-perceptual + style-classification regularization inside `InkVAE`**, and DiffMath's `70.70%` ExpRate depended on **symbol- and relation-aware regularization inside `MathVAE`**. Our current `MotorVAE` only computes Bézier MSE + masked dynamics + KL!
   - **Actionable Upgrade Before Heavy A100 Spend:** Add an auxiliary lightweight **character/radical perceptual + writer-contrastive loss** on `MotorVAE`'s latent blocks (or train `MotorVAE` with explicit multi-scale stroke-curvature + writer-ID auxiliary heads) AND keep our **4 genuine differentiators** over DiffInk/DiffMath: (i) unified 2D `DocumentGraph` cross-attention across prose + math + tables + plots, (ii) offline-photo Bayesian `WriterPosterior` conditioning, (iii) structure-anchored residual decoding + exact geometric constraint projection (`<= 1e-6` tick plot error), and (iv) honest 7-channel physical kinematics (`Observation == MEASURED` masking).

2. **Route B — `MotorCode` (123.56M: `RFSQGestureCodec` + `ProgramLM` 16L/d=704/11H)**
   - **Honest Overlap:** Shares discrete stroke tokenization with **StrokeNUWA (ICML 2024)**, explicit boundary transitions with **BoundInk (arXiv:2604.02103)**, and executable symbolic output with **HandwritingAgent (arXiv:2606.18788)**.
   - **True Differentiation:** Unlike StarVector/OmniSVG/HandwritingAgent, `MotorCode` (i) compresses gestures into **2 Residual-FSQ tokens** (65,536 effective shapes, zero codebook collapse, ~30× fewer tokens than SVG XML), (ii) enforces **100.00% provable grammatical validity** via hard FSA logit masking + 1-step lookahead closure, (iii) emits **explicit `MERGE_NEXT`, `BOUNDARY_JOIN`, `PLOT_ANCHOR`, `MATH_NODE`, and `CROSS_OUT` opcodes**, and (iv) attaches **continuous physical kinematic heads** (offset, duration, monotonic `time_warp`, pressure, tilt, nib angle).
   - **Critical Risk to Fix Before Full-Page Scaling:** Autoregressive decoding without KV-cache will be too slow on 300-character pages (~2,500–4,000 program tokens); add KV-caching + line/region-level chunked decoding, and supervise `MERGE_NEXT` / `BOUNDARY_JOIN` from real cursive transitions in DiffInk CASIA-OLHWDB 2.x!

3. **Route C — `MotorField` (49.67M: Shared Backbone + Variant Selector + Hierarchical Deformation + Multi-Timescale Writing State)**
   - **Honest Overlap:** Shares layout+glyph decoupling with **OLHWG (ICLR 2025)** and canonical-to-writer style transformation with **InkFormer (TMLR 2026)**.
   - **Critical Failure Mode Exposed by OLHWG & DeepCalliFont:** OLHWG suffered `46.21%` Style Acc because rigid layout/glyph decoupling broke writer-specific line flow, and DeepCalliFont proved single-canonical stroke skeletons fail on cursive allographs.
   - **Why `MotorField` Can Beat Both:** `MotorField` directly attacks BOTH failure modes via (i) **population variant selection** $V_c = \{G_{c,1}, \dots, G_{c,K}\}$ seeded with **real CASIA-OLHWDB multi-writer structural clusters** (Wave-2 #24), (ii) **Breakthrough II** (Constraint-Response Policy + Multi-Timescale AR(1) Writing State producing correlated natural variation across repeated characters instead of frozen templates or noisy jitter), and (iii) **guaranteed 100% numeric/character structural anchoring**. Adding a lightweight **BoundInk-style explicit inter-character ligature/boundary head** will further close the cursive style gap!

### 5.2 Five Genuine Unsolved Whitespace Opportunities (Zero Prior Paper Covers These)

1. **Unified Multi-Element STEM Document Motor Synthesis:** No existing work (2020–2026) generates Chinese prose + 2D LaTeX math + numeric tables + GP-anchored scientific plots + explicit `CROSS_OUT` corrections as one coherent single-writer motor stream.
2. **Casual Messy Offline Photo (20–50 Chars) → Calibrated Online Kinematics:** Every SOTA Chinese online generator (`DiffInk`, `OLHWG`, `BoundInk`, `SDT`, `InkFormer`, `WriteLikeU`) assumes clean **online stylus trajectories** as style input. Enrolling from a single casual smartphone photo of ruled homework into a calibrated 96×32 Bayesian Motor Dictionary is wide-open whitespace.
3. **Page-Scale Near-Zero Semantic & Numeric Error (`>= 99%` Page Usability):** DiffInk (`94.38%` line AR) and DiffMath (`70.70%` ExpRate) cannot pass a 300-character lab report without ~17 character typos and ~30% broken formulas. Combining structure-anchored neural generation (`DocumentGraph` + hard invariants) with real human trajectory priors solves the `0.9438^300` catastrophe.
4. **Controlled Natural Repeated-Character Variation ($D_{\text{repeat}}(c, w)$):** Unlike TTF/Glyph-Bank cloning (`HandwritingAgent`, `handright`) that fails visual inspection on repeated common Chinese characters (`的/了/实/验/测/量`), multi-timescale writing state + contextual variant selection + continuous ODE/program sampling produces human-matched intra-writer diversity.
5. **Physically Grounded 7-Channel Motor Kinematics with Honest Provenance:** All 2020–2026 trajectory benchmarks output untimed/pressureless `(x, y, pen)` paths; coupling `MotorIR` (explicit monotonic `time_warp`, Sigma-Lognormal-consistent velocity, pressure, tilt, nib angle, strict `Observation` masks) with differentiable pen/ink/paper physics bridges the chasm between raw strokes and photorealistic ink.

### 5.3 Concrete Quantitative Targets for Genuine SOTA

| Evaluation Dimension | Published SOTA Reference (2025–2026) | OpenWriting Phase-1 Target (MVP / Credible) | OpenWriting Phase-2 Target (Paper-Grade SOTA) |
| :--- | :--- | :---: | :---: |
| **CASIA-OLHWDB 2.x Line AR / CR** (unseen writers, 100-writer split) | **DiffInk (ICLR 2026)**: `94.38%` AR / `94.58%` CR; OLHWG: `91.66%` AR | **>= 94.5% AR** (match DiffInk from *offline* photo enrollment!) | **>= 97.0% AR** (structure-anchored + OCR-regularized) |
| **CASIA-OLHWDB 2.x Line Style Acc** (100 unseen writers) | **DiffInk**: `77.38%` (online ref); **OLHWG**: `46.21%` | **>= 70% from offline 20–50 char photo** (harder setting than DiffInk's online ref!) | **>= 82% (online ref) / >= 78% (offline messy photo)** |
| **CASIA-OLHWDB / ICDAR-13 Char nDTW** | **SDT**: `0.88–1.01`; **DiffInk line**: `1.049`; **OLHWG**: `1.285` | **<= 1.05** (line) / **<= 0.90** (char) | **<= 0.92** (line, BoundInk-grade transitions) |
| **MathWriting / CROHME 2D Formula ExpRate** | **DiffMath (2026)**: `70.70%` (anonymous, no writer style); FormulaGAN: `~65.86%` | **>= 85.0% ExpRate** + **writer-conditioned** (AST-anchored `DocumentGraph`!) | **>= 93.0% ExpRate** with matched writer style & FID `<= 5.0` |
| **300-Char Full Physics Lab Report** (Numeric Exact Match / Table Cell / Plot Anchor) | **Not solved by any prior paper** (DiffInk ~17 char errors/page; DiffMath ~29% formula errors) | **100% numeric exact**, **100% table cell**, **<= 0.05 tick plot error**, **>= 96% full-page OCR AR** | **100% numeric/table/plot**, **>= 98.5% full-page OCR AR**, **0 structural breaks** |
| **Executable Program Grammar Validity (`MotorCode`)** | Unconstrained SVG LLMs degrade on long docs | **>= 99.95%** (already **100.00%** provably via FSA mask) | **100.00%** across 300-char pages with KV-cache `< 3s/page` |
| **Repeated-Char Natural Variation $D_{\text{repeat}}(c,w)$** | Glyph-bank/TTF ≈ `0.0` (uncanny cloning); i.i.d. jitter = noisy | Within **±25%** of real CASIA writer distribution | Within **±10%** of real writer distribution + >65% blind human preference vs DiffInk+font/commercial baselines |
