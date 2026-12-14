# OpenWriting Phase 2 Progress & Checkpoint Inventory

This snapshot records the verified Phase 2 codebase, test suite, and local checkpoint archive saved on `2026-12-14`.

## 1. Local Checkpoint Archive (`checkpoints/`, git-ignored)

All production checkpoints were downloaded from `openwriting-a100` with bit-exact SHA256 verification (see `checkpoints/REMOTE_SHA256SUMS.txt` and `checkpoints/LOCAL_SHA256_VERIFY.txt`):

| Component | Local Path | Key Measured Metrics |
|---|---|---|
| Shared StrokeBank | `checkpoints/stroke_bank_real.npz` | 9,574 MakeMeAHanzi + vetted CASIA-OLHWDB 2.x clusters + MathWriting |
| Independent `WriterVerifier` (`37.25M`, 4,000 steps) | `checkpoints/verifier/verifier_best.pt` (+ `plda_calibrator.json`) | W1 `EER = 1.18%`, `Rank-1 = 98.04%`; W1-CrossMat `EER = 2.35%`; 10K `Rank-1 = 99.99%` (`0.281 ms/q`) |
| `EnrollmentPipeline` (`27.91M`, 2,500 steps) | `checkpoints/enrollment/best.pt` | Unseen `Rank-1 = 25.74%`, `Rank-5 = 65.35%`, `AUC = 0.9267`, `ink_rgb_mae = 0.0647`, 32/32 real-photo segmentation |
| Dual Human-vs-AI Critics (`9.69M` / `3.49M`) | `checkpoints/human_critic/{human_critic_best,eval_human_detector_best}.pt` | `HumanVsAICritic AUROC = 1.0000`; disjoint `EvalHumanDetector AUROC = 0.9998` (Real `0.9815` vs held-out Nano Banana 3.0 `0.0322`) |
| Route C `MotorField P2` (`52.61M`, 2,500 steps) | `checkpoints/motorfield/best.pt` | `9/9 = 100%`, `P_human = 0.9648`, full-page OCR CAR `51.64%`, cropped CAR `40.23%` |
| Route C+A `MotorHybrid P2` (`74.57M`, 2,000 steps) | `checkpoints/hybrid/hybrid_best.pt` | `P_human = 0.9603`, cropped OCR CAR `45.21%` (`ΔCAR = -1.48 pp` vs `46.69%` human ceiling), `D_repeat = 0.0343` |
| Route A `MotorFlow` (`97.59M`, Phase 1 ckpt) | `checkpoints/motorflow/motorflow_best.pt` | `9/9 = 100%`, `P_human = 0.9697`, `D_repeat = 0.0658`, `Verifier Cosine = +0.3689`, `0.78s/page` |
| Route B `MotorCode` (`123.56M`, Phase 1 ckpt) | `checkpoints/motorcode/motorcode_best.pt` | `9/9 = 100%`, 100% valid FSA grammar, `0` numeric errors |

## 2. Quick Local Run (RTX 3070 / CUDA)

```bash
# Web Studio UI
/home/dianrobot/.venvs/fusion_transfer/bin/python scripts/demo_web.py \
  --checkpoint-dir checkpoints --port 7860

# Headless CLI (Route C+A MotorHybrid or Route A MotorFlow)
/home/dianrobot/.venvs/fusion_transfer/bin/python scripts/demo_web.py --cli \
  --checkpoint-dir checkpoints \
  --route motorflow \
  --mode photo --pen gel --casualness 1.0 \
  --output-dir outputs/local_demo
```

## 3. Known Phase 2 Gaps & Phase 3 Resume Plan

1. **Joint Enrollment E02 Collapse**: `motorfield_p2/enrollment_best.pt` (archived separately as `checkpoints/motorfield/enrollment_joint_p2.pt`) collapsed posterior log-variance to `-0.059` during joint unfreezing; always use the sharp Stage P2-2 `checkpoints/enrollment/best.pt` (kept frozen during Phase 3 generator training).
2. **Personal Style Cloning Target**: Next high-leverage step is Phase 3 `MotorFlow P3` conditioned on frozen `checkpoints/enrollment/best.pt` + high-weight `HumanVsAICritic` + `WriterVerifier` style supervision, plus neatness-ranked `StrokeBank` variant filtering and user spacing priors for `MotorField`/`MotorHybrid`.
3. **MotorHybrid 9/9 Edge Case**: Clamp residual bound from `0.060` to `0.048` or apply final soft-box projection to restore `100%` (12/12) contract pass rate.
