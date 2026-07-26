# Team Task Assignment — Build With Gemma @Bangladesh

## Member 1: Preprocessing & Data Pipeline
**Focus:** Data loading, augmentation, quality checks

Files to own:
- `src/preprocessing/normalize.py` — CLAHE normalization, quality checks, patch extraction
- `src/preprocessing/augment.py` — Albumentations augmentation pipeline
- `src/training/dataset.py` — Multi-dataset loader (Malaria, BCCD, TB, Pap)
- `notebooks/01-training-pipeline.py` — Sections 2-3 (data loading + preprocessing)

Tasks:
1. Download all 4 microscopy datasets on Kaggle
2. Test CLAHE normalization on real data
3. Add stain normalization (Reinhard method) if time permits
4. Create balanced dataset splits (stratified by disease)
5. Log preprocessing visualizations for the Kaggle notebook

## Member 2: LoRA Fine-Tuning
**Focus:** Gemma 4 training loop, hyperparameter tuning

Files to own:
- `src/training/train_lora.py` — LoRA config, Trainer setup
- `src/config.py` — Training hyperparameters
- `notebooks/01-training-pipeline.py` — Sections 4-7 (model loading, LoRA, training)

Tasks:
1. Verify Gemma 4 2B loads with 4-bit quantization on Kaggle T4
2. Tune LoRA rank (r=4,8,16), learning rate (1e-4 to 5e-4)
3. Test different target_modules (q/v only vs q/k/v/o)
4. Monitor training loss, eval loss per epoch
5. Save best adapter weights

## Member 3: Inference Engine & Output Parsing
**Focus:** Running inference, parsing model output, evaluation

Files to own:
- `src/inference/engine.py` — DiagnosticEngine orchestrator
- `src/inference/prompt_builder.py` — 4 disease-specific prompts
- `src/inference/output_parser.py` — JSON extraction + error recovery
- `src/evaluation/metrics.py` — DiagnosticMetrics (sensitivity, specificity, etc.)
- `src/evaluation/benchmark.py` — inference timing, memory usage
- `notebooks/02-evaluation-benchmark.py` — Full eval notebook

Tasks:
1. Test prompt templates produce valid JSON output
2. Measure inference time (target: <15s per image)
3. Calculate sensitivity/specificity per disease
4. Test robustness (dark/blurry/noisy images)
5. Run confusion matrix analysis

## Member 4: App & Reporting
**Focus:** Streamlit UI, report generation, database, demo video

Files to own:
- `src/app/streamlit_app.py` — Bangla Streamlit UI
- `src/reporting/generator.py` — Bangla/English report builder
- `src/reporting/glossary.py` — Medical term dictionaries
- `src/reporting/templates.py` — Report templates
- `src/storage/database.py` — SQLite scan storage
- Demo video creation

Tasks:
1. Run Streamlit app locally (or in a Kaggle notebook)
2. Verify Bangla report output renders correctly
3. Test image upload → inference → report flow
4. Record demo video (screen recording, 2-3 min)
5. Export int8 quantized model for on-device deployment

## Timeline

| Day | Member 1 | Member 2 | Member 3 | Member 4 |
|-----|----------|----------|----------|----------|
| 1 | Download datasets, test preprocessing | Load Gemma 4, test LoRA | Test prompt templates, run zero-shot | Set up Streamlit skeleton, test report gen |
| 2 | Create balanced splits, augmentations | Run first LoRA training epoch | Run full evaluation, measure times | Connect app to model, test end-to-end |
| 3 | Finalize preproc pipeline, add visualizations | Hyperparameter tuning, best model | Robustness tests, confusion matrices | Record demo, export submission |
| 4 | Fix issues, help members | Fix issues, help members | Fix issues, help members | Final app polish, write submission |

## Communication
- Use `#general` channel in Discord for daily updates
- Push all changes to the team repo
- When stuck, the rest of the team can help — no one should stay blocked
- Final deliverables due: August 7, 2026
