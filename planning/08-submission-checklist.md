# 08 — Submission Checklist & Tracker

> **Purpose:** Track progress against the 5 required competition deliverables  
> **Deadline:** August 7, 2026  
> **See Also:** [[03-implementation-plan#Deliverables Checklist]], [[05-evaluation-rubric#Competition Deliverables Self-Assessment]]

---

## 1. Deliverables Overview

| # | Deliverable | Format | Status | Target Date | Actual Date |
|---|-------------|--------|--------|-------------|-------------|
| 1 | [[Kaggle Writeup]] | Kaggle notebook | ⬜ Not started | Aug 5 | - |
| 2 | [[Media Gallery]] | Images/PDF | ⬜ Not started | Aug 4 | - |
| 3 | [[Public Notebook]] | Kaggle/GitHub | ⬜ Not started | Aug 5 | - |
| 4 | [[Demo Video]] | YouTube (3-5 min) | ⬜ Not started | Aug 4 | - |
| 5 | [[Public Project Link]] | URL (app/repo) | ⬜ Not started | Aug 5 | - |

---

## 2. Kaggle Writeup Checklist

| Section | Word Count Target | Content Needed | Status | Notes |
|---------|-------------------|----------------|--------|-------|
| [[Problem Statement]] | 200-300 | Data/evidence from [[01-problem-deep-dive]] | ⬜ | - |
| [[Solution Overview]] | 300-400 | End-to-end description from [[02-solution-architecture]] | ⬜ | - |
| [[Gemma Usage]] | 200-300 | Variant, fine-tuning, prompt design from [[04-datasets-and-models]] | ⬜ | - |
| [[Technical Architecture]] | 200-300 | Diagram + description from [[02-solution-architecture#System Overview]] | ⬜ | - |
| [[Impact & Validation]] | 200-300 | Metrics from [[05-evaluation-rubric]], sample outputs | ⬜ | - |
| [[Limitations & Future]] | 100-200 | From [[06-risk-assessment]] | ⬜ | - |

### Writeup Drafting Progress

- [ ] Problem statement written and reviewed
- [ ] Solution overview written
- [ ] Gemma section written
- [ ] Architecture diagram created and embedded
- [ ] Impact section with actual metrics populated
- [ ] Limitations section written
- [ ] All sections under 2000 words total
- [ ] At least 10 graphics/images included
- [ ] Spell-checked and proofread
- [ ] Final "Submit" button clicked on Kaggle

---

## 3. Media Gallery Checklist

| Item | Description | Status | File Path |
|------|-------------|--------|-----------|
| [[Architecture Diagram]] | Full system data flow diagram | ⬜ | - |
| [[App Screenshots]] | Key screens: capture, processing, result | ⬜ | - |
| [[Sample Inputs]] | Raw microscope images (3-5 examples) | ⬜ | - |
| [[Sample Outputs]] | Generated Bangla reports (3-5 examples) | ⬜ | - |
| [[Accuracy Table]] | Metrics table from [[05-evaluation-rubric#Accuracy Benchmarks]] | ⬜ | - |
| [[Before-After]] | Clinic workflow comparison (no AI vs with AI) | ⬜ | - |
| [[Field Photos]] | (Optional) Testing in rural setting | ⬜ | - |

### Gallery Quality Checks

- [ ] All images are high resolution (>1080p)
- [ ] All images have descriptive captions
- [ ] No personally identifiable information visible
- [ ] Diagrams are legible at standard zoom
- [ ] Color-blind friendly where possible

---

## 4. Public Notebook Checklist

| Requirement | Status | Notes |
|-------------|--------|-------|
| [[Fine-tuning Code]] reproducible | ⬜ | Include all hyperparameters |
| [[Inference Pipeline]] runnable | ⬜ | End-to-end from image to output |
| [[Dataset Links]] documented | ⬜ | With licenses |
| [[Dependencies Listed]] | ⬜ | requirements.txt or environment.yml |
| [[Clear Comments]] in Bangla/English | ⬜ | Judges must follow logic |
| [[Cell Execution Order]] correct | ⬜ | Run from top to bottom |
| [[Hardware Requirements]] stated | ⬜ | RAM, GPU, disk space |
| [[Model Artifacts]] available | ⬜ | HuggingFace or Google Drive link |

### Notebook Sections

- [ ] Cell 1: Environment setup & imports
- [ ] Cell 2: Dataset download & preprocessing
- [ ] Cell 3: Model loading (Gemma)
- [ ] Cell 4: LoRA configuration
- [ ] Cell 5: Fine-tuning loop
- [ ] Cell 6: Quantization / export
- [ ] Cell 7: Inference on sample images
- [ ] Cell 8: Result visualization
- [ ] Cell 9: Accuracy evaluation
- [ ] Cell 10: Demo / sample outputs

---

## 5. Demo Video Checklist

| Element | Detail | Status |
|---------|--------|--------|
| [[Video Script]] | Written and reviewed | ⬜ |
| [[Problem Hook]] | First 30s — shows human cost | ⬜ |
| [[Live Demo Footage]] | App working on real device | ⬜ |
| [[Gemma Role Explained]] | How Gemma processes images | ⬜ |
| [[Accuracy Metrics Shown]] | Overlay on screen | ⬜ |
| [[Bangla Narration]] | Natural, clear Bangla | ⬜ |
| [[English Subtitles]] | SRT file or burned in | ⬜ |
| [[Background Music]] | Optional, royalty-free | ⬜ |
| [[Video Length]] | 3-5 minutes | ⬜ |
| [[Resolution]] | 1080p minimum | ⬜ |
| [[YouTube Upload]] | Unlisted or public | ⬜ |

### Video Production Checklist

- [ ] Script finalized
- [ ] Screen recording captured (multiple clean takes)
- [ ] Voice-over recorded (external mic)
- [ ] B-roll footage collected
- [ ] Edited in preferred tool (DaVinci Resolve / CapCut)
- [ ] Subtitles added
- [ ] Final export at 1080p
- [ ] Uploaded to YouTube
- [ ] Link added to Kaggle submission

---

## 6. Public Project Link Checklist

| Requirement | Status | Notes |
|-------------|--------|-------|
| [[GitHub Repository]] created | ⬜ | Public repo |
| [[README.md]] with setup instructions | ⬜ | Must be clear for non-technical judge |
| [[requirements.txt]] or equivalent | ⬜ | All dependencies listed |
| [[Quick Start]] section | ⬜ | Copy-paste commands |
| [[Demo Screenshots]] in README | ⬜ | Visual preview |
| [[License File]] | ⬜ | MIT or Apache 2.0 recommended |
| [[.gitignore]] configured | ⬜ | No large model files committed |

### Alternative: Deployed App

| Platform | Status | URL |
|----------|--------|-----|
| [[Streamlit Cloud]] | ⬜ | - |
| [[HuggingFace Spaces]] | ⬜ | - |
| [[APK file]] for Android | ⬜ | - |

---

## 7. Pre-Submission Final Review (Day 12)

### 24 Hours Before Submission

- [ ] Writeup published on Kaggle (not draft)
- [ ] Writeup "Submit" button clicked
- [ ] Media gallery complete and attached
- [ ] Public notebook verified runnable in clean environment
- [ ] Video uploaded and link verified working
- [ ] Public project link verified accessible
- [ ] All 5 deliverables linked from submission
- [ ] Rules re-read — no violations found
- [ ] Team member name(s) correct on submission
- [ ] Screenshot of submission confirmation saved

### Backup Plan

| Issue | Backup |
|-------|--------|
| Kaggle down | Submit via GitHub + email organizer |
| Video not processed | Upload as unlisted, include link |
| App hosting down | GitHub repo with clear setup as fallback |
| Model too large | HuggingFace hub link |

---

## 8. Daily Progress Log

| Date | Deliverable Worked On | Time Spent | Notes |
|------|----------------------|------------|-------|
| Jul 26 | Planning | - | Vault creation |
| | | | |
| | | | |
| | | | |
| | | | |
| | | | |
| Aug 7 | **DEADLINE** | | |

---

*Return to [[README]]*
