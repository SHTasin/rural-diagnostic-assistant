# 05 — Evaluation Rubric & Success Metrics

> **Purpose:** Define how success is measured — both for competition judging and real-world impact validation  
> **See Also:** [[01-problem-deep-dive#Accuracy Targets]], [[04-datasets-and-models#Accuracy Metrics]], [[10-features-inventory]]

---

## 1. Competition Judging Rubric (100 pts)

### 1.1 Application Score (60 pts)

| Criteria | Points | How We Win |
|----------|--------|------------|
| **Usefulness** — meaningful purpose, works without errors | 0-15 | Demonstrated E2E workflow from microscope photo to Bangla report. Error handling for all edge cases. |
| **Informativeness** — detailed, accurate documentation | 0-15 | Complete [[06-risk-assessment#Disclaimers]] and [[03-implementation-plan#Deliverables Checklist]] |
| **Engagement** — interesting, compelling use case | 0-10 | Real patient stories from [[01-problem-deep-dive#The Human Cost]]. Visual before/after comparison of clinic workflows. |
| **Documentation Quality** — best practices, clarity | 0-15 | Self-documenting code, architecture diagrams, setup instructions. [[02-solution-architecture]] provides full blueprint. |
| **Novelty** — surprising, creative approach | 0-5 | First Gemma-4 microscopy diagnostic for rural BD. Combination of offline inference + Bangla output + multi-disease. |

**Target: 50-55/60**

### 1.2 Video Score (40 pts)

| Criteria | Points | How We Win |
|----------|--------|------------|
| **Accuracy** — correct information, current best practices | 0-10 | Peer-reviewed accuracy metrics from [[04-datasets-and-models#Evaluation Protocol]] |
| **Informativeness** — prompt engineering, project importance | 0-10 | Explain Gemma vision prompt design, few-shot strategies, quantization decisions |
| **Instructional Value** — learning resource for Gemma users | 0-10 | Share [[03-implementation-plan#Fine-tuning Pipeline]] insights, LoRA configuration, ONNX deployment |
| **Entertainment & Production** — enjoyable, professional | 0-10 | Clean editing, clear narration (Bangla + English subtitles), real demo footage |

**Target: 32-36/40**

### 1.3 Total Target: 82-91/100

---

## 2. Technical Performance Metrics

### 2.1 [[accuracy-benchmarks]]

| Metric | Current SOTA | Our Target | Our Stretch Goal |
|--------|-------------|------------|------------------|
| Malaria sensitivity | 97% (Rajpurkar 2022) | **92%** | **95%** |
| Malaria specificity | 96% | **95%** | **97%** |
| Malaria species ID accuracy | 93% | **88%** | **92%** |
| TB sensitivity | 88% (Quinn 2016) | **85%** | **90%** |
| TB specificity | 82% | **82%** | **85%** |
| Anemia classification | 95% (Shiraz 2023) | **93%** | **95%** |
| Cervical cytology sensitivity | 91% (Bao 2024) | **88%** | **91%** |
| Overall AUC-ROC | - | **0.93** | **0.95** |

### 2.2 [[performance-benchmarks]]

| Metric | Target | How to Measure |
|--------|--------|---------------|
| Inference time (2B) | <10s | Stopwatch from capture to result |
| Inference time (7B) | <25s | Same |
| Cold start | <5s | App launch to ready |
| Memory (2B INT8) | <3GB | `adb shell dumpsys meminfo` |
| Memory (7B INT4) | <4GB | Same |
| Battery per 50 scans | <15% | Battery level before/after |
| Model size | <2GB | File size of quantized model |
| Offline reliability | 100% | Test in airplane mode |

### 2.3 [[robustness-metrics]]

| Stress Test | Condition | Target Pass Rate |
|-------------|-----------|-----------------|
| Blurry images | Gaussian blur σ=2.0 | >80% correct triage |
| Low light | Histogram mean <50 | >75% correct triage |
| Overexposed | Histogram mean >200 | >75% correct triage |
| Different microscopes | 5 different brands | <10% accuracy drop |
| Different phone cameras | 5 phone models | <10% accuracy drop |
| Various stain qualities | Good/Fair/Poor | <15% accuracy drop |
| Rotation invariance | 0-360° rotation | <2% accuracy drop |
| Scale invariance | 0.5x-2x zoom | <5% accuracy drop |

---

## 3. Clinical Validation Metrics

### 3.1 [[clinical-utility-metrics]]

| Metric | Definition | Target |
|--------|-----------|--------|
| PPV (Positive Predictive Value) | TP / (TP + FP) | >90% |
| NPV (Negative Predictive Value) | TN / (TN + FN) | >95% |
| LR+ (Positive Likelihood Ratio) | Sensitivity / (1 - Specificity) | >10 |
| LR- (Negative Likelihood Ratio) | (1 - Sensitivity) / Specificity | <0.2 |
| Number Needed to Diagnose (NND) | 1 / (Sensitivity - (1 - Specificity)) | <2 |
| Time saved per patient | Manual vs AI-assisted diagnosis | >15 min |
| Cost saved per patient | Transport + fees avoided | >$15 |

### 3.2 [[disagreement-analysis]]

When AI disagrees with ground truth, classify:

```mermaid
graph TD
    A[AI vs Expert Disagreement] --> B{Type?}
    B --> C[AI correct, expert wrong]
    B --> D[Expert correct, AI wrong]
    B --> E[Both uncertain]
    
    C --> F[AI flagged missed case ✓]
    D --> G[False positive/negative]
    E --> H[Needs second opinion]
    
    G --> I[Pattern analysis]
    I --> I1[Low parasitemia?]
    I --> I2[Rare morphology?]
    I --> I3[Artifact mistaken?]
    
    H --> J[Flag for telepathology referral]
```

**Target:** <5% disagreement where expert is correct and AI is confidently wrong

---

## 4. User Experience Metrics

### 4.1 [[usability-targets]]

| Metric | Target | Measurement |
|--------|--------|------------|
| Task success rate | >90% | User completes diagnostic workflow without assistance |
| Time on task | <2 min for repeated use | From capture to result viewed |
| Error rate | <5% | User-triggered failures (wrong input, missed step) |
| System Usability Score (SUS) | >70 | Standard SUS questionnaire |
| Net Promoter Score (NPS) | >30 | "Would you recommend this to other clinics?" |
| Training time needed | <15 min | Time from first use to independent operation |

### 4.2 [[accessibility-targets]]

| Feature | Target User | Implementation |
|---------|------------|---------------|
| [[Bangla-language-UI]] | Rural HCW with basic education | Full Bangla interface, no English required |
| [[voice-input]] | Low-literacy user | Optional voice commands in Bangla |
| [[visual-triage]] | All users | Red/Amber/Green indicator, no reading needed |
| [[large-text-option]] | Older users | Font size toggle in settings |
| [[icon-based-navigation]] | First-time smartphone users | Minimal text, intuitive icons |

---

## 5. Competition Deliverables Self-Assessment

See [[submission-requirements]] for Kaggle requirements

### 5.1 Kaggle Writeup Quality Checklist

- [ ] Problem statement cites [[01-problem-deep-dive]] data and sources
- [ ] Solution overview references [[02-solution-architecture]]
- [ ] Gemma usage: variant, fine-tuning, prompt design documented
- [ ] Architecture diagram included (Mermaid or image)
- [ ] Impact validation: accuracy metrics, user testing, sample outputs
- [ ] Limitations and future work discussed
- [ ] All sections written concisely but substantively

### 5.2 Demo Video Quality Checklist

- [ ] 3-5 minutes (not shorter, not longer)
- [ ] Problem statement with human element
- [ ] Live working demo (not slides)
- [ ] Gemma's role clearly shown
- [ ] Closing impact summary
- [ ] Bangla narration + English subtitles (if narrator uses Bangla)
- [ ] Good audio quality (external mic preferred)
- [ ] 1080p resolution minimum

---

## 6. Post-Competition Impact Metrics

| Metric | 3-Month Target | 1-Year Target |
|--------|---------------|---------------|
| Rural clinics deployed | 2 pilot sites | 20+ sites |
| Total scans processed | 500 | 10,000+ |
| Sensitivity in field conditions | >85% | >90% |
| User retention (weekly active) | >60% | >70% |
| Published validation study | - | 1 preprint |
| Partner NGOs/hospitals | 1 | 5+ |
| Lives impacted (estimated) | 500 | 10,000+ |

---

*Next: [[06-risk-assessment]]*
