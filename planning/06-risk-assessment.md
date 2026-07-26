# 06 — Risk Assessment & Mitigation

> **Purpose:** Identify, analyze, and plan for all project risks  
> **See Also:** [[01-problem-deep-dive]], [[03-implementation-plan#Risk Mitigation]], [[05-evaluation-rubric]], [[10-features-inventory]]

---

## 1. Risk Matrix

```mermaid
graph TD
    subgraph "High Impact"
        H1[False negative diagnosis]
        H2[Model quantization failure]
        H3[Data privacy breach]
        H4[Competition disqualification]
    end
    
    subgraph "Medium Impact"
        M1[Poor accuracy on real-world data]
        M2[App crashes on low-end devices]
        M3[Demonstration fails during video]
        M4[Submission incomplete]
    end
    
    subgraph "Low Impact"
        L1[Late submission]
        L2[Team member dropout]
        L3[Gemma API changes]
        L4[Aesthetic imperfections]
    end
```

---

## 2. High-Impact Risks

### 2.1 [[R1-false-negative-diagnosis]]
**Risk:** Model misses a positive case → patient doesn't get treatment → preventable death

**Severity:** CRITICAL | **Probability:** Low (if validation proper)

**Mitigation:**
1. [[conservative-thresholds]] — Set sensitivity threshold at 90% (favor false positives over false negatives)
2. [[confidence-gating]] — Any result with <0.7 confidence auto-flags as "Inconclusive — refer"
3. [[human-in-the-loop]] — Tool is assistive, not autonomous. All results must be reviewed by the clinic worker.
4. [[disclaimer]] — Clear UI warning: "This is a screening aid. Not a diagnostic device. Consult a doctor."

**Contingency:**
- If validation shows sensitivity <85%, add explicit "HIGH RISK OF FALSE NEGATIVE" banner to app
- Document all limitations prominently in submission

### 2.2 [[R2-model-quantization-failure]]
**Risk:** INT8 quantization degrades accuracy below acceptable thresholds

**Severity:** HIGH | **Probability:** Medium

**Mitigation:**
1. [[progressive-quantization]] — Quantize → Validate → Accept/Reject loop
2. [[per-layer-quantization]] — Quantize only non-critical layers, keep sensitive layers in FP16
3. [[mixed-precision]] — Use INT8 for vision encoder, FP16 for language decoder

**Contingency:**
- If accuracy drops >3%, use [[INT4-quantization]] (less aggressive) which sacrifices memory but preserves accuracy
- If even INT4 fails, deploy Gemma-4-2B in BF16 and accept higher memory usage
- Last resort: Use separate vision model ([[EfficientNet]]) + Gemma for text only

### 2.3 [[R3-data-privacy-breach]]
**Risk:** Medical images leaked or accessed without authorization

**Severity:** CRITICAL | **Probability:** Very Low (on-device)

**Mitigation:**
1. [[on-device-processing]] — All inference happens locally; no images transmitted
2. [[no-cloud-default]] — Cloud sync is opt-in, encryption mandatory
3. [[local-encryption]] — SQLite database encrypted at rest (SQLCipher)
4. [[data-minimization]] — Images stored temporarily; only diagnostic results retained long-term

### 2.4 [[R4-competition-disqualification]]
**Risk:** Missing a submission requirement or violating a rule

**Severity:** HIGH | **Probability:** Low

**Mitigation:**
1. [[requirements-checklist]] — See [[03-implementation-plan#Deliverables Checklist]]
2. [[early-submission]] — Submit on Day 12, not Day 13, to have 24h buffer
3. [[rule-review]] — Re-read competition rules before submission day
4. [[external-data-compliance]] — Ensure all datasets have appropriate licenses

---

## 3. Medium-Impact Risks

### 3.1 [[M1-real-world-accuracy-drop]]
**Risk:** Model performs well on benchmark datasets but poorly on real rural clinic data

**Severity:** HIGH | **Probability:** Medium

**Root Causes:**
- Different microscope brands/models
- Different phone camera quality
- Different staining protocols in BD labs vs training data
- Environmental conditions (heat, humidity, vibration)

**Mitigation:**
1. [[domain-randomization]] — Train with diverse data augmentation simulating different conditions
2. [[on-device-adaptation]] — Implement simple test-time adaptation (brightness normalization, color correction)
3. [[field-validation]] — If possible, collect 20-30 real images from BD clinics for out-of-distribution testing
4. [[calibration-on-real-data]] — Adjust confidence thresholds based on real-world performance

### 3.2 [[M2-app-crashes-on-low-end]]
**Risk:** App crashes or is unusable on $100-150 Android phones common in rural BD

**Severity:** MEDIUM | **Probability:** Medium

**Mitigation:**
1. [[minimum-spec-testing]] — Test on: 4GB RAM, Android 12, Helio G35 or equivalent
2. [[graceful-degradation]] — If memory full: close background apps, warn user, use CPU fallback
3. [[progressive-loading]] — Load model in chunks during splash screen, show progress bar
4. [[model-size-optimization]] — Target model size <2GB to leave room for OS + other apps

### 3.3 [[M3-video-demo-failure]]
**Risk:** Live demo fails during video recording (app crash, loading delay, network issues)

**Severity:** MEDIUM | **Probability:** Medium

**Mitigation:**
1. [[record-b-roll-separately]] — Record UI screens, model inference, and narration separately
2. [[screen-record-backup]] — Always use phone screen recorder as backup camera
3. [[pre-recorded-simulation]] — Have a pre-recorded successful run as fallback B-roll
4. [[script-first]] — Write and practice script before recording

### 3.4 [[M4-incomplete-submission]]
**Risk:** Missing one of the 5 required submission components

**Severity:** HIGH | **Probability:** Low (with checklist)

**Mitigation:**
1. [[submission-checklist-tracker]] — Daily checklist review starting Day 10
2. [[template-prep]] — Pre-write Writeup and Media Gallery sections as development progresses
3. [[peer-review]] — Have another team member review submission completeness

---

## 4. Low-Impact Risks

### 4.1 [[L1-late-submission]]
**Risk:** Missing the August 7 deadline

**Severity:** HIGH | **Probability:** Very Low

**Mitigation:** 
- Submit by August 5 (2-day buffer)
- Set multiple calendar reminders

### 4.2 [[L2-team-member-dropout]]
**Risk:** Team member leaves during project

**Severity:** LOW | **Probability:** Low

**Mitigation:**
- Document all work so any member can take over
- Cross-train on key tasks

### 4.3 [[L3-gemma-api-changes]]
**Risk:** Google updates Gemma API/models during competition

**Severity:** LOW | **Probability:** Low

**Mitigation:**
- Pin specific model versions (huggingface model hash)
- Avoid bleeding-edge features, use stable APIs

### 4.4 [[L4-aesthetic-imperfections]]
**Risk:** UI design not polished enough

**Severity:** LOW | **Probability:** High

**Mitigation:**
- Use existing component libraries (Material Design, Flutter components)
- Function over form — working app beats beautiful non-functional app

---

## 5. Ethical & Social Risks

### 5.1 [[over-reliance-on-ai]]
**Risk:** Health workers trust AI too much, skip clinical judgment

**Mitigation:**
- UI design: Results are "suggestions" not "diagnoses"
- Mandatory training module: "When to trust, when to question"
- Confidence scores prominently displayed
- Random spot-check system: 1 in 50 cases requires manual expert review

### 5.2 [[algorithmic-bias]]
**Risk:** Model performs worse on certain demographics (skin color, age, geography)

**Mitigation:**
- Train on diverse datasets representing BD's ethnic diversity
- Subgroup analysis during validation
- Public commit to publish fairness audit

### 5.3 [[regulatory-risk]]
**Risk:** Bangladesh medical device regulations apply

**Mitigation:**
- Position as "educational tool" and "screening aid," not diagnostic device
- Include clear regulatory disclaimers
- Consult BD Directorate General of Health Services if needed

---

## 6. Technical Debt Management

| Area | Acceptable Debt | Must Refactor |
|------|----------------|---------------|
| Code organization | Scripts in notebooks | Modular Python package |
| Error handling | Basic try-catch | Comprehensive error states |
| Testing | Manual testing | Automated validation pipeline |
| Documentation | README only | Full API docs |
| Config | Hardcoded paths | Environment variables |
| Model artifacts | Local files only | Versioned on HuggingFace |

---

## 7. Go/No-Go Decision Gates

| Gate | Day | Criteria | Action if Fail |
|------|-----|----------|---------------|
| G1: Baseline OK | Day 1 | Gemma zero-shot >50% on malaria | Use ResNet50 + Gemma-text fallback |
| G2: Fine-tune OK | Day 4 | Validation accuracy >80% | Extended training (2 more epochs) |
| G3: Quant OK | Day 5 | Accuracy drop <3% from base | Use INT4 instead of INT8 |
| G4: App E2E | Day 8 | Complete workflow works | Simplify scope (drop 1 disease) |
| G5: Accuracy OK | Day 9 | All targets met | Document achieved metrics as-is |
| G6: Submission ready | Day 12 | All 5 deliverables done | Submit what exists |

---

*Next: [[07-appendix]]*
