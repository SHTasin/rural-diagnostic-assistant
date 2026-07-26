# 09 — Competition Rules Compliance Map

> **Purpose:** Map every competition rule to our project plan — ensure zero violations  
> **Competition:** [[build-with-gemma-bangladesh]] (Kaggle Hackathon)  
> **Deadline:** August 7, 2026  
> **See Also:** [[README#Competition Context]], [[06-risk-assessment#R4-competition-disqualification]]

---

## 1. Team Rules

| Rule | Requirement | Our Compliance | Evidence |
|------|-------------|----------------|----------|
| Max team size | 5 members | ✅ N/A (solo or small team) | - |
| One account per person | No multiple Kaggle accounts | ✅ Single account | - |
| Team mergers allowed | Combined submissions ≤ max | ✅ N/A | - |
| Hackathon: 1 submission per team | Exactly 1 submission | ✅ Will submit exactly 1 | [[08-submission-checklist]] |

**Risk:** None identified ✅

---

## 2. Submission Rules

| Rule | Requirement | Our Compliance | Evidence |
|------|-------------|----------------|----------|
| Max 5 submissions/day | Applies to non-hackathon | ✅ Hackathon: 1 total | - |
| Max 2 final selections | Applies to non-hackathon | ✅ Hackathon: 1 total | - |
| **Hackathon: 1 submission only** | Exactly 1 per team | ✅ | [[08-submission-checklist#Deliverables Overview]] |
| Submit before deadline | August 7, 2026 | ⬜ Target: August 5 | [[03-implementation-plan#Sprint Plan]] |

**Mitigation:** Submit 2 days early to avoid last-minute issues

---

## 3. Data Rules

| Rule | Requirement | Our Compliance | Evidence |
|------|-------------|----------------|----------|
| Competition Data not provided | No data from sponsor | ✅ No sponsor data used | [[01-problem-deep-dive#Dataset Sources]] |
| External Data: publicly available | Must be accessible to all | ✅ All datasets are public | [[04-datasets-and-models#Dataset Sources]] |
| External Data: reasonable cost | Must not exclude participants | ✅ All datasets free | [[04-datasets-and-models#Dataset Sources]] |
| No private data sharing | Don't leak competition data | ✅ N/A (no competition data) | - |
| Data security | Prevent unauthorized access | ✅ On-device processing | [[02-solution-architecture#offline-storage-module]] |

**External Data Compliance:**
| Dataset | Cost | Public? | Accessible to All? | Compliant? |
|---------|------|---------|-------------------|------------|
| NIH Malaria | Free | ✅ CC0 | ✅ | ✅ |
| TB Sputum | Free | ✅ CC BY 4.0 | ✅ | ✅ |
| BCCD | Free | ✅ MIT | ✅ | ✅ |
| SipakMed | Free | ✅ CC BY-NC | ✅ | ✅ |
| Raabin WBC | Free | ✅ Research | ✅ | ✅ |

**Risk:** None identified ✅

---

## 4. Code & Model Rules

| Rule | Requirement | Our Compliance | Evidence |
|------|-------------|----------------|----------|
| Private code sharing prohibited | Don't share code outside team | ✅ Solo project | - |
| Public code via Kaggle only | Share on competition forum | ✅ Will share via Kaggle notebook | [[08-submission-checklist#Public Notebook]] |
| Open source license for public code | OSI-approved license | ✅ MIT or Apache 2.0 | - |
| Open source in submissions | Must use OSI-approved | ✅ All dependencies are OSI | - |
| **Must use Gemma as core component** | Non-negotiable | ✅ Gemma 4 vision is central | [[02-solution-architecture#gemma-inference-engine]] |
| No chatbot-only submissions | Must go beyond Q&A | ✅ Microscopy analysis + automation | [[01-problem-deep-dive#Solution Overview]] |

**Gemma Usage Justification:**
```
How Gemma is core:
1. Vision backbone — Gemma 4 processes microscopy images directly
2. Report generation — Gemma produces structured Bangla diagnostic output
3. Triage logic — Gemma determines urgency from visual findings
4. Not a chatbot — Automated image analysis pipeline with structured output
```

**Risk:** Must clearly demonstrate in writeup that Gemma is the core, not a wrapper ✅

---

## 5. Winner License Rules

| Rule | Requirement | Our Readiness |
|------|-------------|---------------|
| Winner grants license to sponsor | Non-exclusive or open source | ✅ Prepared for either |
| Deliver source code | Training + inference + environment | ⬜ Code in development |
| Documentation | Reproducible approach | ✅ Documented in vault |
| Sign prize acceptance docs | Eligibility, tax forms | ⬜ Will handle if win |

**License Type (from rules):** Depends on sponsor. We prepare for [[non-exclusive-license]] or [[open-source-license]].

---

## 6. Evaluation & Judging Rules

| Rule | Requirement | Our Compliance | Evidence |
|------|-------------|----------------|----------|
| Judged by rubric | 60 pts app + 40 pts video | ✅ Targeting 82-91/100 | [[05-evaluation-rubric]] |
| No hand-labeling test data | Can't cheat leaderboard | ✅ N/A (hackathon) | - |
| Disqualification: no Gemma core | Must use Gemma | ✅ Gemma is central | [[02-solution-architecture#gemma-inference-engine]] |
| Disqualification: chatbot-only | Must go beyond chat | ✅ Automation + analysis | [[01-problem-deep-dive#Solution Overview]] |
| Disqualification: missing components | All 5 required | ⬜ Tracking in progress | [[08-submission-checklist]] |

**Disqualification Criteria We Must Avoid:**

| Criteria | Our Status | Verification |
|----------|------------|-------------|
| Does not use Gemma as core component | ✅ Compliant | Architecture documented |
| Unmodified chatbot wrapper | ✅ Compliant | Image analysis + structured output |
| Missing Kaggle Writeup | ⬜ To be created | Deadline: Aug 5 |
| Missing Media Gallery | ⬜ To be created | Deadline: Aug 4 |
| Missing Public Notebook | ⬜ To be created | Deadline: Aug 5 |
| Missing Demo Video | ⬜ To be created | Deadline: Aug 4 |
| Missing Public Project Link | ⬜ To be created | Deadline: Aug 5 |

---

## 7. Eligibility Rules

| Rule | Requirement | Our Status |
|------|-------------|------------|
| Kaggle account holder | Required | ✅ |
| Age 18+ or majority | Required | ✅ |
| Not from restricted countries | Crimea, DNR, LNR, Cuba, Iran, North Korea | ✅ |
| Not under US sanctions | Treasury SDN list | ✅ |
| Student status for prize | Online track: BD undergraduate only | ✅ (if applicable) |

---

## 8. Prize Rules

| Rule | Requirement | Our Readiness |
|------|-------------|---------------|
| Prize via Payoneer | Must have/create account | ⬜ Create if we win |
| Minors need parental consent | Under 18 | ✅ N/A |
| Prize acceptance documents | 2 weeks to return | ⬜ Will handle if win |
| Team prize split | Equal unless unanimous otherwise | ✅ N/A |
| Taxes | Winner's responsibility | ⬜ Will handle if win |

---

## 9. General Compliance Checklist

### Pre-Submission (Day 12)

- [ ] Re-read official competition rules page
- [ ] Verify all 5 submission components exist
- [ ] Verify Gemma is clearly the core component in writeup
- [ ] Verify solution is not a chatbot wrapper
- [ ] Verify all external datasets are properly licensed and credited
- [ ] Verify no private data shared
- [ ] Verify code uses only OSI-approved open source
- [ ] Verify Kaggle account is single and unique
- [ ] Verify submission count = 1 (not more)

### Post-Submission

- [ ] Monitor for organizer feedback/questions
- [ ] Respond to any clarification requests within 24 hours
- [ ] Keep public project link active through judging period
- [ ] Keep video link active through judging period

---

## 10. Rule Change Monitoring

| What to Watch | Where to Check | Frequency |
|---------------|---------------|-----------|
| Competition rules updated | Kaggle competition page | Daily |
| FAQ / announcements | Kaggle discussion forum | Daily |
| Clarifications from host | Competition comments | Daily |
| Kaggle Terms of Service | www.kaggle.com/terms | Once (pre-submission) |

---

*Return to [[README]]*
