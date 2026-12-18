# KC0 novelty gate: search note

Status: **provisional pass (web/arXiv/OpenReview only)**. The formal Scopus and IEEE Xplore search
needs institutional access and is still to be run by the owner before 27 Dec 2026.

Question (PROTOCOL.md 6, KC0): has any study evaluated EEG foundation models for stimulus-based AAD on
around-ear or in-ear EEG with listener- and content-disjoint splits, with calibration to new listeners
or gaze-incongruent conditions?

## Searches run (2026-12-12)

| # | Source | Query | Result |
|---|---|---|---|
| 1 | Web (past year) | EEG foundation model auditory attention decoding ear-EEG OR around-ear OR in-ear OR hearing-impaired cross-subject | No pre-empting study |
| 2 | Web | CBraMod OR LaBraM "auditory attention" match-mismatch content-disjoint leave-one-subject-out 2026 | MindMix and SREA (known); no new pre-empting study |

## Hits checked in full

| Work | What it does | Pre-empts? | Use |
|---|---|---|---|
| "On small ear-EEG data" (OpenReview PDF 276b3eed…, 2026) | Evaluation protocol for frozen pretrained EEG models on small datasets; new clinical ear-EEG dataset SYNAPSE (23 subjects, auditory tasks); 8 models, only LaBraM stable; shortcut and test-tuning biases | No: clinical labels, not AAD; no content-disjoint split; no hearing-impaired AAD | Cite in related work: supports the leakage-control framing |
| Yang et al., arXiv 2609.27650 (survey) | Brain-to-language decoding survey | No | Not needed |
| Yang et al. 2026, "Deep learning in AAD: a systematic review" (ResearchGate 401966815) | Systematic review | Check full text for any FM + ear-EEG study it lists | Read in Week 2 |
| Alavi et al., arXiv 2610.00397 | Joint source and directional AAD, envelope decoding | No FM (from abstract) | Related work |
| EEG-AAD 2026 challenge (ICASSP) | Cross-subject AAD challenge, audio-visual, category labels | Check whether any entry used FMs on content-disjoint splits | Read in Week 2 |

## Remaining actions

1. Owner runs Scopus and IEEE Xplore with: ("auditory attention decoding" OR "auditory attention detection") AND
   ("foundation model" OR LaBraM OR CBraMod OR "self-supervised" OR pretrain*) AND (ear OR cEEGrid OR "hearing impair*" OR "hearing loss"), 2025–2026.
2. Set the weekly arXiv alert (eess.SP, q-bio.NC, cs.LG) for "auditory attention" AND ("foundation model" OR pretrain*).

## Update 2026-12-15: new close work

| Work | What it does | Pre-empts? |
|---|---|---|
| Alavi & Williamson, CoupleFlow, arXiv 2610.32950 (23 Oct 2026) | Attended-talker ID on 9 EEG/MEG sets incl. Fuglsang'20 (DTU 2020, 22 HI) and ESAA; content-disjoint folds recovered from audio; LOSO; null tests at chance; reports within-trial splits inflate decoders by 16.7-31.5 pp. 5-s accuracy 79.6 % on Fuglsang'20. No foundation models, no ear-EEG (in text read), AV-GC excluded. | **Partly.** Pre-empts the "leakage pitfalls / content-disjoint protocol" framing on scalp EEG. Must be cited and used as comparator. |
| "Are EEG foundation models worth it?" ICLR 2026 | Benchmarks EEG FMs across tasks incl. DTU cocktail-party; FMs not universally better; linear-probed FMs weak | **Partly.** Pre-empts the generic "FMs do not beat task models" claim. Split protocol for DTU to be checked. |
| MindMix (PolyU) | Multimodal FM; AAD with LaBraM/CBraMod baselines (63.3 / 68.4 % on one set) | Not read in full (PDF not extractable); check splits. |

Remaining open gaps: FMs on **ear-EEG** (around-ear, in-ear) under listener- and content-disjoint splits;
FMs on **gaze-incongruent** AAD (AV-GC-AAD, excluded by CoupleFlow); FM effect in **hearing-impaired**
listeners under content-disjoint splits.
