# SCOUT evaluation measures

This file defines every accuracy and confidence measure SCOUT reports. Each one is marked as one of two kinds:

- **Standard:** a published measure, computed as its source defines it. Any departure from the source is stated.
- **SCOUT measure:** our own. It is not a published standard and should not be presented as one. It is defined here so it can be reproduced.

Script names refer to the SCOUT working copy. Some of them (the labelling and scoring tools, and the test harnesses under `group_tests/`) are not in the public repository yet.

Started 2026-12-18 at the PI's request. Before that date, results in DECISION_REGISTER.md, paper_notes.md and CLAUDE.md quote several SCOUT measures without naming them. Read those through this file.

## 1. What ground truth exists, and what it allows

| Source | What it is | Allows | Does not allow |
|---|---|---|---|
| PI labels (`label_people.html` → `truth_labels.json`) | Selected real people boxed by eye about once a second in every view, or marked "not visible". Union: P1–P10. Tuning part = session ≤ 500 s (P1, P2, P3, P5, P7, P9). Test part held out. | Measures over the labelled people: IDR, IDSW, detection recall | Anything that needs every person labelled: IDP, IDF1, MOTA, MOTP, HOTA. A wrong ID given to an unlabelled person can't be seen. |
| PI same/different judgments (`identity_check` sheets, Bell Tower) | Pairs of views judged "same person", "different" or "can't tell" | Accuracy of joins and splits; AUC of appearance cues | Rates over everyone (only sampled cases, reweighted by stratum) |
| Second camera (no labels) | Two overlapping cameras watching the same person | Proven within-camera swaps; cross-view ID agreement | Which of the two views was wrong; people seen by one camera only |
| A reference tracker (no labels) | e.g. full-frame-rate TrackTrack | Agreement with the reference ("pseudo-IDF1") | Accuracy: the reference also makes errors |

Report how many people were labelled with every labelled result. Six people show failures; they don't give a precise rate.

## 2. Standard measures

### Identity recall, IDR (Ristani et al., 2016)
- **Definition:** truth identities and computed identities are paired one-to-one so that the number of detections on which they agree (IDTP) is as large as possible. IDR = IDTP / (number of truth detections).
- **In SCOUT** (`score_truth.py`, `standard_measures`):
  - truth detections are the labelled moments, every 0.5 s, per camera;
  - a labelled box matches a SCOUT box at IoU ≥ 0.3 (looser than the usual 0.5, because hand-drawn boxes are loose), but only if the foot points agree within 0.25 label heights and the box heights within a ratio of 0.75–1.33. Without that check, when a labelled person in a group went undetected, a neighbour's overlapping box was matched instead and counted as an ID switch. Genuine matches on the Union tuning part: foot offset p99 0.23 H, height ratio p1–p99 0.78–1.14; neighbours' boxes: foot offset median 0.22 H. Added 2026-12-18; it changed the Union site-ID scores from IDR 59.0% / IDSW 26 to 57.9% / 18;
  - a labelled person stays paired with the track they had a moment before while it still overlaps them;
  - the pairing uses the Hungarian method (Kuhn, 1955);
  - moments when SCOUT placed the person beyond the drawn thresholds are left out (no ID by design).
- **Two versions:** `--id-column Global_ID` scores SCOUT's site identities; `--id-column Track_ID` scores the within-camera tracker alone.
- **Not reported:** IDP (identity precision) and IDF1, the harmonic mean of IDP and IDR. Both need every computed detection to be checked against a truth label.
- **Note:** before 2026-12-18 the headline was "correct" (§3). On the Union tuning part both gave 59%.

### Identity switches, IDSW (Bernardin & Stiefelhagen, 2008)
- **Definition (CLEAR MOT):** a mismatch is counted whenever the computed identity matched to a truth object differs from the one matched at that object's previous matched moment.
- **In SCOUT:**
  - counted within each camera, for labelled people only, using the matching above;
  - also given per labelled minute;
  - switches between cameras are not counted as IDSW (see "same ID in both views", §3).
- **Not reported:** MOTA, which also needs false positives over all people.
- **Swap, break or return:** SCOUT sorts each within-camera IDSW (`group_tests/swaps3.py`; a SCOUT split, not part of CLEAR MOT):
  - **swap:** the new track had rows in the 2 s before, while the person was still on the old one (it was following someone else), or the old track has rows in the 2 s after, while the person is on the new one (it went on with someone else);
  - **return:** the person goes back to a track they were on earlier (the other half of a short swap; still an IDSW);
  - **break:** anything else: the person moves to a track that just began and their old track has ended. Breaks can be repaired later by stitching or re-acquisition; swaps can't, because the track itself is wrong.

### Detection recall on labelled people ("found")
- **What it is:** the share of labelled moments with a matching SCOUT box (IoU ≥ 0.3). This is the recall part of CLEAR MOT's detection matching, restricted to the labelled people.

### Area under the ROC curve, AUC (Hanley & McNeil, 1982)
- **What it scores:** how well an appearance similarity separates same-person pairs from different-person pairs.
- **How to read it:** the chance that a randomly chosen same-person pair scores higher than a randomly chosen different-person pair. Used for the appearance-cue comparison (OSNet variants, clothing colour) on the PI's judgments.

### False match rate, FMR (ISO/IEC 19795-1)
- **In SCOUT:** the share of different-person pairs whose appearance similarity reaches the acceptance bar.
- **The bar:** `mcmt_fusion.py` sets it per hour at FMR = 1%. It is the 99th percentile of "certain-stranger" pairs: two tracks in one camera that share ≥ 5 frames and stand ≥ 1 body height apart.
- **What it bounds:** false matches only. There is no free set of certain same-person pairs, so the false non-match rate is unknown.

### Rank-1 identification, CMC (Gray, Brennan & Tao, 2007)
- **Definition:** closed-set identification accuracy. The share of queries whose most similar gallery entry is the right person.
- **Used once:** the appearance-first evidence (Bell Tower, 2026-11-27): "N = 2 91%, 5 79%, … 100 46%". That test drew queries from the same track, so it is optimistic.

### Leave-one-out error (Stone, 1974)
- **What it scores:** calibration accuracy. Each calibration point is withheld in turn, the homography is refit on the rest, and the distance from the withheld point's map position to where the fit places it is recorded in metres. The median over points is reported.
- **The homography:** a least-squares fit (Hartley & Zisserman, 2004).

### Confidence calibration (reliability) (Niculescu-Mizil & Caruana, 2005; Guo et al., 2017)
- **Definition:** a confidence score is calibrated if, among decisions given confidence c, about a share c are right. It is checked by binning decisions by confidence and comparing each bin's stated confidence with its observed accuracy.
- **Not computed yet:** expected calibration error (ECE).

### Proportions and intervals (Brown, Cai & DasGupta, 2001)
- **Method:** Jeffreys intervals, used for the PI's same/different judgments.
- **Sampled cases:** where cases were sampled by stratum (kind of decision × OSNet verdict), each stratum's rate is weighted back to all cases.

## 3. SCOUT measures (not published standards)

### Against labels (`score_truth.py`)
| Name | Definition |
|---|---|
| correct (old headline) | Per person: the share of all labelled moments that were found and on that person's most common ID. Scored 0 if another labelled person holds that ID more often. Weighted by moments over people. Replaced as headline by IDR; same value on current data. |
| IDs, IDs_2s | Number of different IDs a labelled person received; and counting only IDs held ≥ 2 s. |
| people kept on one ID | Labelled people with exactly one ID. |
| same ID in both views | Whether a labelled person's most common ID is the same in every camera that saw them. |
| feet | Median distance between the labelled and SCOUT foot point, as a share of box height. |

### Without labels: tracking
| Name | Definition | Script |
|---|---|---|
| person-seconds (coverage) | People present summed over 1 s bins (rate-independent) | compare_trackers.py, compare_edge_rate.py |
| tracks per person-minute | Person tracks ÷ person-minutes | compare_trackers.py |
| split starts | Share of tracks starting ≤ 1 s and ≤ 40 px from where another ended | compare_trackers.py |
| median track / share < 2 s | Track durations | several |
| positions in identities ≥ 10 s / ≥ 30 s | Share of person positions whose identity lasts that long | compare_detectors.py |
| implausible re-links | Re-links after a gap implying > 8 m/s and > 2 m on the ground | compare_trackers.py |
| proven within-camera swaps | Two tracks in different cameras on one person (< 1.5 m, each other's closest ≥ 70% of the time, ≥ 5 s) that then separate (> 4 m for ≥ 1.5 s within 6 s): one view changed person. Counted per camera pair; also per minute watched by two views. | view_swaps.py, group_tests/swaps3.py |
| pseudo-IDF1 | IDF1 computed against a reference tracker's output (e.g. full-rate TrackTrack) instead of truth. Measures agreement, not accuracy. | compare_edge_rate.py |

### Without labels: identity
| Name | Definition |
|---|---|
| same-camera duplicates | (timestamp, ID) pairs where one ID sits on two tracks in one camera. Must be 0. |
| two-camera co-presence distance (p99) | For one ID seen by two cameras at the same moment, the distance between the two positions. |
| same ID in both views (share of shared time) | For mutually closest track pairs in two cameras (≥ 2 s, median < 1.5 m), the share of their shared time on one ID. |
| path jumps | Steps > 5 m within 2 s inside one ID in the parent file. |
| implied > 4 m/s re-acquisitions | Re-acquisitions implying more than running speed over > 4 m. |
| unregistered share of positions | Share of person positions whose ID never came in through a threshold. |
| arrivals / clean arrivals | Registrations at a threshold. "Clean" excludes ones right after someone left there (likely the same person) and ones under 2 s. |
| proven losses given back the right ID | On real losses where another camera proves who the person was (34 at the Union): the share re-acquired as the right person. |

## 4. Confidence scores in SCOUT's output

These are scores, not calibrated probabilities, unless the "Calibration" column says otherwise.

| Column | Set when | Value | Calibration |
|---|---|---|---|
| Confidence (hand-off) | Overlap hand-off | 1 − d / 1.5 m | Not checked |
| Confidence (stitch) | Within-camera stitch | 1 − d / allowance | Not checked |
| Confidence (re-acquired, open set) | Appearance match | Best-view cosine similarity | Not a probability |
| Confidence (re-acquired, thresholds) | Re-acquisition | Share of belief against everyone else missing and "somebody new" | Checked on 573 artificial gaps + 35 real losses: > 0.8 right 91%, < 0.4 right 36%. Binned reliability only, no ECE. |
| blank | IDs created here | No comparison was made | n/a |
| Likely_Confidence / Path_Confidence | Unregistered IDs (most likely existing ID), and the chain of links | Product of per-link odds (HANDOFF_ODDS, STITCH_ODDS, re-acquisition) | Odds fitted on the Union tuning part. Not checked on held-out data. |
| Detection_Conf | Every row | The detector's own score | Ultralytics YOLO score. Not calibrated for these scenes. |

## 5. References

- Bernardin, K., & Stiefelhagen, R. (2008). Evaluating multiple object tracking performance: The CLEAR MOT metrics. *EURASIP Journal on Image and Video Processing*, 2008, 246309. https://doi.org/10.1155/2008/246309
- Brown, L. D., Cai, T. T., & DasGupta, A. (2001). Interval estimation for a binomial proportion. *Statistical Science*, 16(2), 101–133.
- Gray, D., Brennan, S., & Tao, H. (2007). Evaluating appearance models for recognition, reacquisition, and tracking. *IEEE International Workshop on Performance Evaluation for Tracking and Surveillance (PETS)*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning (ICML)*.
- Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.
- Hartley, R., & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision* (2nd ed.). Cambridge University Press.
- ISO/IEC 19795-1:2021. Information technology — Biometric performance testing and reporting — Part 1: Principles and framework.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
- Luiten, J., Ošep, A., Dendorfer, P., Torr, P., Geiger, A., Leal-Taixé, L., & Leibe, B. (2021). HOTA: A higher order metric for evaluating multi-object tracking. *International Journal of Computer Vision*, 129(2), 548–578. https://doi.org/10.1007/s11263-020-01375-2. Cited for why HOTA is NOT reported: it needs full annotation.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning (ICML)*.
- Ristani, E., Solera, F., Zou, R., Cucchiara, R., & Tomasi, C. (2016). Performance measures and a data set for multi-target, multi-camera tracking. In *ECCV 2016 Workshops*, LNCS 9914, 17–35. https://doi.org/10.1007/978-3-319-48881-3_2
- Stone, M. (1974). Cross-validatory choice and assessment of statistical predictions. *Journal of the Royal Statistical Society: Series B*, 36(2), 111–147.

### Methods the measures are applied to
- Shim, K., Ko, K., Yang, Y., & Kim, C. (2025). Focusing on tracks for online multi-object tracking (TrackTrack). *CVPR 2025*, 11687–11696.
- Yi, K., Luo, K., Luo, X., Huang, J., Wu, H., Hu, R., & Hao, W. (2024). UCMCTrack: Multi-object tracking with uniform camera motion compensation. *AAAI 2024*, 38(7), 6702–6710. https://doi.org/10.1609/aaai.v38i7.28493. SCOUT's ground tracker follows its idea of associating in ground coordinates.
- Zhang, Y., et al. (2022). ByteTrack: Multi-object tracking by associating every detection box. *ECCV 2022*.
- Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019). Omni-scale feature learning for person re-identification (OSNet). *ICCV 2019*.
- Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2021). Learning generalisable omni-scale representations for person re-identification (OSNet-AIN). *IEEE TPAMI*. https://doi.org/10.1109/TPAMI.2021.3069237
