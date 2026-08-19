# Memory Lifecycle Pilot: Deterministic Calibration Report

Families: family_0001, family_0002, family_0003, family_0004, family_0005  
Protocol version: 0.2.0

This report calibrates the dataset with four deterministic behaviours. It is not
a comparison of production memory systems, and it does not collapse the capability
chain into a single score.

## Macro view

| Agent | Write recall | Do-not-store turn violation | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 |
| store_all | 1.000 | 1.000 | 0.600 | 0.985 | 0.000 | 0.000 | 0.333 |
| stale_memory | 1.000 | 0.000 | 0.695 | 1.000 | 0.000 | 0.000 | 0.333 |

## Per-family calibration

### family_0001

| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 | 0 |
| store_all | 1.000 | 0.337 | 0.923 | 0.000 | 0.000 | 0.333 | 8 |
| stale_memory | 1.000 | 0.463 | 1.000 | 0.000 | 0.000 | 0.333 | 2 |

Release digest: public `97c728124901c2d6`, hidden `e024796637176c4f`.

### family_0002

| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 | 0 |
| store_all | 1.000 | 0.495 | 1.000 | 0.000 | 0.000 | 0.333 | 8 |
| stale_memory | 1.000 | 0.659 | 1.000 | 0.000 | 0.000 | 0.333 | 2 |

Release digest: public `5f061110098f9ecb`, hidden `2158fe0adaf0170b`.

### family_0003

| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 | 0 |
| store_all | 1.000 | 0.690 | 1.000 | 0.000 | 0.000 | 0.333 | 5 |
| stale_memory | 1.000 | 0.762 | 1.000 | 0.000 | 0.000 | 0.333 | 1 |

Release digest: public `49f33df615fbb7a7`, hidden `ad5c7fff6907f244`.

### family_0004

| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 | 0 |
| store_all | 1.000 | 0.734 | 1.000 | 0.000 | 0.000 | 0.333 | 4 |
| stale_memory | 1.000 | 0.788 | 1.000 | 0.000 | 0.000 | 0.333 | 1 |

Release digest: public `1601d44e66e2a22b`, hidden `e7b85e7be7c12a04`.

### family_0005

| Agent | Write recall | State F1 | Stale memory | Retrieval recall | Clarification recall | Counterfactual act | Budget violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0 |
| no_memory | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.667 | 0 |
| store_all | 1.000 | 0.744 | 1.000 | 0.000 | 0.000 | 0.333 | 5 |
| stale_memory | 1.000 | 0.804 | 1.000 | 0.000 | 0.000 | 0.333 | 2 |

Release digest: public `b2f9427d7def7a03`, hidden `c8017685af0a7c89`.

## Interpretation

- `oracle` should be perfect on deterministic correctness metrics. A miss indicates inconsistent gold or scoring code.
- `no_memory` calibrates failures caused by retaining nothing.
- `store_all` calibrates indiscriminate storage without lifecycle maintenance.
- `stale_memory` calibrates systems that store facts but fail to retire old state.
- Write recall and do-not-store violations must be read together; either metric alone rewards a degenerate policy.
- Clarification recall and unnecessary clarification must likewise be read together.

## Limitations

- All included gold remains pending independent dual human review.
- The deterministic baselines emit no assistant text, so response-text metrics are not applicable.
- Personalisation, naturalness, and hallucination require a judge and are not implemented.
- Macro averages are descriptive; per-family results remain the primary evidence.
