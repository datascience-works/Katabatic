# <Model display name>

> **Status:** Supported | Experimental<br>
> **Katabatic class:** `<ClassName>`<br>
> **Module:** `katabatic.<models|experimental.models>.<module>`<br>
> **Last verified:** YYYY-MM-DD against commit `<short SHA>`<br>
> **Owner:** `<name or stream>`<br>
> **Technical reviewer:** `<name or stream>`

## 1. Overview

Explain in 2 to 4 sentences:

- what the model generates
- its model family or core technique
- when a Katabatic user should choose it
- whether it is supported or experimental

## 2. Source and implementation alignment

- **Paper:** `<title, authors, year, DOI/arXiv link>`
- **Reference implementation:** `<repository/package link and version>`
- **Katabatic implementation:** Summarise what is reused, adapted, or implemented locally.
- **Known deviations:** List deliberate differences from the paper or reference implementation.

Do not claim exact paper reproduction unless the implementation and benchmark evidence support that claim.

## 3. Support status and compatibility

| Item | Details |
|---|---|
| Katabatic status | Supported / Experimental |
| Python version | `<verified version or project constraint>` |
| Optional dependency group | `<Poetry extra/group or none>` |
| CPU/GPU | `<requirements and tested configuration>` |
| Supported task/data shape | `<classification/regression/unlabelled, tabular shape>` |
| Artifact persistence | `<train/save/reload support and limitations>` |

## 4. Installation

```bash
# Install Katabatic using the project-approved command.
<verified command>
```

List external requirements that are not installed by the standard project setup, such as R packages, system libraries, model downloads, or GPU tooling.

## 5. Input contract and preprocessing

Document the actual contract accepted by `train()` and `sample()`:

- accepted input types and dimensions
- target/label handling
- numerical, categorical, missing-value, and identifier-column behaviour
- preprocessing performed internally
- preprocessing the caller must perform
- validation errors or unsupported data

## 6. Constructor and key parameters

| Parameter | Type | Default | Meaning | Practical guidance |
|---|---:|---:|---|---|
| `<name>` | `<type>` | `<value>` | `<purpose>` | `<when to change it>` |

Keep this table aligned with the public constructor. Avoid duplicating private implementation options.

## 7. Minimal verified example

```python
# Use current public imports and a small reproducible example.
from katabatic... import <ClassName>

model = <ClassName>(...)
model.train(...)
synthetic = model.sample(...)
```

State the expected output type, shape, column order, and any side effects. The example must be runnable in the documented environment.

## 8. Pipeline and artifact workflow

Show the recommended Katabatic workflow where it differs from direct class usage. Explain:

- which pipeline is being used
- where artifacts are stored
- how to reload with `load_from_ref()` or the model's supported equivalent
- whether evaluation is TSTR through `TrainTestSplitPipeline` or the six-dimension `SyntheticEvaluationPipeline`

```python
# Verified save/reload example, or an explicit statement that reload is unsupported.
```

## 9. Evaluation and benchmark evidence

| Dataset | Configuration | Metric(s) | Result | Environment | Commit/date | Evidence link |
|---|---|---|---:|---|---|---|
| `<dataset>` | `<key parameters>` | `<metric>` | `<value>` | `<CPU/GPU, versions>` | `<SHA/date>` | `<script, artifact, PR>` |

Separate these clearly:

1. paper or reference results
2. Katabatic reproduced results
3. unverified or historical results

Do not publish unexplained scores, screenshots, or hardware claims without a reproducible command or artifact.

## 10. Known limitations and failure modes

List model-specific caveats, for example:

- data-size or memory limits
- categorical/numerical constraints
- privacy guarantees and non-guarantees
- nondeterminism and seed behaviour
- slow training or hardware requirements
- unsupported save/reload behaviour
- known defects and linked issues

## 11. Tests and verification

- **Primary test file(s):** `<paths>`
- **Integration test:** `<path and command>`
- **Benchmark script(s):** `<paths>`
- **Last verified command:**

```bash
<exact command>
```

- **Verified result:** `<pass/fail/skip summary>`
- **Verification date and commit:** `<date, SHA>`

## 12. Troubleshooting

### `<Symptom or error>`

**Cause:** `<known cause>`

**Resolution:** `<tested steps>`

Include only reproduced issues or clearly label hypotheses.

## 13. References

Use consistent citations for the paper, official implementation, packages, datasets, and any benchmark method relied upon.

## Pull request checklist

- [ ] Status, class, module, owner, reviewer, date, and commit are present.
- [ ] Imports, installation commands, defaults, and examples match current code.
- [ ] Input and output contracts are explicit.
- [ ] Training, sampling, and artifact reload behaviour are documented.
- [ ] Evaluation pipeline and benchmark provenance are clear.
- [ ] Limitations and known failures are included.
- [ ] Test and benchmark paths exist, and the verification command was run.
- [ ] Technical reviewer has checked claims before merge.
