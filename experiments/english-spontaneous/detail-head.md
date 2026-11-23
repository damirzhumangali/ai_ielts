# English word and detail recognition

Sam uses a separate acoustic classifier when the full-answer reader is uncertain. The classifier was trained from randomly initialized weights on **393,041 aligned word examples from 34,670 recordings**. Its input comes from Sam’s own frozen English acoustic encoder. Three pooled portions of a word and its duration feed a 384-unit hidden layer and 5,313 word classes. None of the model inputs include the IELTS question, the expected answer or an external speech service.

The worker constructs additional word sequences by searching plausible boundaries in the recording. It combines subword acoustic likelihood, the direct word classifier and short word sequences observed in training. The original character and subword readings remain available for words outside the classifier’s vocabulary. A regularized ranker compares complete drafts. A changed draft keeps its confirmation requirement and gets a fresh uncertainty mask before display.

## Reproducing the fit

From the project root, use the environment that already runs Sam’s English acoustic worker. The training manifest references packed observations inside `corpus/` and previously generated per-recording observation caches. The relative paths in the manifest identify the required cache directories. On the original machine they are under `/tmp`. On a different machine, provide the cache directory with `--feature-cache`.

```sh
.venv/bin/python scripts/train_english_detail.py --work /tmp/sam-detail-word-fit --feature-cache /tmp --device mps
.venv/bin/python scripts/train_english_detail_selection.py
.venv/bin/python scripts/evaluate_english_detail_contrasts.py
.venv/bin/python -m unittest discover -s tests -p 'test_english_detail_acoustic.py'
```

The CPU can run both fitting stages. Use `--device cpu` for the word classifier. The first command checks recording keys and transcript hashes against the project’s existing English training allowlist. It fits the word head and local word-pair preferences, then projects Sam’s preceding text n-gram model onto the same vocabulary. The second command reproduces the deployed ranker from the 93 dedicated calibration recordings. Recordings and speakers in the 105-answer report are excluded from that fit.

## Development measurements

| Real held speech | Original | Updated |
| --- | ---: | ---: |
| Word errors in 2,042 reference words | 1,610 | 1,521 |
| Substantive words present in reference order, out of 747 | 76 | 93 |
| Replies retaining every substantive word in the original order, out of 105 | 0 | 0 |

The nine speakers came from AMI, ASCEND, EdAcc and regional interviews. Word error decreased on 47 recordings, increased on 17 and stayed equal on 41. The ordered-word measure uses a longest common subsequence, preserves numbers and negation and does not itself determine whether a conversation turn succeeded.

A separate localized contrast test used 162 recordings with balanced directions for each fact pair. Given the word position and two alternatives, the classifier preferred the actual pronunciation 145 times. Searching all 5,313 words at the same positions recovered 73 of the 162 target words. A trial of automatic quotations recovered only three of four proposed short phrases in the independent 105-answer sample. The dialogue therefore continues to verify uncertain drafts.

The model versions and metric definitions are in `data/english_detail_model.json`. Per-recording drafts and references are in `data/english_detail_validation.jsonl.gz`. Individual fact substitutions, their positions and acoustic scores are in `data/english_detail_fact_contrasts.jsonl.gz`. These are offline development measurements. The independent Chrome voice-chat evaluation is reported separately.

## Worker timing

The actual persistent worker processed three internal recordings using one compute thread. Each cold measurement starts a fresh worker. The two warm measurements repeat the same recording in that worker. Other local jobs were active during the measurements.

| Audio duration | Cold | Warm run 1 | Warm run 2 | Full worker reply |
| ---: | ---: | ---: | ---: | ---: |
| 4.0 s | 16.29 s | 1.90 s | 2.18 s | 12,740 bytes |
| 10.1 s | 25.53 s | 9.07 s | 8.79 s | 30,178 bytes |
| 15.0 s | 30.29 s | 14.91 s | 15.51 s | 44,313 bytes |

Each recording produced identical transcript hashes across its three runs. The worker message limit is 1,048,576 bytes. On the 15-second sample, the new detail decoder took 0.53–0.57 seconds when supplied with the existing encoder output.
