# Fan-Noise Robustness in Russian Speech Recognition

A Russian speech recognizer trained from scratch on Golos, then on Golos and
Sova, using NVIDIA NeMo's FastConformer hybrid TDT/CTC model. The general
model and its fan-noise expert share the same 112-token vocabulary.

The final HW1 report includes the training curves, held-out scores, and four
original/noisy audio pairs with transcripts from both models.
[Executed notebook with audio](HW1_Nazarov_112.ipynb) · [PDF report](HW1_Nazarov_112.pdf)

### Audio examples

The eight mono 16 kHz PCM16 WAVs pair each original test utterance with the
same speech mixed with fan noise at 5 dB. The notebook compares the reference
with both models' transcriptions. The example manifest records the utterance
ID, source corpus, noise clip and offset. [Listen to the examples](examples/) ·
[Transcripts and source identifiers](reports/examples.json)

Speech comes from the crowd and far-field portions of SberDevices' Golos corpus
and the course subset of SOVA Dataset. Fan recordings come from MIMII in the
DCASE 2020 Task 2 development set (Koizumi et al.). We mixed each noisy example
at the specified SNR and prepared 16-bit listening copies. [Golos and its license](https://github.com/sberdevices/golos#license) ·
[SOVA Dataset and its CC BY 4.0 terms](https://sova.ai/dataset/) ·
[DCASE 2020/MIMII dataset and credits](https://zenodo.org/records/3678171) ·
[Fan recording license, CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

## Results

**At 5 dB, the fan-noise expert made 2,677 fewer word errors than the general
model.** Held-out word error rate (WER) fell from 17.70% to 14.01%, and the
share of utterances transcribed exactly rose from 58.43% to 64.12%. On original
audio, WER rose from 6.12% to 6.22%. WER counts substitutions, deletions and
insertions per reference word. Exact accuracy counts whole normalized transcripts
that match their references.

### Held-out test results

| Test audio | WER · general (35) | WER · epoch 40 | WER · expert (42) | Exact accuracy · general (35) | Exact accuracy · expert (42) |
|---|---:|---:|---:|---:|---:|
| Original | 6.12% | 6.15% | 6.22% | 79.85% | 79.72% |
| Fan at 20 dB | 7.20% | 6.87% | 6.87% | 77.46% | 77.99% |
| Fan at 10 dB | 11.34% | 9.70% | 9.57% | 69.27% | 72.08% |
| Fan at 5 dB | 17.70% | 14.04% | 14.01% | 58.43% | 64.12% |

All three checkpoints used TDT decoding on the same 13,387 recordings from Golos
crowd, Golos far-field and Sova, with 72,519 reference words per condition.
The general-to-expert comparison includes both seven additional epochs and fan
augmentation. At 5 dB, the expert's WER reduction was 3.69 percentage points
(95% paired bootstrap interval 3.45–3.94). [Final test counts by corpus and noise level](reports/paired_35_42.json) ·
[Paired intervals](reports/paired_intervals.json) · [Epoch 35 and 40 comparison](reports/paired_test_results.md)

### Checkpoint selection on the development set

| Overall epoch | Fixed 10 dB fan WER | Original audio WER |
|---|---:|---:|
| 40 | 13.705% | 7.443% |
| 41 | 13.683% | **7.395%** |
| 42 | **13.618%** | 7.631% |

**Epoch 42 is the selected checkpoint for fan noise.** Across the same 3,287
development recordings (22,933 reference words), it made 20 fewer errors at
10 dB and 43 more on original audio than epoch 40. The two extra epochs
improved noisy WER by 0.087 percentage points. The rule for starting another
two epochs required at least 0.15 points, so training ended at epoch 42.
[Learning curves through epoch 40](reports/training_and_convergence.md) ·
[Recorded epoch 41 and 42 scores](reports/noise_extension_metrics.jsonl)

### Models and submission on the training server

| Artifact | Server path |
|---|---|
| Submission folder | `/tf/ai_nazarov/proj1/submission_112/` |
| Complete submission ZIP | `/tf/ai_nazarov/proj1/HW1_Nazarov_112.zip` |
| General model, epoch 35 | `/tf/ai_nazarov/proj1/submission_112/models/general_e35.nemo` |
| Fan-noise expert, epoch 42 | `/tf/ai_nazarov/proj1/submission_112/models/expert_e42.nemo` |

## Experiment

One model uses tokenizer **112** and **128 mel bins** across the following stages.

| Stage | Epochs | Training speech | Validation speech | Peak learning rate |
|---|---:|---|---|---:|
| `baseline` | 10 | Original Golos | Original Golos development set | 3e-4 |
| `mixed` | 25 | Original Golos + Sova | Original Golos + Sova development sets | 1e-4 |
| `noise` | 5 | Golos + Sova, with online fan augmentation | Original and fixed-10-dB mixed development sets | 3e-5 |
| `noise_extension` | 2 | Same Golos + Sova fan augmentation | Original and fixed-10-dB mixed development sets, scored separately each epoch | 5e-6 |

The main run trained for 40 epochs. The continuation started from the saved
epoch-40 weights and brought the total to **42 epochs**. After the baseline,
each stage starts from the previous stage's weights with a fresh optimizer
and learning-rate schedule.

The model is the course FastConformer hybrid TDT/CTC: 17 encoder layers, width
512, 16 kHz audio, 128 mel bins, and auxiliary CTC loss weight 0.3. SpecAugment
stays enabled in every training stage. All stages use AdamW, physical batch 32,
two-batch gradient accumulation (effective batch 64), FP32, one GPU, gradient
clipping at 1.0, and cosine decay to 1e-6. Warmup is 1,250 optimizer updates for
the baseline and 250 updates for each continuation stage. The first 40 epochs
used training seed 42, the two extra epochs used seed 43, and speech splits
used seed 112.

## One tokenizer for Golos and Sova

After reserving the Golos development set, `prepare_data.py` wrote the
1,091,741 prepared Golos training transcripts to `data/train_text.txt`. This
step precedes the acoustic loader's 10-second limit. `configure.py` fitted a
SentencePiece byte-pair encoding (BPE) model to this text. It learns frequent
character sequences up to four characters long. The **112 vocabulary entries**
include `<unk>` at ID 0. For example, `привет мир` becomes
`▁п | ри | в | ет | ▁м | и | р`, where `▁` marks a word boundary.

When Sova joined training, both datasets' transcripts were encoded with the
same 112 token IDs. Sova preparation collapsed whitespace and mapped `ё` to
`е`, matching the Golos vocabulary. All 203,080 prepared Sova transcripts
across training, development and test encoded with **zero unknown tokens**.
Fan augmentation changes the waveform and keeps the same target transcript.
[Sova tokenizer coverage by split](reports/sova_tokenizer_audit.json)

The five student folders, `tokenizer111/` through `tokenizer115/`, each hold a
BPE model fitted to the same Golos text with the same settings and its own
requested vocabulary size. In each folder, `tokenizer.model` is the binary
SentencePiece model, `tokenizer.vocab` lists all pieces with scores in token-ID order,
and `vocab.txt` lists the same pieces starting at ID 1. For a vocabulary of
size *N*, the two text files therefore have *N* and *N − 1* lines respectively.
Use `tokenizer112/` with the shared ASR weights. All reported WERs use its ID
mapping. The other four vocabularies are individual tokenizer submissions.

## Speech data and splits

- Golos preparation accepts nonempty transcripts and durations from 0.3 through
  20 seconds. The training loader applies a further **10-second maximum** after
  split preparation. Longer recordings are excluded, not cropped against their
  full transcripts. Text normalization collapses whitespace and preserves other
  characters.
- Golos development data contains approximately 2 hours: 1.8 hours crowd and
  0.2 hours farfield, reserved deterministically with seed 112 and SHA256 ordering.
  The remaining eligible recordings form the Golos training set.
- Official Golos crowd/farfield tests are untouched by training. Their positive
  durations and empty references are retained; predictions on empty references
  count as insertions in corpus WER.
- Sova comes from `/share/sova/sova3_man.json`. Its stale source paths are rebased
  to `/share/sova/`. The same duration and nonempty-text filters apply. Sova text
  also maps `ё` to `е` consistently across train/development/test, matching the
  existing tokenizer's character inventory. Approximately 2 hours each are
  reserved for Sova development and test data before mixing training corpora.
- A mixed epoch is one shuffled pass through the combined Golos and Sova training
  recordings that pass the 10-second training limit. Neither corpus is
  oversampled. Development and test recordings are excluded from this manifest.
- The 10-second limit applies only to training. Existing development and test
  splits remain intact, including recordings longer than 10 seconds.
- Splits are recording-disjoint. Speaker IDs are unavailable, so speaker
  disjointness is not claimed. Preparation audits describe duplicate checks,
  file checks, exact counts, durations and exclusions.

Validation ran every **five epochs** in the first three stages and after **each
epoch** in the extension. Checkpoints were saved every epoch. Baseline WER uses original Golos
development audio. Mixed-stage WER is the corpus WER of the concatenated Golos
and Sova development sets, weighted by their reference-word counts.

Noise-stage validation contains each mixed development recording twice: in its
original form and with fixed 10 dB fan noise. With identical references, its
aggregate WER equals the mean of the original and noisy mixed corpus WERs.
Separate corpus/noise-condition results can be obtained by evaluating saved
checkpoints against the corresponding individual manifests.

## Noise source and scope

Noise is applied online to approximately **50%** of training examples during
both fan-noise stages. SNR is sampled uniformly from **5–20 dB**, with a random noise
recording and offset on every presentation. Whole-clip RMS of the original
speech defines SNR. Short noise is wrapped; a common gain prevents clipping.
Online augmentation does not double the epoch size. Original recordings may
already contain environmental noise.

The source is real **industrial fan recordings with existing factory ambience**
from the [DCASE 2020/MIMII development dataset](https://zenodo.org/records/3678171).
License: **CC BY-NC-SA 4.0**. Retain attribution when sharing artifacts.

Only `fan/train/normal_*.wav` is used. The official archive size and MD5 are
verified before extraction. Splits use physical machine IDs:

| Our split | Source machine IDs | Clips |
|---|---|---:|
| Train | 00, 02 | 1,827 |
| Development | 04 | 933 |
| Test | 06 | 915 |

The same fan machine is not reused across these splits. Public metadata does
not establish independent background/session recordings. Results concern this
industrial-fan family, not arbitrary noise or all household HVAC conditions.

## Preparation

Run commands from `/tf/ai_nazarov/proj1` in the existing course Python environment.
Do not silently upgrade the shared environment.

To prepare a fresh checkout on the course machine with the supplied tokenizers
and reports, run the following in the new project directory. The preparation
commands regenerate the local manifests and audits.

```bash
python -B prepare_data.py --overwrite
python -B prepare_sova.py --overwrite
python -B prepare_noise.py --overwrite
python -B configure.py --configs-only --overwrite --training-seed 42
python -B prepare_eval.py --split validation --speech-set mixed
python -B -m unittest discover -s tests -v
```

Preparation scripts protect their primary outputs; `--overwrite` is explicit.
The populated project already contains tokenizer artifacts and configurations.
To regenerate configurations while preserving every tokenizer file, use
`python -B configure.py --configs-only --overwrite --training-seed 42` while
training is stopped. Without `--configs-only`, configuration generation also
trains the tokenizer. Speech manifests reference shared WAVs without copying
them. Noise and fixed evaluation mixtures are stored under the project and
excluded from Git.

## Training and checkpoints

To train the initial 40 epochs from scratch, run

```bash
python -B run_experiment.py --run-training
```

The order is **baseline 10 → mixed 25 → noise 5**. Epochs 41 and 42 came from
a separate `extend_noise.py` run initialized from epoch 40. The pipeline stops if a stage
fails and does not automatically evaluate official test sets. The fresh command
does not resume an interrupted experiment.

Individual stages can also be launched explicitly:

```bash
python -B run_stage.py --phase baseline --run-training
python -B run_stage.py --phase mixed --run-training --init-from /absolute/path/to/baseline-final.ckpt
python -B run_stage.py --phase noise --run-training --init-from /absolute/path/to/mixed-final.ckpt
```

Full training requires `--run-training`. Preparation and bounded benchmarks do
not launch the full experiment. Run logs record actual launch and progress
independently of this README.

Every completed epoch is permanently saved, and each stage also maintains
`checkpoints/last.ckpt`. The 40-epoch experiment therefore retains 40 epoch
checkpoints plus one latest checkpoint per stage. These contain model, optimizer,
scheduler and training progress. Plan roughly **55 GiB** for checkpoints; actual
sizes are recorded in checkpoint history. Checkpoints and logs stay on the
server and are excluded from Git.

Each run under `runs/` contains:

- `tensorboard/`: training loss, learning rate and available validation metrics.
- `csv/`: training/validation metrics, with a fresh segment on resume.
- `progress/`: CSV/JSONL segments containing losses, learning rate, throughput,
  elapsed time and GPU memory every 50 optimizer steps.
- `progress_status.json`: the latest recorded progress snapshot.
- `checkpoint_history.csv` and `.jsonl`: every saved epoch's filename, size and
  global step, including epochs without validation.
- `validation_history.csv` and `.jsonl`: only evaluated checkpoints and their
  TDT/CTC WER. Earlier validation metrics are not reused for later epochs.
- The continuation additionally records `noise_metrics.jsonl` with original and
  10 dB word-error counts per epoch, and `extension_result.json` with the
  selected checkpoint and stopping reason.
- `evaluation/`: test results, created only by explicit evaluation.

Histories use one-based completed epochs; checkpoint filenames use Lightning's
zero-based epoch index. Logging adds no extra model inference or explicit GPU
synchronization, though its I/O cost is not zero. Sampled training-batch WER is
separate from full development-set validation. Raw transcripts are not printed
during training.

Stopping midway through an epoch loses work after the last saved checkpoint.
Before the first epoch completes, there is no resumable epoch checkpoint.
To resume the same stage:

```bash
python -B run_stage.py --phase mixed --run-training --resume /tf/ai_nazarov/proj1/runs/mixed_TIMESTAMP/checkpoints/last.ckpt
```

Use the matching phase name and its own checkpoint. Resume restores model,
optimizer, scheduler and epoch state in the original run directory, and checks
the configuration and tokenizer identities. `--resume` and `--init-from` are
mutually exclusive. The latter starts a new continuation stage with fresh
optimizer state. An old 80-mel checkpoint is not compatible with the 128-mel
frontend.

## Evaluation after training

No full test sweep runs automatically. All saved checkpoints remain available
for later evaluation.

```bash
python -B run_stage.py --evaluate-run /tf/ai_nazarov/proj1/runs/noise_TIMESTAMP
```

This evaluates the lowest recorded development-WER checkpoint and the final
checkpoint, deduplicating them if they are the same file. It covers original
Golos crowd/farfield audio and fixed fan noise at 5, 10 and 20 dB. When the Sova
test manifest exists, it also evaluates Sova under those four conditions, for
12 conditions in total. Missing fixed-noise test manifests are generated on
demand. Test results do not select checkpoints.

To prepare all fixed test conditions separately:

```bash
python -B prepare_eval.py --split test --speech-set mixed
```

`evaluate.py --checkpoint ... --manifest ... --output ...` supports individual
checkpoint/condition evaluation. It saves predictions and corpus WER with
substitution, deletion and insertion counts. Compare pre-noise and post-noise
checkpoints on identical manifests and decoding settings; report corpus and
SNR conditions separately.

## Verification and runtime

The prepared Golos training manifest has 1,091,741 recordings / 1,212.876 hours,
with 1,831 recordings / 2.001 hours reserved for development. The 10-second
training limit retains **1,078,912 Golos recordings / 1,169.896 hours** and
**195,699 Sova recordings / 256.476 hours**. A mixed epoch therefore uses
**1,274,611 recordings / 1,426.372 hours**. Exact eligible totals are recorded in
`reports/training_duration_audit.json`; speech split assignments do not change.

Benchmark all three training conditions on the Tesla V100 32 GB with the same
physical batch size, accumulation, precision and duration limit as production.
A separate stress check uses the longest eligible recordings. Timing reports
distinguish loader batches from optimizer updates: with accumulation, an update
normally contains two loader batches and the last update of an epoch may be
partial. Throughput cannot be inferred by dividing the old runtime by the
increase in effective batch size.

Execution tests check finite losses and gradients, parameter updates, and peak
GPU memory. They do not establish recognition accuracy. A learning pilot also
checks decoded examples and WER; benchmark or pilot weights do not initialize
the fresh production baseline.

`reports/benchmark128.json` stores timing measurements. Use only measurements
matching the current configuration; earlier batch-16, nonaccumulated or 20-second
measurements do not predict this run. Recalculate the forecast for a specified
start time using the training duration audit and the three stage configurations:

```bash
python -B forecast.py --start 2026-11-20T16:00:00+03:00 --allowance 0.15
```

Omitting `--start` uses the current time; an explicit start must include its UTC
offset. The command writes `reports/runtime_forecast.json` with stage order,
epoch sizes, stage durations, and cumulative training-only and planning finish
times in Moscow. This is a conditional forecast, not a record that training has
started. It assumes uninterrupted GPU access and excludes comprehensive final
test evaluation. Its allowance is not a statistical guarantee.

The older `reports/benchmark_clean.json`, `benchmark_noise.json` and
`benchmark_stress.json` describe the previous 80-mel setup. They should not be
used to schedule the current experiment. The earlier checkpoint I/O probe also
used that model and measured approximately 1.264 GiB per full checkpoint.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Golos filtering, splits, audits and benchmark samples |
| `prepare_sova.py` | Sova splits and combined Golos/Sova manifests |
| `prepare_noise.py` | Verified fan download and machine-ID splits |
| `configure.py` | Training-only tokenizer and three stage configurations |
| `audio_utils.py` | SNR mixing and NeMo online augmentation |
| `prepare_eval.py` | Reproducible fixed-noise development/test sets |
| `train.py` | Guarded training phases and bounded benchmarks |
| `run_stage.py` | Run/resume one stage; explicitly evaluate saved checkpoints |
| `run_experiment.py` | Sequential 10 + 25 + 5 fresh experiment |
| `extend_noise.py`, `extension_validation.py` | Continue from epoch 40 and select by fixed 10 dB development WER |
| `experiment_logging.py` | Progress, validation and checkpoint histories |
| `checkpoint_utils.py` | Configuration, phase and tokenizer identity checks |
| `evaluate.py` | Chunked transcription and corpus WER |
| `forecast.py` | Current 128-mel stage forecast using final prepared split sizes |
| `configs/` | Baseline, mixed and noise configurations |
| `reports/` | Preparation audits and verification reports |
| `tests/` | Split, augmentation, evaluation, pipeline and resume checks |
