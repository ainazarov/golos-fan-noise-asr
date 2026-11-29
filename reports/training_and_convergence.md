# Training results and the case for further fine-tuning

The 40-epoch FastConformer run is complete. The clean Golos + Sova stage showed diminishing returns by epoch 25. Fan-noise fine-tuning was still improving recognition at epoch 5. For the course submission, use the final checkpoint. If the goal is a further reduction in fan-noise WER, the curves support a short continuation experiment.

## Held-out test results

Both checkpoints used the same 112-token vocabulary, 128-bin mel frontend and TDT decoder. They transcribed the same 13,387 Golos crowd, Golos far-field and Sova test recordings under each acoustic condition. WER is the total number of word errors divided by the total number of reference words.

| Test condition | After 10 clean Golos + 25 clean mixed epochs | After 5 additional fan-noise epochs |
|---|---:|---:|
| Original audio | 6.12% | 6.15% |
| Fan noise at 20 dB | 7.20% | 6.87% |
| Fan noise at 10 dB | 11.34% | 9.70% |
| Fan noise at 5 dB | 17.70% | 14.04% |

The largest gain was at 5 dB, where the final model made 2,653 fewer errors across 72,519 reference words. Clean speech incurred 24 additional errors. These results measure the combined effect of the extra epochs and their augmentation. The [paired test report](paired_test_results.md) gives the per-dataset results, checkpoint paths and SHA-256 hashes.

## Where learning slowed

![Training and validation curves across the 40 epochs](training_curves.png)

On clean Golos, development WER fell from 9.06% at epoch 5 to 5.56% at epoch 10. The next stage introduced Sova and evaluated on both datasets, so its curve has a different reference population. On this fixed clean mixed development set, TDT WER was **13.59%, 10.50%, 8.63%, 7.61% and 7.37%** at epochs 5, 10, 15, 20 and 25. The gains per five epochs shrank from 3.09 to 1.88 to 1.02 to **0.24 percentage points**. Epoch 25 still had the lowest measured WER. The learning rate had reached its scheduled floor of approximately 1e-6.

During the five noisy epochs, mean sampled training loss fell from 6.26 to 5.73 and mean training-batch TDT WER fell from 15.28% to 14.01%. The training job recorded development WER once in this stage, at epoch 5. [Epoch metrics from the full training logs](training_curves.json)

## Did the noisy stage plateau?

![Checkpoint-by-checkpoint development WER on clean and noisy audio](fan_noise_validation_curve.png)

After training, we decoded the same 3,287 mixed development recordings in their original form and with fixed 10 dB fan noise. Each checkpoint saw identical recordings, references, and noise waveforms. Epoch 0 is the final clean mixed checkpoint. The pooled score counts both versions of every recording.

| Fan-noise epochs completed | Clean WER | 10 dB WER | Pooled WER |
|---:|---:|---:|---:|
| 0 | 7.37% | 17.04% | 12.21% |
| 1 | 7.98% | 15.17% | 11.58% |
| 2 | 7.82% | 14.56% | 11.19% |
| 3 | 7.74% | 14.35% | 11.04% |
| 4 | 7.47% | 14.03% | 10.75% |
| 5 | 7.44% | 13.71% | 10.57% |

At 10 dB, every saved noisy checkpoint improved on its predecessor. The last epoch reduced WER by **0.32 percentage points**. Across 5,000 paired bootstrap resamples of development utterances, the 95% interval for this reduction was **0.09 to 0.55 points**. Clean WER changed by only 0.02 points in that epoch, with an interval from −0.15 to +0.19. These intervals describe variation across recordings for these checkpoints. They do not measure variation across training seeds or predict the gain from epoch 6. The recomputed final pooled score reproduces the original 10.57% validation result. [Checkpoint scores, error counts and bootstrap intervals](fan_noise_validation_curve.json)

## Training decision

**Keep epoch 40 as the submission checkpoint.** The clean stage was close to flat under its schedule. The noisy curve supports the possibility of another modest gain at 10 dB, with smaller gains than in the first noisy epoch. If additional fan robustness matters, budget **two more noisy epochs, roughly nine V100 hours** at the observed pace. Use a separate continuation from the final weights and specify a new low learning-rate schedule because the original cosine schedule is complete. Evaluate clean and fixed 10 dB development WER after each epoch. Choose any replacement using those development scores, with the clean result as a check on the tradeoff. Keep the existing test results as the record for the 40-epoch model.
