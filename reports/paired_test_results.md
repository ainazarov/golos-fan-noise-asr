# Paired fan-noise test results for epochs 35 and 40

The FastConformer hybrid TDT/CTC model uses tokenizer 112 and 128 mel features. It trained from scratch for 10 epochs on clean Golos and continued for 25 on clean Golos + Sova. Five more epochs with online fan-noise augmentation (50% probability, 5–20 dB SNR) produced the epoch-40 checkpoint. The final submission includes the epoch-35 general model and the epoch-42 expert from a subsequent two-epoch continuation. [Final HW1 report](../HW1_Nazarov_112.pdf)

Both checkpoints decoded the same 13,387 held-out recordings per condition using TDT. The test covers 9,994 Golos crowd, 1,916 Golos far-field and 1,477 Sova recordings. At each noise level both checkpoints received identical waveforms. The comparison measures the combined effect of the additional five epochs and their augmentation.

WER pools word errors across recordings and divides by reference words. A positive reduction means the noise checkpoint made fewer errors.

| Condition | Reference words | Errors before | Errors after | WER before | WER after | Reduction (pp) | Relative reduction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | 72,519 | 4,439 | 4,463 | 6.12% | 6.15% | -0.03 | -0.54% |
| 20 dB | 72,519 | 5,220 | 4,980 | 7.20% | 6.87% | +0.33 | +4.60% |
| 10 dB | 72,519 | 8,227 | 7,031 | 11.34% | 9.70% | +1.65 | +14.54% |
| 5 dB | 72,519 | 12,834 | 10,181 | 17.70% | 14.04% | +3.66 | +20.67% |

## WER by domain

| Condition | Domain | WER before | WER after | Reduction (pp) |
|---|---|---:|---:|---:|
| Clean | crowd | 4.38% | 4.34% | +0.04 |
| Clean | farfield | 12.41% | 12.59% | -0.18 |
| Clean | sova | 8.67% | 8.90% | -0.23 |
| 20 dB | crowd | 4.87% | 4.78% | +0.09 |
| 20 dB | farfield | 13.31% | 12.98% | +0.33 |
| 20 dB | sova | 12.00% | 10.80% | +1.20 |
| 10 dB | crowd | 7.52% | 6.51% | +1.00 |
| 10 dB | farfield | 18.90% | 17.37% | +1.53 |
| 10 dB | sova | 20.77% | 16.68% | +4.09 |
| 5 dB | crowd | 12.28% | 9.55% | +2.73 |
| 5 dB | farfield | 25.69% | 23.03% | +2.66 |
| 5 dB | sova | 32.69% | 25.01% | +7.68 |

## Model files on the training server

**Before fan-noise fine-tuning**

`/tf/ai_nazarov/proj1/runs/mixed_20261121T233847Z/checkpoints/epoch=24-step=497900.ckpt`

SHA-256 `a3f15623b9480bfd850ff6f016f8d938d84f0d4058738612b262db62a20dd50e`

**Epoch 40, after five fan-noise epochs**

`/tf/ai_nazarov/proj1/runs/noise_20261126T193432Z/checkpoints/epoch=04-step=99580.ckpt`

SHA-256 `e877c6e02fb1267b9281f4f2508cc43a281927d43dadc1c9d8164947ccd2f063`

Verified 24 prediction files and 107,096 predictions against the test manifests and saved checkpoint identities.
