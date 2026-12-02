"""Continue the final noise checkpoint in a new run, selecting on 10 dB dev WER."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time


def block_stop_reason(noisy_wer, baseline, seconds_left, seconds_per_epoch, threshold):
    """Review pairs of completed epochs against the best at the start of each pair."""
    if len(noisy_wer) % 2 or not noisy_wer:
        return None
    previous = min([baseline, *noisy_wer[:-2]])
    if previous - min(noisy_wer[-2:]) < threshold:
        return '10 dB improvement below the two-epoch threshold'
    if seconds_left < 2 * seconds_per_epoch * 1.15:
        return 'insufficient time for another two-epoch block'
    return None


def main():
    from train import (AuditedModelCheckpoint, CheckpointIdentity, CSVLogger,
                       EncDecHybridRNNTCTCBPEModel, OmegaConf, TensorBoardLogger,
                       TrainingProgress, configuration_sha256, file_sha256, open_dict,
                       pl, register_fan_noise, runtime_metadata, torch,
                       validate_checkpoint_identity)
    from extension_validation import SplitDevelopmentWER
    from run_stage import utc_now, write_json

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--control', type=Path, help='Use the original supervised run ledger')
    mode.add_argument('--from-epoch40', type=Path,
                      help='Replay the two observed extra epochs from a completed project noise checkpoint')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    replay = args.from_epoch40 is not None
    if replay:
        source = args.from_epoch40.resolve(strict=True)
        if source.parent.name != 'checkpoints' or source.parent.parent.parent != root / 'runs':
            parser.error('Expected the final noise checkpoint under this project’s runs directory')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        control = root / 'assets' / ('noise_extension_' + stamp)
        control.mkdir(parents=True, exist_ok=False)
        write_json(control / 'status.json', {
            'state': 'starting', 'source_checkpoint': str(source), 'source_sha256': file_sha256(source),
            'run_dir': str(root / 'runs' / control.name), 'max_extra_epochs': 12,
            'minimum_two_epoch_gain_pp': 0.15,
        })
    else:
        control = args.control.resolve(strict=True)
    if control.parent != root / 'assets':
        parser.error('Control directory must be under project assets/')
    status_path = control / 'status.json'
    status = json.loads(status_path.read_text())
    deadline = math.inf if replay else datetime.fromisoformat(status['deadline_utc']).timestamp()
    assert status['state'] == 'starting' and deadline > time.time()
    run = Path(status['run_dir']).resolve()
    assert run.parent == root / 'runs' and run.name.startswith('noise_extension_')
    run.mkdir(exist_ok=False)
    source = Path(status['source_checkpoint']).resolve()
    if not replay:
        pair = json.loads((root / 'reports/paired_test_results.json').read_text())
        assert source == Path(pair['checkpoints']['noise']['path'])
        assert file_sha256(source) == status['source_sha256'] == pair['checkpoints']['noise']['sha256']
        before = json.loads((root / 'reports/fan_noise_validation_curve.json').read_text())['checkpoints'][-1]
        assert before['checkpoint'] == str(source)
    cfg = OmegaConf.load(source.parent.parent / 'resolved_config.yaml')
    with open_dict(cfg):
        cfg.seed = 43
        cfg.trainer.max_epochs = status['max_extra_epochs']
        cfg.trainer.check_val_every_n_epoch = 1
        cfg.trainer.num_sanity_val_steps = 0
        cfg.model.validation_ds.batch_size = 19
        cfg.model.validation_ds.drop_last = False
        cfg.model.optim.lr = 5e-6
        cfg.model.optim.sched.warmup_steps = 250
    manifest = Path(cfg.model.validation_ds.manifest_filepath)
    assert manifest == root / 'data/val_mixed_selection.jsonl'
    assert cfg.model.optim.sched.min_lr == 1e-6
    assert int(cfg.model.preprocessor.features) == int(cfg.model.encoder.feat_in) == 128
    identity = file_sha256(root / 'tokenizer112/tokenizer.model')
    conf_hash = configuration_sha256(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.save(cfg, run / 'resolved_config.yaml')
    register_fan_noise()
    pl.seed_everything(cfg.seed, workers=True)
    split = SplitDevelopmentWER(run, manifest, epoch_offset=40)
    class Review(pl.Callback):
        def on_train_start(self, trainer, module):
            self.start = time.monotonic()
        def on_validation_end(self, trainer, module):
            if trainer.sanity_checking:
                return
            scores = [json.loads(line)['fan_10db']['wer_pct'] for line in
                      (run / 'noise_metrics.jsonl').read_text().splitlines() if line.strip()]
            assert len(scores) == trainer.current_epoch + 1
            stop = block_stop_reason(scores, status['reference_10db_wer_pct'],
                                     deadline - time.time(), (time.monotonic()-self.start)/len(scores),
                                     status['minimum_two_epoch_gain_pp'])
            if replay and len(scores) == 2 and not stop:
                stop = 'completed the two additional epochs in the submitted experiment'
            status.update(last_validation=split.latest, updated_utc=utc_now())
            if stop:
                status['stop_reason'] = stop
                trainer.should_stop = True
            write_json(status_path, status)

    stamp = run.name.removeprefix('noise_extension_')
    checkpoints = AuditedModelCheckpoint(run_dir=run, dirpath=str(run/'checkpoints'), monitor=None,
        save_top_k=-1, save_last=True, filename='epoch={epoch:02d}-step={step}', every_n_epochs=1,
        save_on_train_epoch_end=True, auto_insert_metric_name=False)
    callbacks = [CheckpointIdentity(identity, 'noise_extension', conf_hash), TrainingProgress(run, stamp),
                 split, Review(), checkpoints]
    loggers = [TensorBoardLogger(save_dir=str(run), name='tensorboard', version=''),
               CSVLogger(save_dir=str(run), name='csv', version=stamp, flush_logs_every_n_steps=50)]
    trainer = pl.Trainer(**OmegaConf.to_container(cfg.trainer, resolve=True), logger=loggers,
                         callbacks=callbacks, default_root_dir=str(run))
    model = EncDecHybridRNNTCTCBPEModel(cfg=cfg.model, trainer=trainer)
    assert model.tokenizer.vocab_size == 112
    weights = torch.load(source, map_location='cpu', weights_only=False)
    if replay and weights.get('epoch') != 4:
        raise ValueError('Expected the fifth completed epoch of the noise stage')
    validate_checkpoint_identity(weights.get('proj1'), tokenizer_sha256=identity, phase='noise',
        config_sha256=configuration_sha256(OmegaConf.to_container(
            OmegaConf.load(source.parent.parent/'resolved_config.yaml'), resolve=True)))
    model.load_state_dict(weights['state_dict'], strict=True)
    del weights
    metadata = dict(phase='noise_extension', init_checkpoint=str(source), init_checkpoint_sha256=status['source_sha256'],
        tokenizer_sha256=identity, config_sha256=conf_hash, seed=cfg.seed, max_epochs=cfg.trainer.max_epochs,
        mel_bins=128, batch_size=cfg.model.train_ds.batch_size, accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
        created_utc=utc_now(), runtime=runtime_metadata(root), optimizer_policy='fresh AdamW and cosine schedule')
    write_json(run / 'run_metadata.json', metadata)

    ref = SplitDevelopmentWER(control/'reference_validation', manifest, epoch_offset=39)
    ref_trainer = pl.Trainer(devices=1, accelerator='gpu', precision=32, logger=False, callbacks=[ref],
                             enable_checkpointing=False, enable_progress_bar=False, default_root_dir=str(control))
    ref_trainer.validate(model, dataloaders=model.val_dataloader(), verbose=False)
    if not replay:
        for key in ('clean','fan_10db'):
            a,b = ref.latest[key],before[key]
            if a['words'] != b['words'] or a['records'] != b['records'] or abs(a['wer_pct']-b['wer_pct']) > 0.1:
                raise ValueError(f'Epoch-40 reference mismatch for {key}: {a} vs {b}')
    model.set_trainer(trainer)
    status.update(state='training', trainer_pid=os.getpid(), verified_reference=ref.latest,
                  reference_10db_wer_pct=ref.latest['fan_10db']['wer_pct'], updated_utc=utc_now())
    write_json(status_path, status)
    trainer.fit(model)
    history = [json.loads(s) for s in (run/'noise_metrics.jsonl').read_text().splitlines() if s.strip()]
    saved = {row['epoch']: row for row in map(json.loads, (run/'checkpoint_history.jsonl').read_text().splitlines())}
    candidates = [(status['reference_10db_wer_pct'], 40, source)]
    for row in history:
        path = run/saved[row['epoch']]['checkpoint']
        assert path.is_file() and math.isfinite(row['fan_10db']['wer_pct'])
        candidates.append((row['fan_10db']['wer_pct'], row['overall_epoch'], path))
    assert file_sha256(source) == status['source_sha256']
    wer, epoch, path = min(candidates)
    status.update(state='complete', finished_utc=utc_now(), selected_checkpoint=str(path),
                  selected_overall_epoch=epoch, selected_10db_wer_pct=wer,
                  completed_extra_epochs=len(history), stop_reason=status.get('stop_reason','epoch budget reached'))
    write_json(run/'extension_result.json', status)
    write_json(status_path,status)


if __name__ == '__main__':
    main()
