"""Train only decoder/alignment variables on paired clean and actual attacked PNGs."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import (attack_path, decoder_pixels, examples, load_config,
                                  read_json, run_root, score, verify_attacks, verify_clean)
from experiment_utils import sha256_file
from model_io import WatermarkModel
from scripts.finetune_methods import export_model
from strength_experiment import empty_destination, write_csv, write_json
from tf_compat import tf
from training_graph import decoder_logits, decoder_parameter_groups


def selection_key(summary, quality):
    attack = summary[f'q{quality}']
    return attack['message_success'], attack['packet_bit_accuracy']


def verify_export(model_path, record, train_records):
    """Check actual checkpoint-to-export predictions, allowing float graph folding."""
    probes = train_records[:3]
    expected = []
    with WatermarkModel(ROOT / record['config']['source_model']) as restored:
        with restored.graph.as_default():
            saver = tf.train.Saver(var_list=tf.global_variables())
        saver.restore(restored.session, record['checkpoint'])
        for sample in probes:
            pixels = decoder_pixels(verify_clean(sample))
            expected.append((pixels, restored.encode_residual(pixels.astype(np.float32)/255., sample['bits']),
                             restored.decode(pixels), decoder_pixels(attack_path(sample, record['quality']))))
        attacked_predictions = [restored.decode(item[3]) for item in expected]
    differences = []
    with WatermarkModel(model_path) as exported:
        for sample, (pixels, residual, decoded, attacked_pixels), attacked_decoded in zip(probes, expected, attacked_predictions):
            actual = exported.encode_residual(pixels.astype(np.float32)/255., sample['bits'])
            np.testing.assert_allclose(actual, residual, atol=1e-6, rtol=1e-5)
            np.testing.assert_array_equal(exported.decode(pixels), decoded)
            np.testing.assert_array_equal(exported.decode(attacked_pixels), attacked_decoded)
            differences.append(float(np.max(np.abs(actual-residual))))
    record['export_verified'] = True
    record['export_residual_max_absolute_differences'] = differences
    record['export_note'] = 'Frozen graph folding can alter float rounding; learned encoder parameters remain bitwise fixed. Three clean and three attacked probe decoder outputs match the selected checkpoint.'
    record['export_verification_implementation_sha256'] = sha256_file(Path(__file__))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['clean_control', 'attack_adapted'], required=True)
    parser.add_argument('--verify-export-only', action='store_true')
    args = parser.parse_args()
    if args.verify_export_only:
        run_path = run_root() / args.method / 'run.json'
        record = read_json(run_path)
        if not record.get('encoder_parameters_bitwise_unchanged'):
            raise ValueError('Encoder freeze verification must have passed before export validation.')
        record = verify_export(record['saved_model'], record, examples('train'))
        write_json(run_path, record)
        print('Existing export verified:', record['export_residual_max_absolute_differences'], flush=True)
        return
    config = load_config()
    if config['clean_loss_weight'] != .5 or config['attacked_loss_weight'] != .5:
        raise ValueError('This paired batch implementation requires equal clean/attack weights.')
    source_files = read_json(run_root() / 'examples.json')['source_model_files']
    for relative, digest in source_files.items():
        if sha256_file(ROOT / config['source_model'] / relative) != digest:
            raise ValueError('Source encoder/model no longer matches cached examples.')
    quality = read_json(run_root() / 'attack_selection.json')['quality']
    train_records, validation_records = examples('train'), examples('validation')
    attack_manifests = {split: verify_attacks(records, quality, split)
                       for split, records in [('train', train_records), ('validation', validation_records)]}
    # Fully load checksummed training data before graph construction.
    clean = np.array([decoder_pixels(verify_clean(r)) for r in train_records])
    attacked = np.array([decoder_pixels(attack_path(r, quality)) for r in train_records])
    targets = np.array([r['bits'] for r in train_records], dtype=np.float32)
    run = empty_destination(run_root() / args.method)
    export = ROOT / 'saved_models' / f'decoder_v4_{args.method}'
    checkpoint = ROOT / 'checkpoints' / f'decoder_v4_{args.method}'
    if export.exists() or checkpoint.exists():
        raise FileExistsError('Existing model/checkpoint will not be overwritten.')
    checkpoint.mkdir(parents=True)
    rng = np.random.RandomState(config['seed'])
    history, validations = [], []
    record = {'method': args.method, 'config': config, 'quality': quality, 'status': 'building',
              'config_sha256': sha256_file(ROOT / 'configs/decoder_attack_v4.json'),
              'implementation_sha256': {p: sha256_file(ROOT / p) for p in
                  ['scripts/train_attacked_decoder.py', 'training_graph.py', 'decoder_attack_data.py']},
              'examples_sha256': sha256_file(run_root() / 'examples.json'),
              'attack_manifest_sha256': {split: sha256_file(run_root() / 'attacks' / f'q{quality}' / f'{split}_full.json')
                                         for split in attack_manifests}}
    write_json(run / 'run.json', record)
    with WatermarkModel(ROOT / config['source_model']) as model:
        with model.graph.as_default():
            tf.set_random_seed(config['seed'])
            losses = tf.nn.sigmoid_cross_entropy_with_logits(labels=model.secret, logits=decoder_logits(model))
            loss = tf.reduce_mean(losses)
            pairs, frozen = decoder_parameter_groups(model, loss)
            gradients, trainables = zip(*pairs)
            gradients, norm = tf.clip_by_global_norm(gradients, config['gradient_clip_norm'])
            before_names = {v.name for v in tf.global_variables()}
            operation = tf.train.AdamOptimizer(config['learning_rate']).apply_gradients(zip(gradients, trainables))
            optimizer = [v for v in tf.global_variables() if v.name not in before_names]
            frozen_before = model.session.run(frozen)
            learned_before = model.session.run(trainables)
            model.session.run(tf.variables_initializer(optimizer))
            for before, after in zip(learned_before, model.session.run(trainables)):
                np.testing.assert_array_equal(before, after)
            saver = tf.train.Saver(var_list=tf.global_variables(), max_to_keep=1)
            encoded = tf.clip_by_value(model.image + model.residual, 0, 1)
        record['trainable_variables'] = [v.name for v in trainables]
        record['frozen_variables'] = [v.name for v in frozen]
        rows, initial = score(model, validation_records, quality)
        write_csv(run / 'validation_0.csv', rows)
        validations.append({'step': 0, 'summary': initial})
        best, best_step = initial, 0
        saver.save(model.session, str(checkpoint / 'best'))
        record['status'] = 'training'
        write_json(run / 'run.json', record)
        start = time.perf_counter()
        for step in range(1, config['steps'] + 1):
            index = int(rng.randint(len(train_records)))
            second = clean[index] if args.method == 'clean_control' else attacked[index]
            batch = np.stack([clean[index], second]).astype(np.float32) / 255.
            labels = np.stack([targets[index], targets[index]])
            _, value, gradient_norm = model.session.run([operation, loss, norm],
                {model.image: batch, model.secret: labels})
            if not np.isfinite([value, gradient_norm]).all():
                raise ValueError('Nonfinite decoder training values.')
            history.append({'step': step, 'id': train_records[index]['id'], 'loss': float(value),
                            'gradient_norm': float(gradient_norm)})
            if step % 25 == 0:
                write_csv(run / 'training.csv', history)
                print(f'{args.method}: {step}/{config["steps"]}, loss={value:.5f}', flush=True)
            if step % config['validation_every'] == 0:
                rows, summary = score(model, validation_records, quality)
                write_csv(run / f'validation_{step}.csv', rows)
                validations.append({'step': step, 'summary': summary})
                eligible = summary['clean']['message_success'] >= initial['clean']['message_success']
                if eligible and selection_key(summary, quality) > selection_key(best, quality):
                    best, best_step = summary, step
                    saver.save(model.session, str(checkpoint / 'best'))
                write_json(run / 'validation.json', validations)
                print('Validation:', json.dumps(summary), 'best step', best_step, flush=True)
        record['training_and_validation_seconds'] = time.perf_counter() - start
        saver.restore(model.session, str(checkpoint / 'best'))
        for before, after in zip(frozen_before, model.session.run(frozen)):
            np.testing.assert_array_equal(before, after)
        record['encoder_parameters_bitwise_unchanged'] = True
        export_model(model, encoded, export)
        record.update({'status': 'complete', 'selected_step': best_step,
                       'initial_validation': initial, 'selected_validation': best,
                       'saved_model': str(export), 'checkpoint': str(checkpoint / 'best')})
        write_csv(run / 'training.csv', history)
        write_json(run / 'validation.json', validations)
        write_json(run / 'run.json', record)
    record = verify_export(export, record, train_records)
    write_json(run / 'run.json', record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
