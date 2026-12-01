"""Bounded warm-start trials from the exact verified community SavedModel."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment_utils import load_cover, sha256_file
from model_io import WatermarkModel
from strength_experiment import empty_destination, runtime_metadata, write_csv, write_json
from tf_compat import tf
from training_graph import decoder_on, distort, perceptual_loss


def training_data(config):
    manifest_path = ROOT / config['manifest']
    manifest = json.loads(manifest_path.read_text())
    entries = sorted([e for e in manifest['images'] if e['split'] == 'train'], key=lambda e: e['path'])
    if len(entries) != 275:
        raise ValueError('Expected 275 training covers; do not use validation or holdout covers.')
    source = Path(manifest['source_dir'])
    for entry in entries:
        if sha256_file(source / entry['path']) != entry['sha256']:
            raise ValueError('Training image checksum mismatch.')
    return entries, source


def stage_at(config, method, step):
    if method['distortion_schedule'] == 'fixed':
        return config['fixed_distortions'], 'fixed'
    fraction = step / config['steps']
    for index, stage in enumerate(config['curriculum_distortions']):
        if fraction < stage['end_fraction']:
            return stage, f'curriculum_{index + 1}'
    return config['curriculum_distortions'][-1], 'curriculum_3'


def export_model(model, encoded, directory):
    outputs = {'stegastamp': encoded, 'residual': model.residual, 'decoded': model.decoded}
    with model.graph.as_default():
        frozen = tf.graph_util.convert_variables_to_constants(
            model.session, model.graph.as_graph_def(), [tensor.op.name for tensor in outputs.values()])
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(frozen, name='')
        with tf.Session(graph=graph) as session:
            tf.saved_model.simple_save(session, str(directory),
                inputs={'image': graph.get_tensor_by_name(model.image.name),
                        'secret': graph.get_tensor_by_name(model.secret.name)},
                outputs={name: graph.get_tensor_by_name(tensor.name) for name, tensor in outputs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['control', 'recovery_loss', 'curriculum'], required=True)
    parser.add_argument('--probe', action='store_true', help='Five timed steps only; no learned export')
    args = parser.parse_args()
    config_path = ROOT / 'configs/training_methods_v3.json'
    config = json.loads(config_path.read_text())
    method = config['methods'][args.method]
    entries, source = training_data(config)
    label = args.method + ('_probe' if args.probe else '')
    run = empty_destination(ROOT / 'experiments' / f'finetune_v3_{label}')
    export = ROOT / 'saved_models' / f'finetune_v3_{args.method}'
    checkpoint = ROOT / 'checkpoints' / f'finetune_v3_{args.method}'
    if not args.probe and (export.exists() or checkpoint.exists()):
        raise FileExistsError('Refusing to overwrite an existing learned model/checkpoint.')
    lpips_path = ROOT / '.cache/lpips/net-lin_alex_v0.1.pb'
    if not lpips_path.is_file():
        raise FileNotFoundError('LPIPS graph is not cached in the project.')
    random = np.random.RandomState(config['seed'])
    steps = 5 if args.probe else config['steps']
    record = {**runtime_metadata(), 'method': args.method, 'config': config,
              'config_sha256': sha256_file(config_path), 'manifest_sha256': sha256_file(ROOT / config['manifest']),
              'lpips_sha256': sha256_file(lpips_path), 'steps': steps, 'probe': args.probe,
              'status': 'building', 'training_cover_count': len(entries)}
    write_json(run / 'run.json', record)
    with WatermarkModel(ROOT / config['source_model']) as model:
        with model.graph.as_default():
            tf.set_random_seed(config['seed'])
            variables = model.graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
            source_hashes = {p.relative_to(ROOT / config['source_model']).as_posix(): sha256_file(p)
                             for p in (ROOT / config['source_model']).rglob('*') if p.is_file()}
            record['source_model_sha256'] = source_hashes
            quality = tf.placeholder(tf.float32, [], name='finetune_jpeg_quality')
            noise_std = tf.placeholder(tf.float32, [], name='finetune_noise_std')
            resize_scale = tf.placeholder(tf.float32, [], name='finetune_resize_scale')
            blur_sigma = tf.placeholder(tf.float32, [], name='finetune_blur_sigma')
            encoded = tf.clip_by_value(model.image + model.residual, 0, 1, name='finetune_encoded')
            rounded = encoded + tf.stop_gradient(tf.floor(encoded * 255) / 255 - encoded)
            attacked = distort(rounded, quality, noise_std, resize_scale, blur_sigma)
            clean_logits = decoder_on(model, rounded, 'finetune_clean_decoder')
            attacked_logits = decoder_on(model, attacked, 'finetune_attacked_decoder')
            clean_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=model.secret, logits=clean_logits))
            attacked_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=model.secret, logits=attacked_logits))
            message_loss = .5 * clean_loss + .5 * attacked_loss
            image_loss = tf.reduce_mean(tf.square(tf.image.rgb_to_yuv(encoded) - tf.image.rgb_to_yuv(model.image)))
            lpips_loss = perceptual_loss(model.image, encoded, lpips_path)
            loss = (config['yuv_loss_weight'] * image_loss + config['lpips_loss_weight'] * lpips_loss
                    + method['message_loss_weight'] * message_loss)
            gradients = tf.gradients(loss, variables)
            if any(gradient is None for gradient in gradients):
                raise ValueError('Fine-tuning graph has disconnected trainable variables.')
            gradients, norm = tf.clip_by_global_norm(gradients, config['gradient_clip_norm'])
            old_names = {v.name for v in tf.global_variables()}
            step_variable = tf.Variable(0, trainable=False, name='finetune_step')
            operation = tf.train.AdamOptimizer(config['learning_rate']).apply_gradients(
                zip(gradients, variables), global_step=step_variable)
            new_variables = [v for v in tf.global_variables() if v.name not in old_names]
            # Crucial: initialize only optimizer/counter state, never the restored model.
            model.session.run(tf.variables_initializer(new_variables))
            saver = tf.train.Saver(var_list=tf.global_variables(), max_to_keep=1)
        record['status'] = 'training'
        write_json(run / 'run.json', record)
        history = []
        start = time.perf_counter()
        for step in range(steps):
            entry = entries[random.randint(len(entries))]
            bits = random.binomial(1, .5, (1, 100)).astype(np.float32)
            uniform = random.uniform(size=4)
            stage, stage_name = stage_at(config, method, step)
            names = ['jpeg_quality', 'noise_std', 'resize_scale', 'blur_sigma']
            values = {name: stage[name][0] + uniform[i] * (stage[name][1] - stage[name][0])
                      for i, name in enumerate(names)}
            feed = {model.image: [load_cover(source / entry['path'])], model.secret: bits,
                    quality: values['jpeg_quality'], noise_std: values['noise_std'],
                    resize_scale: values['resize_scale'], blur_sigma: values['blur_sigma']}
            step_start = time.perf_counter()
            _, total, msg, img, perceptual, grad_norm = model.session.run(
                [operation, loss, message_loss, image_loss, lpips_loss, norm], feed)
            if not np.isfinite([total, msg, img, perceptual, grad_norm]).all():
                raise ValueError('Nonfinite training values; stopping trial.')
            history.append({'step': step + 1, 'image': entry['path'], 'stage': stage_name,
                            'loss': float(total), 'message_loss': float(msg), 'image_loss': float(img),
                            'lpips_loss': float(perceptual), 'gradient_norm': float(grad_norm),
                            'seconds': time.perf_counter() - step_start, **values})
            if (step + 1) % 10 == 0 or args.probe:
                write_csv(run / 'training.csv', history)
                print(f'{label}: {step + 1}/{steps}; loss={total:.5f}; seconds={history[-1]["seconds"]:.2f}', flush=True)
        write_csv(run / 'training.csv', history)
        record['training_seconds'] = time.perf_counter() - start
        if not args.probe:
            checkpoint.mkdir(parents=True, exist_ok=False)
            with model.graph.as_default():
                saver.save(model.session, str(checkpoint / 'model'), global_step=config['steps'])
            export_model(model, encoded, export)
            record['checkpoint'] = str(checkpoint)
            record['saved_model'] = str(export)
        record['status'] = 'probe_complete' if args.probe else 'complete'
        write_json(run / 'run.json', record)
        print(json.dumps({k: v for k, v in record.items() if k in ['status', 'steps', 'training_seconds', 'saved_model']}, indent=2))


if __name__ == '__main__':
    main()
