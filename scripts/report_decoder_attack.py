"""Write the bounded actual-attack adaptation findings and a scientific figure."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decoder_attack_data import attack_path, decoder_pixels, examples, load_config, read_json, run_root, verify_clean
from strength_experiment import empty_destination, write_json


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    config = load_config()
    selected = read_json(run_root() / 'selection.json')
    summaries = read_json(run_root() / 'holdout_results/summary.json')
    report = empty_destination(run_root() / 'report')
    quality = selected['quality']
    names = {'original': 'Original pretrained', 'clean_control': 'Clean-only control',
             'attack_adapted': 'Attack-adapted decoder'}
    lines = ['# Decoder adaptation to actual learned-compression attacks', '',
        'This pilot uses the upstream WatermarkAttacker `VAEWMAttacker` with the pretrained '
        '`bmshj2018-factorized` MSE model. It is learned compression/regeneration, not diffusion regeneration.', '',
        f'One fixed original encoder produced 360 distinct BCH-protected messages on 120 COCO covers: '
        '80 training, 20 validation, 20 evaluation covers, with three messages per cover. '
        'All versions of a cover stay in one split. Evaluation covers were previously examined under '
        'classical distortions in v3; they were excluded from v4 fitting and selection. '
        'The original pretrained model training provenance is not independently established.', '',
        f'Attack quality **{quality}** was selected using training covers only, by choosing the '
        'pilot raw-bit accuracy closest to 95%. Lower quality means stronger learned compression. '
        'The unchanged upstream class resizes to 512x512; outputs are resized back to 400x400 '
        'with Pillow bicubic for decoding. A resize-only control isolates this preprocessing.', '',
        'Both matched trials start from the same original model and use the same 400 seeded '
        'sample draws, learning rate 1e-5, and batch size two. The adapted trial pairs a clean '
        'and attacked version of each message with equal loss weights; the control uses '
        'two copies of the clean version. Only decoder and alignment parameters can change. '
        'Encoder parameters are checked bitwise unchanged. Original learned parameters are '
        'never reinitialized. Optimizer state starts fresh.', '',
        'Freezing inference exports can change floating-point rounding through graph folding. '
        'Export residuals are checked against the selected checkpoint with absolute tolerance '
        '1e-6 and relative tolerance 1e-5; decoded bits must match on three clean and three '
        'attacked probes. Measured export differences are recorded separately from the strict '
        'encoder-parameter freeze check.', '',
        'Checkpoints are evaluated every 100 updates. Selection maximizes complete-message '
        'recovery at the selected attack, breaking ties with raw packet-bit accuracy, and '
        'requires no reduction in clean validation message count. Step zero is retained '
        'if no eligible improvement occurs. Selections are frozen before holdout attacks.', '',
        '| Method | Selected update | Clean validation messages | Selected-attack validation messages |',
        '|---|---:|---:|---:|']
    for name in ['clean_control', 'attack_adapted']:
        run = read_json(run_root() / name / 'run.json')
        summary = run['selected_validation']
        lines.append(f"| {names[name]} | {run['selected_step']} | {summary['clean']['message_success']}/60 | {summary[f'q{quality}']['message_success']}/60 |")
    original = summaries['original'][f'q{quality}']
    adapted = summaries['attack_adapted'][f'q{quality}']
    control = summaries['clean_control'][f'q{quality}']
    lines += ['', f"At the selected attack on evaluation images, the original recovered "
        f"**{original['message_success']}/60** messages with **{original['packet_bit_errors']}** raw errors; "
        f"the adapted decoder recovered **{adapted['message_success']}/60** with "
        f"**{adapted['packet_bit_errors']}** errors; the clean-only control recovered "
        f"**{control['message_success']}/60** with **{control['packet_bit_errors']}** errors. "
        'An error-count reduction without a message-count increase is an improvement in '
        'decoding margin on these examples, not demonstrated additional successful messages.', '']
    lines += ['', '## Evaluation: paired covers and messages', '',
        'Each condition has 60 messages on 20 covers. Complete-message success requires '
        'the exact original payload after BCH correction. Raw accuracy excludes four padding bits.', '',
        '| Condition | Method | Complete messages | Raw packet accuracy | Bit errors / 5,760 |',
        '|---|---|---:|---:|---:|']
    conditions = ['clean', 'resize_only', 'jpeg70'] + [f'q{q}' for q in config['attack']['pilot_qualities']]
    for condition in conditions:
        for name in names:
            s = summaries[name][condition]
            lines.append(f"| {condition} | {names[name]} | {s['message_success']}/{s['count']} | {100*s['packet_bit_accuracy']:.3f}% | {s['packet_bit_errors']} |")
    lines += ['', '![Paired evaluation results](holdout_comparison.png)', '',
        '## Limits', '',
        'This is a small single-seed pilot, not evidence of universal robustness or statistical '
        'significance. Messages from the same cover are correlated. Two evaluation attack qualities '
        'were not used in decoder fitting, but all qualities use the same compression architecture. '
        'Training and evaluation payloads are random seven-character ASCII alphanumeric strings; '
        'format priors can help decoding, and arbitrary binary or other UTF-8 payloads are not tested. '
        'Diffusion regeneration, other attack architectures, and broader payload/cover diversity '
        'remain untested. Decoder-only training cannot reconstruct watermark information that '
        'an attack has completely erased. No adaptation decision should be retuned on these evaluation results.', '',
        'Source: https://github.com/XuandongZhao/WatermarkAttacker', '']
    (report / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(report / 'comparison.json', summaries)
    x = np.arange(len(conditions))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for i, name in enumerate(names):
        offset = (i-1)*.25
        axes[0].bar(x+offset, [100*summaries[name][c]['message_success']/summaries[name][c]['count'] for c in conditions],
                    width=.24, label=names[name])
        axes[1].plot(x, [100*summaries[name][c]['packet_bit_accuracy'] for c in conditions], marker='o', label=names[name])
    axes[0].set_ylabel('Complete messages recovered (%)')
    axes[0].set_ylim(0, 105)
    axes[1].set_ylabel('Raw packet-bit accuracy (%)')
    minimum = min(100*summaries[name][c]['packet_bit_accuracy'] for name in names for c in conditions)
    axes[1].set_ylim(max(0, np.floor(minimum-.25)), 100.1)
    for axis in axes:
        axis.set_xticks(x, conditions)
        axis.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Decoder-only adaptation: 20 evaluation covers, three messages each')
    for extension in ['png', 'svg']:
        fig.savefig(report / f'holdout_comparison.{extension}', dpi=170)
    plt.close(fig)
    # Fixed first training example avoids selecting a flattering evaluation cover.
    record = examples('train', pilot=True)[0]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), constrained_layout=True)
    for axis, (label, pixels) in zip(axes, [('Watermarked', decoder_pixels(verify_clean(record)))] +
        [(f'Attack quality {q}', decoder_pixels(attack_path(record, q))) for q in config['attack']['pilot_qualities']]):
        axis.imshow(pixels)
        axis.set_title(label)
        axis.axis('off')
    fig.savefig(report / 'attack_examples.png', dpi=160)
    print(report / 'report.md')


if __name__ == '__main__':
    main()
