"""Step 6: train every model for the report, and save the results as they finish.

Run it from the main project folder, after clean_data.py:

    python train_full.py --dataset Bridge2Algebra_0607 --out /content/drive/MyDrive/step6_results

That does 7 runs: SimpleKT, AKT and HawkesKT, each without forgetting ('non') and
with exponential forgetting ('exp'), and DKT. If it is interrupted, run the same
command again. It skips the runs that are already saved.

Each run gets its own folder:

    model.pth      the trained model, from its best epoch
    settings.json  every setting used
    history.json   the scores after each epoch
    train.log      everything that was printed
    result.json    the final scores (written last, so it marks a finished run)

<out>/results.csv lists all finished runs together.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import pandas as pd
import torch

from edustudio.quickstart import run_edustudio
from fixed_models import FIXED_MODELS
from train_fixed import pick_students

FULL_EPOCHS = 100  # training stops sooner, after 10 epochs without improvement
DRIVE = '/content/drive'
MODELS = ['SimpleKT', 'AKT', 'HawkesKT', 'DKT']


def get_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def train_one(args, model, decay, folder):
    """Train one model and copy everything worth keeping into its folder."""
    # DKT is the paper's own, because it already marks the right question.
    # It has no forgetting curve.
    model_cfg = {'cls': FIXED_MODELS.get(model, model)}
    if model != 'DKT':
        model_cfg['decay_function'] = decay
    if model == 'HawkesKT' and args.dataset == 'Eedi_20_T34':
        model_cfg['seconds_per_time_unit'] = 1  # Eedi has the order of answers, not real times

    start = time.time()
    cfg, scores = run_edustudio(
        dataset=f'{args.dataset}_clean',
        cfg_file_name=None,
        traintpl_cfg_dict={
            'cls': 'GeneralTrainTPL', 'device': args.device, 'epoch_num': args.epochs,
            'seed': args.seed,
            'unsave_best_epoch_pth': False},  # keep the trained model, which is deleted by default
        datatpl_cfg_dict={'cls': pick_students(args.students)},
        modeltpl_cfg_dict=model_cfg,
        evaltpl_cfg_dict={'clses': ['PredictionEvalTPL']},
        # The default ID is the time in seconds, so two runs started together would share a folder
        frame_cfg_dict={'ID': f'{os.path.basename(folder)}_{os.getpid()}'},
        return_cfg_and_result=True,
    )
    minutes = (time.time() - start) / 60

    run = f'{cfg.frame_cfg.archive_folder_path}/{cfg.frame_cfg.ID}'
    with open(f'{run}/history/0/history.json', encoding='utf-8') as f:
        history = json.load(f)
    best_epoch = max(history, key=lambda epoch: history[epoch]['auc'])
    os.makedirs(folder, exist_ok=True)
    shutil.copyfile(glob.glob(f'{run}/pths/0/best-epoch-*-for-auc.pth')[0], f'{folder}/model.pth')
    shutil.copyfile(f'{run}/history/0/history.json', f'{folder}/history.json')
    shutil.copyfile(f'{run}/{cfg.frame_cfg.ID}.log', f'{folder}/train.log')
    with open(f'{folder}/settings.json', 'w', encoding='utf-8') as f:
        f.write(cfg.dump_fmt())

    result = {
        'dataset': args.dataset, 'model': model, 'decay': decay, 'seed': args.seed,
        'valid_auc': history[best_epoch]['auc'],
        'test_auc': scores['auc'], 'test_acc': scores['acc'], 'test_rmse': scores['rmse'],
        'best_epoch': int(best_epoch), 'epochs_run': len(history), 'max_epochs': args.epochs,
        'students': args.students or 'all', 'minutes': round(minutes, 2),
        'device': args.device, 'commit': get_commit(), 'folder': os.path.basename(folder),
    }
    with open(f'{folder}/result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)


def write_table(out):
    """Rebuild results.csv from the finished runs."""
    rows = []
    for path in sorted(glob.glob(f'{glob.escape(out)}/*/result.json')):
        with open(path, encoding='utf-8') as f:
            rows.append(json.load(f))
    table = pd.DataFrame(rows)
    if rows:
        table.to_csv(f'{out}/results.csv', index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description='Train every model and save the results')
    parser.add_argument('--dataset', default='Bridge2Algebra_0607',
                        choices=['Eedi_20_T34', 'Bridge2Algebra_0607', 'ASSIST_1213'])
    parser.add_argument('--out', required=True, help='Folder to save to, such as one in Google Drive')
    parser.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    parser.add_argument('--decays', nargs='+', default=['non', 'exp'],
                        choices=['non', 'exp', 'log', 'sig', 'inv', 'step', 'pol'])
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--epochs', type=int, default=FULL_EPOCHS)
    parser.add_argument('--students', type=int, default=0,
                        help='Use only this many students, for a quick test (default: everyone)')
    parser.add_argument('--device', default='cuda:0', help="'cuda:0' or 'cpu'")
    parser.add_argument('--single-run', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not os.path.exists(f'data/{args.dataset}_clean'):
        parser.error(f'data/{args.dataset}_clean doesn\'t exist yet. '
                     f'Run this first: python clean_data.py --dataset {args.dataset}')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        parser.error('there is no GPU here. In Colab, choose Runtime > Change runtime type > T4 GPU. '
                     'To use the slower CPU anyway, add --device cpu')
    # Without this check, a forgotten Drive connection would save to Colab's temporary disk
    if os.path.abspath(args.out).startswith(DRIVE) and not os.path.isdir(f'{DRIVE}/MyDrive'):
        parser.error('Google Drive is not connected. Connect it first, then run this again')

    # Quick tests go in their own folder, so they never count as finished full runs
    out = args.out
    if args.epochs != FULL_EPOCHS or args.students:
        out = f'{out}/quick_test_{args.epochs}_epochs_{args.students or "all"}_students'
    os.makedirs(out, exist_ok=True)

    runs = [(m, d) for m in args.models for d in (['none'] if m == 'DKT' else args.decays)]
    if args.single_run:
        model, decay = runs[0]
        sys.argv = sys.argv[:1]  # edustudio reads sys.argv too, and doesn't know our options
        train_one(args, model, decay, f'{out}/{args.dataset}_{model}_{decay}_seed{args.seed}')
        return

    failed = []
    for number, (model, decay) in enumerate(runs, 1):
        name = f'{args.dataset}_{model}_{decay}_seed{args.seed}'
        if os.path.exists(f'{out}/{name}/result.json'):
            print(f'[{number}/{len(runs)}] {name}: already done, skipping', flush=True)
            continue
        print(f'[{number}/{len(runs)}] {name}: training', flush=True)
        # A separate process for each run, so that one crash can't stop the others
        command = [sys.executable, os.path.abspath(__file__), '--single-run',
                   '--dataset', args.dataset, '--out', args.out, '--models', model,
                   '--seed', str(args.seed), '--epochs', str(args.epochs),
                   '--students', str(args.students), '--device', args.device]
        if model != 'DKT':
            command += ['--decays', decay]
        if subprocess.run(command).returncode != 0:
            failed.append(name)
        write_table(out)

    table = write_table(out)
    print(f'\nSaved in {out}')
    if len(table):
        print(table[['dataset', 'model', 'decay', 'seed', 'valid_auc', 'test_auc',
                     'best_epoch', 'epochs_run', 'minutes']].round(4).to_string(index=False))
    if failed:
        sys.exit(f'\nThese runs FAILED, so scroll up to see why: {", ".join(failed)}')
    print('\nAll runs finished.')


if __name__ == '__main__':
    main()
