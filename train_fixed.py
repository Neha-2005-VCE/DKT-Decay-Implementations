"""Step 4: train the corrected models on the cleaned data.

Run these from the main project folder, after clean_data.py:

    python test_fixed_models.py
    python train_fixed.py --model SimpleKT --students 500 --epochs 1

The second line is a quick test on 500 students. Leave out --students to use everyone.
"""
import argparse
import os
import sys

import numpy as np
import torch

from edustudio.quickstart import run_edustudio
from fixed_models import FIXED_MODELS
from train_clean import CleanDataTPL


def pick_students(count):
    """The clean data, or only `count` randomly chosen students from it."""
    class FewerStudents(CleanDataTPL):
        @classmethod
        def load_data(cls, cfg):
            tables = super().load_data(cfg)
            df = tables['df']
            everyone = np.unique(df['stu_id:token'])
            if count < len(everyone):
                chosen = np.random.default_rng(2023).choice(everyone, count, replace=False)
                tables['df'] = df[df['stu_id:token'].isin(chosen)].reset_index(drop=True)
            return tables
    return FewerStudents if count else CleanDataTPL


def main():
    parser = argparse.ArgumentParser(description='Train a corrected model on the cleaned data')
    parser.add_argument('--dataset', default='Eedi_20_T34',
                        choices=['Eedi_20_T34', 'Bridge2Algebra_0607', 'ASSIST_1213'])
    parser.add_argument('--model', default='SimpleKT', choices=list(FIXED_MODELS))
    parser.add_argument('--decay', default='exp',
                        choices=['exp', 'log', 'sig', 'inv', 'step', 'pol', 'rem', 'non'],
                        help="Forgetting curve ('non' and 'rem' both mean no forgetting)")
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--students', type=int, default=0,
                        help='Use only this many students, for a quick test (default: everyone)')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu',
                        help="'cpu' or 'cuda:0' (default: the GPU if there is one)")
    args = parser.parse_args()

    dataset = f'{args.dataset}_clean'
    if not os.path.exists(f'data/{dataset}'):
        parser.error(f"data/{dataset} doesn't exist yet. Run this first: python clean_data.py")
    sys.argv = sys.argv[:1]  # edustudio reads sys.argv too, and doesn't know our options

    print(f'Training corrected {args.model} on {dataset}: decay={args.decay}, '
          f'epochs={args.epochs}, students={args.students or "all"}, device={args.device}')

    model_cfg = {'cls': FIXED_MODELS[args.model], 'decay_function': args.decay}
    if args.model == 'HawkesKT' and args.dataset == 'Eedi_20_T34':
        model_cfg['seconds_per_time_unit'] = 1  # Eedi has the order of answers, not real times
    run_edustudio(
        dataset=dataset,
        cfg_file_name=None,
        traintpl_cfg_dict={'cls': 'GeneralTrainTPL', 'device': args.device, 'epoch_num': args.epochs},
        datatpl_cfg_dict={'cls': pick_students(args.students)},
        modeltpl_cfg_dict=model_cfg,
        evaltpl_cfg_dict={'clses': ['PredictionEvalTPL']},
    )


if __name__ == '__main__':
    main()
