"""Train a model on the cleaned data, without changing any of the paper's files.

Run these from the main project folder:

    python clean_data.py
    python train_clean.py --dataset Eedi_20_T34 --model SimpleKT --epochs 1 --device cuda:0
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from edustudio.atom_op.mid2cache import M2C_RandomDataSplit4KT
from edustudio.datatpl import KTInterCptUnfoldDataTPL
from edustudio.datatpl.utils import SpliterUtil
from edustudio.quickstart import run_edustudio


class M2C_CorrectSplit4KT(M2C_RandomDataSplit4KT):
    """The paper's split of students, with validation and test the right way round.

    The paper's version picks the same three groups but returns test as validation
    and validation as test.
    """

    def _divide_data_df_by_stu_one_fold(self, df_seq):
        students = pd.DataFrame({'stu_id:token': np.unique(df_seq['stu_id:token'])})
        train, valid, test = SpliterUtil.divide_data_df_one_fold(
            students, seed=self.m2c_cfg['seed'], shuffle=True,
            divide_scale_list=self.m2c_cfg['divide_scale_list'])
        return tuple(
            self._dict_index_flag(df_seq, np.isin(df_seq['stu_id:token'], part['stu_id:token']))
            for part in (train, valid, test))


class CleanDataTPL(KTInterCptUnfoldDataTPL):
    """The paper's data steps, with the corrected split in place of the original one."""
    default_cfg = {
        'mid2cache_op_seq': ['M2C_Label2Int', 'M2C_ReMapId', 'M2C_GenUnFoldKCSeq',
                             'M2C_BuildSeqInterFeats', M2C_CorrectSplit4KT],
        'M2C_BuildSeqInterFeats': KTInterCptUnfoldDataTPL.default_cfg['M2C_BuildSeqInterFeats'],
    }


def main():
    parser = argparse.ArgumentParser(description='Train a model on the cleaned data')
    parser.add_argument('--dataset', default='Eedi_20_T34',
                        choices=['Eedi_20_T34', 'Bridge2Algebra_0607', 'ASSIST_1213'])
    # The other models use the time column, which is now in days, so they need checking first
    parser.add_argument('--model', default='SimpleKT', choices=['SimpleKT', 'AKT', 'DKT'])
    parser.add_argument('--decay', default='exp',
                        choices=['exp', 'log', 'sig', 'inv', 'step', 'pol', 'rem', 'non'],
                        help='Forgetting curve (DKT has none, so it ignores this)')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--device', default='cpu', help="'cpu' or 'cuda:0'")
    args = parser.parse_args()

    dataset = f'{args.dataset}_clean'
    if not os.path.exists(f'data/{dataset}'):
        parser.error(f"data/{dataset} doesn't exist yet. Run this first: python clean_data.py")
    sys.argv = sys.argv[:1]  # edustudio reads sys.argv too, and doesn't know our options

    print(f'Training {args.model} on {dataset}: decay={args.decay}, '
          f'epochs={args.epochs}, device={args.device}')

    model_cfg = {'cls': args.model}
    if args.model != 'DKT':
        model_cfg['decay_function'] = args.decay
    run_edustudio(
        dataset=dataset,
        cfg_file_name=None,
        traintpl_cfg_dict={'cls': 'GeneralTrainTPL', 'device': args.device, 'epoch_num': args.epochs},
        datatpl_cfg_dict={'cls': CleanDataTPL},
        modeltpl_cfg_dict=model_cfg,
        evaltpl_cfg_dict={'clses': ['PredictionEvalTPL']},
    )


if __name__ == '__main__':
    main()
