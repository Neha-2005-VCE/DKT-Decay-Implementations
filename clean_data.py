"""Step 3: clean the student answer data.

Run it from the main project folder:

    python clean_data.py

The original files in data/ are only read, never changed. For each dataset this makes:

    data/<dataset>_clean/middata/     tables that train_clean.py trains on
    clean_files/clean_<dataset>.parquet   table for Person 2
"""
import argparse
import ast
import os

import numpy as np
import pandas as pd

from edustudio.datatpl.utils.spliter_util import SpliterUtil

MS_PER_DAY = 24 * 60 * 60 * 1000

# file: which answer table to read
# real_time: True if start_timestamp is a real time in milliseconds,
#            False if it only gives the order of the answers
DATASETS = {
    'Eedi_20_T34': {'file': 'Eedi_20_T34.inter.csv', 'real_time': False},
    'Bridge2Algebra_0607': {'file': 'Bridge2Algebra_0607.inter_ORI.csv', 'real_time': True},
    'ASSIST_1213': {'file': 'ASSIST_1213.inter.csv', 'real_time': True},
}

# These must match M2C_RandomDataSplit4KT, so that everyone uses the same split
SPLIT_SEED = 2023
SPLIT_SCALE = [7, 1, 2]

MIN_TRAIN_ANSWERS = 10  # questions with fewer answers than this get DEFAULT_DIFFICULTY
DEFAULT_DIFFICULTY = 2


def parse_skills(value):
    """Turn '39,47,48' or '[39, 47, 48]' into the sorted tuple (39, 47, 48)."""
    value = str(value)
    skills = ast.literal_eval(value) if value.startswith('[') else value.split(',')
    return tuple(sorted({int(s) for s in skills}))


def load(name):
    folder = f'data/{name}/middata'
    answers = pd.read_csv(f"{folder}/{DATASETS[name]['file']}").rename(columns={
        'stu_id:token': 'stu_id', 'exer_id:token': 'question_id', 'label:float': 'correct',
        'start_timestamp:float': 'time', 'order_id:token': 'order'})
    questions = pd.read_csv(f'{folder}/{name}.exer.csv').rename(columns={
        'exer_id:token': 'question_id', 'cpt_seq:token_seq': 'skill_ids'})
    return (answers[['stu_id', 'question_id', 'correct', 'time', 'order']],
            questions[['question_id', 'skill_ids']].dropna())


def add_topic(answers, questions):
    """One topic per question: questions with exactly the same skills share a topic."""
    skills = questions['skill_ids'].apply(parse_skills)
    topic_of = {s: i for i, s in enumerate(sorted(skills.unique()))}
    questions = questions.assign(
        topic_id=[topic_of[s] for s in skills],
        skill_ids=skills.apply(lambda s: ','.join(map(str, s))))
    # An inner merge drops answers whose question has no skills listed
    return answers.merge(questions, on='question_id', how='inner', validate='many_to_one')


def add_split(df):
    """Put each student in train, valid or test, exactly as the training code does."""
    students = pd.DataFrame({'stu_id': np.unique(df['stu_id'])})
    parts = SpliterUtil.divide_data_df_one_fold(
        students, divide_scale_list=SPLIT_SCALE, seed=SPLIT_SEED, shuffle=True)
    split_of = {s: name for name, part in zip(('train', 'valid', 'test'), parts) for s in part['stu_id']}
    return df.assign(split=df['stu_id'].map(split_of))


def add_difficulty(df):
    """0 = easiest, 4 = hardest, from training students' answers only."""
    stats = df[df['split'] == 'train'].groupby('question_id')['correct'].agg(['mean', 'size'])
    wrong_share = 1 - stats.loc[stats['size'] >= MIN_TRAIN_ANSWERS, 'mean']
    # Rank the questions and cut the ranking into five equal groups. Questions with
    # the same share of wrong answers always land in the same group.
    level = np.ceil(wrong_share.rank(pct=True) * 5).astype(int) - 1
    return df.assign(
        difficulty=df['question_id'].map(level).fillna(DEFAULT_DIFFICULTY).astype(int))


def last_answer_auc(df):
    """AUC of guessing that each answer is the same as the student's previous one."""
    from sklearn.metrics import roc_auc_score
    guess = df.groupby('stu_id')['correct'].shift()
    known = guess.notna()
    return roc_auc_score(df.loc[known, 'correct'], guess[known])


def clean(name):
    answers, questions = load(name)
    df = add_topic(answers, questions)
    no_skills = len(answers) - len(df)
    # The same student, question and time twice is one answer listed twice
    df = df.drop_duplicates(['stu_id', 'question_id', 'time'])
    repeated = len(answers) - no_skills - len(df)

    df = df.sort_values(['stu_id', 'time', 'order'], kind='stable').reset_index(drop=True)
    df['answer_order'] = df.groupby('stu_id').cumcount()
    since_first = df['time'] - df.groupby('stu_id')['time'].transform('first')
    real_time = DATASETS[name]['real_time']
    df['t_days'] = since_first / MS_PER_DAY if real_time else np.nan
    df['correct'] = df['correct'].astype(int)
    df = add_difficulty(add_split(df))

    # Tables for training, in the format the repo expects
    clean_name = f'{name}_clean'
    folder = f'data/{clean_name}/middata'
    os.makedirs(folder, exist_ok=True)
    pd.DataFrame({
        'stu_id:token': df['stu_id'],
        'exer_id:token': df['question_id'],
        'label:float': df['correct'],
        'start_timestamp:float': df['t_days'] if real_time else since_first,
        'order_id:token': np.arange(len(df)),
        'difficulty:float': df['difficulty'],
    }).to_csv(f'{folder}/{clean_name}.inter.csv', index=False)
    pd.DataFrame(df[['question_id', 'topic_id']].drop_duplicates().sort_values('question_id')
     .rename(columns={'question_id': 'exer_id:token', 'topic_id': 'cpt_seq:token_seq'})
     .to_csv(f'{folder}/{clean_name}.exer.csv', index=False))

    # Table for Person 2
    os.makedirs('clean_files', exist_ok=True)
    out = f'clean_files/clean_{name}.parquet'
    df[['stu_id', 'question_id', 'topic_id', 'skill_ids', 'difficulty', 'correct',
        't_days', 'answer_order', 'split']].to_parquet(out, index=False)

    students = df.groupby('split')['stu_id'].nunique()
    print(f'\n{name}')
    print(f'  answers kept:       {len(df):,} of {len(answers):,} '
          f'({no_skills:,} had no skills listed, {repeated:,} were repeats)')
    print(f"  questions, topics:  {df['question_id'].nunique():,}, {df['topic_id'].nunique():,}")
    print(f"  students:           train {students['train']:,}, valid {students['valid']:,}, test {students['test']:,}")
    print(f"  questions per difficulty 0-4: "
          f"{df.drop_duplicates('question_id')['difficulty'].value_counts().sort_index().tolist()}")
    print(f'  "same as last answer" AUC: {last_answer_auc(df):.3f}')
    if not real_time:
        print('  t_days is empty: this dataset has the order of answers, not real times')
    print(f'  saved {folder}/ and {out}')


def main():
    parser = argparse.ArgumentParser(description='Clean the student answer data')
    parser.add_argument('--dataset', choices=list(DATASETS), help='Clean only this dataset (default: all)')
    args = parser.parse_args()
    for name in [args.dataset] if args.dataset else DATASETS:
        if os.path.exists(f"data/{name}/middata/{DATASETS[name]['file']}"):
            clean(name)
        else:
            print(f'\n{name}: skipped, its files are not in data/{name}/middata')


if __name__ == '__main__':
    main()
