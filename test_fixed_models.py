"""Step 4: check that the corrected models learn from the right things.

Run it from the main project folder. It uses made-up answers, so it needs no data:

    python test_fixed_models.py
"""
from types import SimpleNamespace

import torch

from fixed_models import FIXED_MODELS, hawkes_decay

STUDENTS, LENGTH, QUESTIONS, SKILLS = 4, 30, 50, 8
CURVES = ['exp', 'log', 'sig', 'inv', 'step', 'pol']
CHANGED = 10  # the answer or question that the tests change


def make_model(name, decay='exp'):
    model_class = FIXED_MODELS[name]
    settings = dict(model_class.get_default_cfg(), decay_function=decay)
    torch.manual_seed(0)
    model = model_class(SimpleNamespace(
        datatpl_cfg={'dt_info': {'stu_count': STUDENTS, 'exer_count': QUESTIONS,
                                 'cpt_count': SKILLS, 'real_window_size': LENGTH}},
        traintpl_cfg={'device': 'cpu'}, modeltpl_cfg=settings,
        evaltpl_cfg={}, frame_cfg={}, logger=None))
    model.build_cfg()
    model.build_model()
    model._init_params()
    return model.eval()


def make_answers():
    torch.manual_seed(1)
    shape = (STUDENTS, LENGTH)
    return {
        'exer_seq': torch.randint(0, QUESTIONS, shape),
        'cpt_unfold_seq': torch.randint(0, SKILLS, shape),
        'label_seq': torch.randint(0, 2, shape).float(),
        'mask_seq': torch.ones(shape, dtype=torch.int8),
        'start_timestamp_seq': (torch.rand(shape) * 3).cumsum(1),  # days
    }


def marked_guesses(model, data):
    """The guesses that get marked, one column per question, starting at question 1."""
    return model.predict(**data)['y_pd'].view(STUDENTS, LENGTH - 1)


def changed_questions(model, before, after):
    difference = (marked_guesses(model, before) - marked_guesses(model, after)).abs().amax(0)
    return [i + 1 for i in (difference > 1e-10).nonzero().flatten().tolist()]


def test_no_peeking():
    """Changing answer 10 must not change the guess for question 10 or earlier."""
    for name in FIXED_MODELS:
        for decay in CURVES + ['rem', 'non']:
            data = make_answers()
            labels = data['label_seq'].clone()
            labels[:, CHANGED] = 1 - labels[:, CHANGED]
            changed = changed_questions(make_model(name, decay), data, dict(data, label_seq=labels))
            assert changed, f'{name} {decay} ignores whether answers are right'
            assert min(changed) > CHANGED, f'{name} {decay} can see answer {min(changed)} early'


def test_uses_past_answers():
    """Changing every answer must change the later guesses."""
    for name in FIXED_MODELS:
        data = make_answers()
        changed = changed_questions(make_model(name), data, dict(data, label_seq=1 - data['label_seq']))
        assert changed == list(range(1, LENGTH)), f'{name} ignores some past answers'


def test_marks_the_right_question():
    """The guess marked for question 10 must be the first to change when question 10 does."""
    for name in FIXED_MODELS:
        data = make_answers()
        questions = data['exer_seq'].clone()
        skills = data['cpt_unfold_seq'].clone()
        questions[:, CHANGED] = (questions[:, CHANGED] + 1) % QUESTIONS
        skills[:, CHANGED] = (skills[:, CHANGED] + 1) % SKILLS
        changed = changed_questions(make_model(name), data,
                                    dict(data, exer_seq=questions, cpt_unfold_seq=skills))
        assert changed[0] == CHANGED, f'{name} marks guess {changed[0]} against question {CHANGED}'


def test_non_means_no_forgetting():
    """'non' must match 'rem' (forgetting removed) and differ from 'step'."""
    for name in FIXED_MODELS:
        data = make_answers()
        non, rem, step = (marked_guesses(make_model(name, d), data) for d in ('non', 'rem', 'step'))
        assert torch.equal(non, rem), f"{name}: 'non' still forgets"
        assert not torch.equal(non, step), f"{name}: 'non' still runs the step curve"


def test_hawkes_curves_only_fall():
    """Every HawkesKT curve must be 1 at no gap, never rise, and fall in the end."""
    gaps = torch.cat([torch.zeros(1), torch.logspace(-3, 8, 500)]).double()  # up to about 3 years
    for curve in CURVES:
        left = hawkes_decay(curve, gaps, speed=1.0, log_base=5, step_after=86400)
        assert abs(left[0] - 1) < 1e-9, f'{curve} does not start at 1'
        assert (left[1:] <= left[:-1]).all(), f'{curve} rises'
        assert left[-1] < 1, f'{curve} never forgets'


if __name__ == '__main__':
    for test in [test_no_peeking, test_uses_past_answers, test_marks_the_right_question,
                 test_non_means_no_forgetting, test_hawkes_curves_only_fall]:
        test()
        print(f'PASS  {test.__name__}')
    print('All 5 checks passed.')
