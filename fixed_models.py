"""Step 4: corrected versions of AKT, SimpleKT and HawkesKT.

These are built on top of the paper's models. The paper's files are not changed.

    Fix 1  Each guess is marked against its own question      (all three)
    Fix 2  HawkesKT sees which answers were right and wrong   (HawkesKT)
    Fix 3  No time gap means nothing is forgotten, and old
           memories never get stronger                        (HawkesKT)
    Fix 4  decay 'non' really switches forgetting off         (all three)

Use train_fixed.py to train them and test_fixed_models.py to check them.
"""
import math

import torch
import torch.nn.functional as F

from edustudio.model import AKT, HawkesKT, SimpleKT


class CorrectMarking:
    """Fixes 1 and 4, shared by all three models."""
    default_cfg = {}  # edustudio stops collecting settings at a class without this

    def build_cfg(self):
        super().build_cfg()
        # Fix 4: the paper's code has no case for 'non', so it fell through to 'step'.
        # 'rem' (remove) is its working "no forgetting" setting.
        if self.decay_function == 'non':
            self.decay_function = 'rem'

    def guesses_and_answers(self, **kwargs):
        """Fix 1: guess number i is about question i, so pair it with answer i.

        The first question is left out because the model has no history for it yet.
        """
        output = self(**kwargs)
        # AKT also returns an extra loss while training
        guesses, extra_loss = output if isinstance(output, tuple) else (output, None)
        real = kwargs['mask_seq'][:, 1:] == 1  # False for the padding after short histories
        return guesses[:, 1:][real], kwargs['label_seq'][:, 1:][real], extra_loss

    @torch.no_grad()
    def predict(self, **kwargs):
        guesses, answers, _ = self.guesses_and_answers(**kwargs)
        return {'y_pd': guesses, 'y_gt': answers}

    def get_main_loss(self, **kwargs):
        guesses, answers, extra_loss = self.guesses_and_answers(**kwargs)
        losses = {'loss_main': F.binary_cross_entropy(guesses, answers.to(guesses.dtype))}
        if extra_loss is not None:
            losses['loss_reg'] = extra_loss
        return losses


class FixedAKT(CorrectMarking, AKT):
    pass


class FixedSimpleKT(CorrectMarking, SimpleKT):
    pass


def hawkes_decay(name, gap, speed, log_base, step_after):
    """How much of a memory is left after a gap: 1 means all of it.

    gap is in seconds, or in number of answers if the data has no real times.
    Every curve is 1 at gap 0 and never rises.
    """
    if name == 'rem':
        return torch.ones_like(gap)
    if name == 'step':
        # The paper multiplied old memories by 1.5. Dividing makes them weaker instead.
        return torch.where(gap > step_after, torch.full_like(gap, 1 / 1.5), torch.ones_like(gap))
    # log1p(0) is 0. The paper's log(gap + 1e-10) is about -23 there, which made
    # memories with no gap count over a million times too strongly.
    x = speed * torch.log1p(gap) / math.log(log_base)
    if name == 'exp':
        return torch.exp(-x)
    if name == 'log':
        return 1 / torch.log(x + math.e)
    if name == 'sig':
        return 2 * torch.sigmoid(-x)  # doubled so that it starts at 1, not 0.5
    if name == 'pol':
        return 1 / (1 + x) ** 5
    if name == 'inv':
        return 1 / (1 + x)
    raise ValueError(f'Unknown decay function: {name}')


class FixedHawkesKT(CorrectMarking, HawkesKT):
    default_cfg = {
        # The clean data stores time in days. Set this to 1 for data that only has
        # the order of answers (Eedi), so that a gap is counted in answers.
        'seconds_per_time_unit': 86400,
    }

    def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, label_seq, **kwargs):
        skills = cpt_unfold_seq
        # Fix 2: the paper used mask_seq here, which is 1 for every real answer,
        # so every answer looked correct.
        answered = skills + label_seq.long() * self.skill_num

        # How strongly each past answer (rows) affects each question (columns)
        effects = self.alpha_inter_embeddings(answered) @ \
            self.alpha_skill_embeddings(skills).transpose(-2, -1)

        if self.decay_function != 'rem':
            speed = self.beta_inter_embeddings(answered) @ \
                self.beta_skill_embeddings(skills).transpose(-2, -1)
            speed = torch.clamp(speed + 1, min=0, max=10)
            # Fix 3: the gap in time between every pair of answers
            unit = self.modeltpl_cfg['seconds_per_time_unit']
            times = start_timestamp_seq.double() * unit
            gap = (times[:, :, None] - times[:, None, :]).abs()
            effects = effects * hawkes_decay(
                self.decay_function, gap, speed, self.time_log, step_after=unit)

        # Keep only effects of earlier answers on later questions
        history = torch.triu(effects, diagonal=1).sum(dim=-2)
        base = self.problem_base(exer_seq).squeeze(-1) + self.skill_base(skills).squeeze(-1)
        return (base + history).sigmoid()


FIXED_MODELS = {'AKT': FixedAKT, 'SimpleKT': FixedSimpleKT, 'HawkesKT': FixedHawkesKT}
