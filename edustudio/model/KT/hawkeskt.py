r"""
CT_NCM
##################################
Reference:
    Chenyang Wang et al. "Temporal cross-effects in knowledge tracing." in WSDM 2021.
"""
import numpy as np
from ..gd_basemodel import GDBaseModel
import torch
import torch.nn.functional as F
import torch.nn as nn


class HawkesKT(GDBaseModel):
    default_cfg = {
        'dim_s': 50,  # 序列长度
        'emb_size': 64,
        'time_log': 5,  # Log base of time intervals.
    }

    def __init__(self, cfg):
        """Pass parameters from other templates into the model

        Args:
            cfg (UnifyConfig): parameters from other templates
        """
        super().__init__(cfg)

    def build_cfg(self):
        """Initialize the parameters of the model"""
        self.problem_num = self.datatpl_cfg['dt_info']['exer_count']
        self.skill_num = self.datatpl_cfg['dt_info']['cpt_count']
        self.emb_size = self.modeltpl_cfg['emb_size']
        self.time_log = self.modeltpl_cfg['time_log']


    def build_model(self):
        """Initialize the various components of the model"""
        self.problem_base = torch.nn.Embedding(self.problem_num, 1)
        self.skill_base = torch.nn.Embedding(self.skill_num, 1)

        self.alpha_inter_embeddings = torch.nn.Embedding(self.skill_num * 2, self.emb_size)  # Corresponding to the PA in the paper
        self.alpha_skill_embeddings = torch.nn.Embedding(self.skill_num, self.emb_size)
        self.beta_inter_embeddings = torch.nn.Embedding(self.skill_num * 2, self.emb_size)
        self.beta_skill_embeddings = torch.nn.Embedding(self.skill_num, self.emb_size)

        ## Swap with simpleKT Question Difficulty
        embed_l = self.emb_size
        self.n = self.problem_num
        self.difficult_param = torch.nn.Embedding(self.n + 1, 1) ## Feature Swap
        self.qa_embed_diff = torch.nn.Embedding(2 * self.skill_num + 1, embed_l) ## Feature Swap
        self.q_embed_diff = torch.nn.Embedding(self.skill_num + 1, embed_l) ## Feature Swap


    def _init_params(self):
        """Parameter initialization of each component of the model"""
        torch.nn.init.normal_(self.problem_base.weight, mean=0.0, std=0.01)
        torch.nn.init.normal_(self.skill_base.weight, mean=0.0, std=0.01)
        torch.nn.init.normal_(self.alpha_inter_embeddings.weight, mean=0.0, std=0.01)
        torch.nn.init.normal_(self.alpha_skill_embeddings.weight, mean=0.0, std=0.01)
        torch.nn.init.normal_(self.beta_inter_embeddings.weight, mean=0.0, std=0.01)
        torch.nn.init.normal_(self.beta_skill_embeddings.weight, mean=0.0, std=0.01)

    # Option 1: HawkesKT's original implementation of F and QD (untouched original code)
    ######################################################################################################################################
    def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
        """A function of how well the model predicts students' responses to exercise questions

        Args:
            exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
            start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
            cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

        Returns:
            torch.Tensor: The predictions of the model
        """
        skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
        problems = exer_seq  # [batch_size, seq_len] sequence of batch_size students
        # time = [i for i in range(start_timestamp_seq.shape[1])]
        # times = torch.Tensor([time for i in range(start_timestamp_seq.shape[0])])
        times = start_timestamp_seq - start_timestamp_seq[:,[0]]        # [batch_size, seq_len]

        mask_labels = kwargs['mask_seq'].long()
        inters = skills + mask_labels * self.skill_num

        alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
        alpha_target_emb = self.alpha_skill_embeddings(skills)
        alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
        beta_src_emb = self.beta_inter_embeddings(inters)  # [bs, seq_len, emb]
        beta_target_emb = self.beta_skill_embeddings(skills)
        betas = torch.matmul(beta_src_emb, beta_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
        betas = torch.clamp(betas + 1, min=0, max=10)  

        delta_t = (times[:, :, None] - times[:, None, :]).abs().double()  # Get the absolute value of the time at different time steps
        delta_t = torch.log(delta_t + 1e-10) / np.log(self.time_log)

        cross_effects = alphas * torch.exp(-betas * delta_t)  # The cross_effects of the paper (4)

        seq_len = skills.shape[1]
        valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
        mask = (torch.from_numpy(valid_mask) == 0)
        mask = mask.cuda() if self.device != 'cpu' else mask
        sum_t = cross_effects.masked_fill(mask, 0).sum(-2)

        problem_bias = self.problem_base(problems).squeeze(dim=-1)
        skill_bias = self.skill_base(skills).squeeze(dim=-1)

        prediction = (problem_bias + skill_bias + sum_t).sigmoid()
        return prediction
    ######################################################################################################################################


    # Option 2: Feature Removal - remove F only
    ######################################################################################################################################
    # def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
    #     """A function of how well the model predicts students' responses to exercise questions

    #     Args:
    #         exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
    #         start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
    #         cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

    #     Returns:
    #         torch.Tensor: The predictions of the model
    #     """

    #     skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
    #     problems = exer_seq  # [batch_size, seq_len] sequence of batch_size students

    #     mask_labels = kwargs['mask_seq'].long()
    #     inters = skills + mask_labels * self.skill_num

    #     # Mutual excitation
    #     alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     alpha_target_emb = self.alpha_skill_embeddings(skills)
    #     alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]

    #     # Remove F: The cross effect now only constitues of the immediate effect (mutual excitation)
    #     cross_effects = alphas  # The cross_effects of the paper (4)

    #     seq_len = skills.shape[1]
    #     valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
    #     mask = (torch.from_numpy(valid_mask) == 0)
    #     mask = mask.cuda() if self.device != 'cpu' else mask
    #     sum_t = cross_effects.masked_fill(mask, 0).sum(-2)  # the total cross effects no longer consider the kernel function (forgetting)

    #     # Base intensity
    #     problem_bias = self.problem_base(problems).squeeze(dim=-1)
    #     skill_bias = self.skill_base(skills).squeeze(dim=-1)

    #     # Intensity function with F removed
    #     prediction = (problem_bias + skill_bias + sum_t).sigmoid()
    #     return prediction
    ######################################################################################################################################



    # Option 3: Feature Removal - remove QD only
    ######################################################################################################################################
    # def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
    #     """A function of how well the model predicts students' responses to exercise questions

    #     Args:
    #         exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
    #         start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
    #         cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

    #     Returns:
    #         torch.Tensor: The predictions of the model
    #     """
    #     skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
    #     times = start_timestamp_seq - start_timestamp_seq[:,[0]]        # [batch_size, seq_len]

    #     mask_labels = kwargs['mask_seq'].long()
    #     inters = skills + mask_labels * self.skill_num

    #     alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     alpha_target_emb = self.alpha_skill_embeddings(skills)
    #     alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
    #     beta_src_emb = self.beta_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     beta_target_emb = self.beta_skill_embeddings(skills)
    #     betas = torch.matmul(beta_src_emb, beta_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
    #     betas = torch.clamp(betas + 1, min=0, max=10)  

    #     delta_t = (times[:, :, None] - times[:, None, :]).abs().double()  # Get the absolute value of the time at different time steps
    #     delta_t = torch.log(delta_t + 1e-10) / np.log(self.time_log)

    #     cross_effects = alphas * torch.exp(-betas * delta_t)  # The cross_effects of the paper (4)

    #     seq_len = skills.shape[1]
    #     valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
    #     mask = (torch.from_numpy(valid_mask) == 0)
    #     mask = mask.cuda() if self.device != 'cpu' else mask
    #     sum_t = cross_effects.masked_fill(mask, 0).sum(-2)

    #     # Based intensity altered - removed the problem_bias, which is HawkesKT's QD
    #     skill_bias = self.skill_base(skills).squeeze(dim=-1)

    #     prediction = (skill_bias + sum_t).sigmoid()  # Removed QD: The QD parameter is removed from the intensity function 
    #     return prediction
    ######################################################################################################################################




    # Option 4: Feature Removal - remove both F and QD
    ######################################################################################################################################
    # def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
    #     """A function of how well the model predicts students' responses to exercise questions

    #     Args:
    #         exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
    #         start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
    #         cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

    #     Returns:
    #         torch.Tensor: The predictions of the model
    #     """
    #     skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
    #     mask_labels = kwargs['mask_seq'].long()
    #     inters = skills + mask_labels * self.skill_num

    #     # Mutual excitation
    #     alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     alpha_target_emb = self.alpha_skill_embeddings(skills)
    #     alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]

    #     # HawkesKT's F is removed - cross effect only considers mutual excitation
    #     cross_effects = alphas # The cross_effects of the paper (4)
    #     seq_len = skills.shape[1]
    #     valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
    #     mask = (torch.from_numpy(valid_mask) == 0)
    #     mask = mask.cuda() if self.device != 'cpu' else mask
    #     sum_t = cross_effects.masked_fill(mask, 0).sum(-2)

    #     # Based intensity altered - removed the problem_bias, which is HawkesKT's QD
    #     skill_bias = self.skill_base(skills).squeeze(dim=-1)

    #     # Both F and QD are removed from the intensity function
    #     prediction = (skill_bias + sum_t).sigmoid()
    #     return prediction
    ######################################################################################################################################




    # Option 5: Feature Adaptation - adapt F with log, sigmoid and inverse decay functions
    ######################################################################################################################################
    # def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
    #     """A function of how well the model predicts students' responses to exercise questions

    #     Args:
    #         exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
    #         start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
    #         cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

    #     Returns:
    #         torch.Tensor: The predictions of the model
    #     """
    #     skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
    #     problems = exer_seq  # [batch_size, seq_len] sequence of batch_size students
    #     times = start_timestamp_seq - start_timestamp_seq[:,[0]]        # [batch_size, seq_len]

    #     mask_labels = kwargs['mask_seq'].long()
    #     inters = skills + mask_labels * self.skill_num

    #     alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     alpha_target_emb = self.alpha_skill_embeddings(skills)
    #     alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
    #     beta_src_emb = self.beta_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     beta_target_emb = self.beta_skill_embeddings(skills)
    #     betas = torch.matmul(beta_src_emb, beta_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
    #     betas = torch.clamp(betas + 1, min=0, max=10)  

    #     delta_t = (times[:, :, None] - times[:, None, :]).abs().double()  # Get the absolute value of the time at different time steps
    #     delta_t = torch.log(delta_t + 1e-10) / np.log(self.time_log)

    #     # Option 5.1 Log decay function adaptation
    #     cross_effects = torch.div(alphas, torch.log(torch.clamp(betas * delta_t + torch.exp(torch.tensor(1)), min = 0)))

    #     # Option 5.2 Sigmoid decay function adaptation
    #     #sig = nn.Sigmoid()
    #     #cross_effects = alphas * sig(betas * delta_t)  # The cross_effects of the paper (4)

    #     # Option 5.3 Inverse decay function adaptation
    #     #cross_effects = torch.div(alphas, (betas * delta_t + torch.tensor(1)))  # The cross_effects of the paper (4)

    #     seq_len = skills.shape[1]
    #     valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
    #     mask = (torch.from_numpy(valid_mask) == 0)
    #     mask = mask.cuda() if self.device != 'cpu' else mask
    #     sum_t = cross_effects.masked_fill(mask, 0).sum(-2)

    #     problem_bias = self.problem_base(problems).squeeze(dim=-1)
    #     skill_bias = self.skill_base(skills).squeeze(dim=-1)

    #     prediction = (problem_bias + skill_bias + sum_t).sigmoid()
    #     return prediction
    ######################################################################################################################################




    # Option 6: Feature Swap - perform swapping of its own QD with simpleKT's
    ######################################################################################################################################
    # def forward(self, exer_seq, start_timestamp_seq, cpt_unfold_seq, **kwargs):
    #     """A function of how well the model predicts students' responses to exercise questions

    #     Args:
    #         exer_seq (torch.Tensor): Sequence of exercise id. Shape of [batch_size, seq_len]
    #         start_timestamp_seq (torch.Tensor): The time the student started answering the question. Shape of [batch_size, seq_len]
    #         cpt_unfold_seq (torch.Tensor): Knowledge concepts corresponding to exercises. Shape of [batch_size, seq_len]

    #     Returns:
    #         torch.Tensor: The predictions of the model
    #     """
    #     skills = cpt_unfold_seq     # [batch_size, seq_len] One exercise corresponds to one knowledge point
    #     times = start_timestamp_seq - start_timestamp_seq[:,[0]]        # [batch_size, seq_len]

    #     # Preparing data for constructing the embeddings
    #     n_embed_data = self.difficult_param(exer_seq)   # simpleKT QD
    #     q_embed_diff_data = self.q_embed_diff(cpt_unfold_seq)  # simpleKT QD
    #     mask_labels = kwargs['mask_seq'].long()
    #     inters = skills + mask_labels * self.skill_num
    #     qa_embed_diff_data = self.qa_embed_diff(inters)   # simpleKT QD

    #     # Constructing the immediate cross effects (Mutual Excitation in the paper)
    #     alpha_src_emb = self.alpha_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     alpha_src_emb = alpha_src_emb + n_embed_data * qa_embed_diff_data # simpleKT QD
    #     alpha_target_emb = self.alpha_skill_embeddings(skills)
    #     alpha_target_emb = alpha_target_emb + n_embed_data * q_embed_diff_data  # simpleKT QD
    #     alphas = torch.matmul(alpha_src_emb, alpha_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]

    #     # Constructing the fine-grained cross effects (Kernel Function in the paper)
    #     beta_src_emb = self.beta_inter_embeddings(inters)  # [bs, seq_len, emb]
    #     beta_src_emb = beta_src_emb + n_embed_data * qa_embed_diff_data  # simpleKT QD
    #     beta_target_emb = self.beta_skill_embeddings(skills)
    #     beta_target_emb = beta_target_emb + n_embed_data * q_embed_diff_data  # simpleKT QD
    #     betas = torch.matmul(beta_src_emb, beta_target_emb.transpose(-2, -1))  # [bs, seq_len, seq_len]
    #     betas = torch.clamp(betas + 1, min=0, max=10)  
    #     delta_t = (times[:, :, None] - times[:, None, :]).abs().double()  # Get the absolute value of the time at different time steps
    #     delta_t = torch.log(delta_t + 1e-10) / np.log(self.time_log)

    #     # Total cross effects 
    #     cross_effects = alphas * torch.exp(-betas * delta_t)  # The cross_effects of the paper
        
    #     seq_len = skills.shape[1]
    #     valid_mask = np.triu(np.ones((1, seq_len, seq_len)), k=1)
    #     mask = (torch.from_numpy(valid_mask) == 0)
    #     mask = mask.cuda() if self.device != 'cpu' else mask
    #     sum_t = cross_effects.masked_fill(mask, 0).sum(-2)
    #     skill_bias = self.skill_base(skills).squeeze(dim=-1) # KC parameter of the paper 

    #     # Intensity function (formula (4) in the paper)
    #     # HawkesKT's own QD (problem_bias) is removed and simpleKT's QD is incorporated
    #     prediction = (skill_bias + sum_t).sigmoid() # simpleKT QD incorporated in HawkesKT's intensity function
    #     return prediction
    ######################################################################################################################################



    @torch.no_grad()
    def predict(self, **kwargs):
        """A function of get how well the model predicts students' responses to exercise questions and the groundtruth

        Returns:
            dict: The predictions of the model and the real situation
        """
        y_pd = self(**kwargs)
        y_pd = y_pd[:, :-1]
        y_pd = y_pd[kwargs['mask_seq'][:, 1:] == 1]
        y_gt = None
        if kwargs.get('label_seq', None) is not None:
            y_gt = kwargs['label_seq'][:, 1:]
            y_gt = y_gt[kwargs['mask_seq'][:, 1:] == 1]
        return {
            'y_pd': y_pd,
            'y_gt': y_gt
        }

    def get_main_loss(self, **kwargs):
        """

        Returns:
            dict: {'loss_main': loss_value}
        """
        y_pd = self(**kwargs)
        y_pd = y_pd[:, :-1]
        y_pd = y_pd[kwargs['mask_seq'][:, 1:] == 1]
        y_gt = kwargs['label_seq'][:, 1:]
        y_gt = y_gt[kwargs['mask_seq'][:, 1:] == 1]
        loss = F.binary_cross_entropy(
            input=y_pd.double(), target=y_gt.double()
        )
        return {
            'loss_main': loss
        }

    def get_loss_dict(self, **kwargs):
        """

        Returns:
            dict: {'loss_main': loss_value}
        """
        return self.get_main_loss(**kwargs)
