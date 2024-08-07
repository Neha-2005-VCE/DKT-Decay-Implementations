from edustudio.quickstart import run_edustudio

run_edustudio(
    dataset='ASSIST_1213',
    cfg_file_name=None,
    traintpl_cfg_dict={
        'cls': 'GeneralTrainTPL',
    },
    datatpl_cfg_dict={
        'cls': 'KTInterCptUnfoldDataTPL'
    },
    modeltpl_cfg_dict={
        'cls': 'DKVMN',
    },
    evaltpl_cfg_dict={
        'clses': ['PredictionEvalTPL'],
    }
)