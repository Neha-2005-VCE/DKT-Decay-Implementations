# DKT-Decay-Implementations
This repository accompanies the paper "Is there a better way to forget? Modelling Memory Decay in Deep Knowledge Tracing," submitted for double-blind review at AAAI 2025.

## Overview
In this project, we explore the impact of different memory decay mechanisms within the framework of Deep Knowledge Tracing (DKT) models. By integrating various forgetting curves into recent DKT architectures, we aim to better understand how these decay functions influence the model's ability to trace and predict learners' knowledge over time. 

We propose a three-step methodology shown in the Figure below: Firstly, 1) identifying the forgetting component within the model's architecture and removing it to analyse its effect on model performance. We then 2) implement various decay functions to explore the influence of memory decay mechanisms in DKT models. Lastly, we 3) retrain each model with different implementations and evaluate the performance.

<p align="center">
  <img src="images/DKTforget_workflow.png" width="600">
</p>

#### Implemented Decay Functions
We've integrated various decay mechanisms into our Deep Knowledge Tracing models to better simulate how memory fades over time, as shown in the table below. A detailed demonstration can be found in the manuscript we submitted. 

| **Name** | **Function** | **Parameter Description** | **Supported Theory** |
|----------|--------------|---------------------------|----------------------|
| Exponential decay | `f_exponential = e^(-μd)` | `μ`: decay rate; `d`: distance function | Ebbinghaus's forgetting curve |
| Logarithmic decay | `f_log = 1 / (log(αd + e))` | `α`: rate modifier | The Memory Laws of Jost |
| Sigmoid decay | `f_sigmoid = 1 / (1 + e^(-β(d - δ)))` | `β`, `δ`: curve shape parameters | S-shaped learning curves |
| Inverse decay | `f_inverse = 1 / (γd + 1)` | `γ`: inverse rate | Law of Diminishing Returns |
| Step decay | `f_step = {1 if d < θ, 0 otherwise}` | `θ`: threshold | Threshold theory |
| Polynomial decay | `f_polynomial = 1 / ((κd + 1)^n)` | `κ`, `n`: rate and order | Crossman's Law |


- **Exponential Decay:** Traditional model representing Ebbinghaus's forgetting curve, where the decay rate (`μ`) is modulated by the distance (`d`).
- **Logarithmic Decay:** Adapts the decay rate using a logarithmic approach, influenced by the Memory Laws of Jost. This function is particularly effective at modeling initial slow forgetting that accelerates over time.
- **Sigmoid Decay:** Utilizes an S-shaped curve to accommodate non-linear transitions in learning and forgetting, inspired by sigmoid learning curves.
- **Inverse Decay:** Reflects the Law of Diminishing Returns, suitable for scenarios where knowledge retention decreases slowly initially but more rapidly over time.
- **Step Decay:** Implements a threshold-based decay, where knowledge is retained fully up to a certain point before abruptly dropping, aligning with Threshold Theory.
- **Polynomial Decay:** Based on Crossman's Law, this function allows for flexible modeling of decay patterns with adjustable parameters for rate (`κ`) and order (`n`).

### Key Features
- Modified DKT Architectures: We present modifications to existing DKT models to incorporate a range of forgetting mechanisms, allowing for a comparative analysis of their effects on model performance.
- Reproducibility: All code and instructions are provided to replicate our experiments, ensuring transparency and facilitating further research in this area.

## Quick Start
### Installation
All implementations are conducted via the publicly available [EduStudio](https://edustudio.ai) library. EduStudio is compatible with the following operating systems: Linux, Windows 10 and macOS X. 

Python 3.8 (or later) and torch 1.10.0 (or later) are required to instal EduStudio. There are two ways to install EduStudio.

#### 1. Instal from pip
To install `EduStudio` from pip, please run the following command:

```bash
pip install -U edustudio
```
#### 2. Instal from source
First, download the source files from GitHub:
```bash
git clone https://github.com/HFUT-LEC/EduStudio.git && cd EduStudio
```

Then run the following command:
```bash
pip install -e . --verbose
```

### Data Pre-processing

Data is pre-processed via a sequence of atomic operations. The first atomic operation, inheriting the protocol class `BaseRaw2Mid`, processes raw data into middle data. The following atomic operations, inheriting the protocol class `BaseMid2Cache`, construct the process from middle data to cache data. Cache data is in the format convenient for model usage. For demonstration purposes we have pre-processed data from the `BA06` and `NIPS34` datasets into middle data. For all other datasets, the data can be downloaded from their original sources provided in the References section and pre-processed using the [Raw2Mid](https://edustudio.readthedocs.io/en/latest/features/atomic_operations.html) data atomic operations.

### Running a Model
A model can be run by a Python file or simply a command. To execute the desired decay function, simply tune the `decay_function` hyperparameter in the Python file or command line to the specific function. The table below shows all the tunable decay function options. For AKT, HawkesKT, RKT, simpleKT and CT_NCM, the default original setting is `'exp'` as explained in their original papers. For DKTForget, the original model does not consider a memory decay function, hence its default original setting is `'non'`. 

| **Name** | **Hyperparameter Setting** |
|----------|--------------|
| Remove forgetting | `'rem'` |
| No decay | `'non'` |
| Exponential decay | `'exp'` |
| Logarithmic decay | `'log'` |
| Sigmoid decay | `'sig'` |
| Inverse decay | `'inv'` |
| Step decay | `'step'` |
| Polynomial decay | `'pol'` |

Here is an example to run `AKT` with exponential memory decay using Python file and command line.

#### 1. Python file
Create a Python file (e.g., run.py) to run, the content is as follows:

```python
from edustudio.quickstart import run_edustudio

run_edustudio(
    dataset='Bridge2Algebra_0607',
    cfg_file_name=None,
    traintpl_cfg_dict={
        'cls': 'GeneralTrainTPL',
        'decay_function': 'exp'
    },
    datatpl_cfg_dict={
        'cls': 'KTInterDataTPLCptUnfold'
    },
    modeltpl_cfg_dict={
        'cls': 'AKT',
    },
    evaltpl_cfg_dict={
        'clses': 'PredictionEvalTPL',
    }
)

```

Then run the following command: python run.py.

#### 2. Command

```
cd examples
python run.py --dt Bridge2Algebra_0607 --modeltpl_cfg.cls AKT --traintpl_cfg.decay_function 'exp'
```


To find out which templates are used for a model, we can find in the [Reference Table](https://edustudio.readthedocs.io/en/latest/user_guide/reference_table.html)



## References 
- The models that have been involved in this research

| **Model Name** | **Publication Title** | **Conference** | **Year** |
|----------------|-----------------------|------------------------|----------|
| [AKT](https://dl.acm.org/doi/abs/10.1145/3394486.3403282) | Context-Aware Attentive Knowledge Tracing | KDD | 2020 |
| [HawkesKT](https://dl.acm.org/doi/10.1145/3437963.3441802) | Temporal cross-effects in knowledge tracing | WSDM | 2021 |
| [RKT](https://arxiv.org/pdf/2008.12736) | RKT: Relation-Aware Self-Attention for Knowledge Tracing | CIKM | 2020 |
| [CT-NCM](https://www.semanticscholar.org/paper/Reconciling-Cognitive-Modeling-with-Knowledge-A-Ma-Wang/d3b4115906be4939b7f93736090ec1844d9ae591) | Reconciling Cognitive Modeling with Knowledge Forgetting: A Continuous Time-aware Neural Network Approach | IJCAI | 2022 |
| [DKTForget](https://dl.acm.org/doi/10.1145/3308558.3313565) | Augmenting Knowledge Tracing by Considering Forgetting Behavior | WWW | 2019 |
| [SimpleKT](https://arxiv.org/abs/2302.06881) | simpleKT: A Simple But Tough-to-Beat Baseline for Knowledge Tracing | ICLR | 2023 |

- A summary of information for the selected datasets

| **Dataset** | **Questions** | **Knowledge Concepts** | **Students** | **Answers** | **Timestamp** | **Purpose** | **Questions Bundling** |
|-------------|---------------|------------------------|--------------|-------------|---------------|-------------|------------------------|
| [ASSIST12](https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect) | 45,716 | 265 | 27,066 | 2,541,201 | ✓ | Educational research | ✓ |
| [ASSIST17](https://sites.google.com/view/assistmentsdatamining/dataset?authuser=0) | 3,162 | 102 | 1,709 | 942,816 | ✓ | Educational longitudinal prediction | ✓ |
| [BA06](https://pslcdatashop.web.cmu.edu/KDDCup/) | 207,856 | 493 | 1,146 | 3,656,871 | ✓ | Mathematics-focused educational prediction |  |
| [NIPS34](https://eedi.com/projects/neurips-education-challenge) | 948 | 57 | 4,918 | 1,382,727 | ✓ | Educational research on diagnostic questions |  |
| [EN1](https://github.com/riiid/ednet) | 13,169 | 188 | 784,309 | 95,293,926 | ✓ | AI tutoring | ✓ |


# Extra TO DO (remove later)
- Clean all the identifiers in the code (any unnecessary notes, marks, links, especially the content written in chinese)
