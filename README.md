<h1 align="center">MedCL-Bench</h1>

<h3 align="center">
Stability and Robustness of Continual Learning in Biomedical Language Models
</h3>

<p align="center">
  Min Zeng, Shuang Zhou, Zaifu Zhan, Rui Zhang
</p>

<p align="center">
  <a href="https://www.nature.com/npjai/"><img src="https://img.shields.io/badge/npj%20Artificial%20Intelligence-Accepted-brightgreen" alt="npj Artificial Intelligence"></a>
  <a href="https://arxiv.org/abs/2603.16738"><img src="https://img.shields.io/badge/arXiv-2603.16738-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  <strong>Accepted for publication in <em>npj Artificial Intelligence</em> (December 11, 2026).</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Datasets-10-blue" alt="Datasets">
  <img src="https://img.shields.io/badge/Task%20Families-5-orange" alt="Task Families">
  <img src="https://img.shields.io/badge/Research-Continual%20Learning-green" alt="Continual Learning">
  <img src="https://img.shields.io/badge/Language-Python-3776AB" alt="Python">
</p>

<p align="center">
  <a href="#data-availability">Data</a> •
  <a href="#1-environment-setup">Installation</a> •
  <a href="#3-t5-experiments">T5 Experiments</a> •
  <a href="#4-qwen-experiments">Qwen Experiments</a> •
  <a href="#6-citation">Citation</a>
</p>

---

**MedCL-Bench** is a unified experimental framework for systematically evaluating the stability and robustness of continual learning in biomedical NLP across ten biomedical datasets.

<p align="center">
  <img src="overview.png" alt="MedCL-Bench Overview" width="100%">
</p>

<p align="center">
  <em>Overview of the MedCL-Bench framework.</em>
</p>

---

## Data Availability

The `data/` directory contains the processed benchmark data for all ten datasets used in MedCL-Bench, including the training, development, and test splits.

The original dataset sources and access procedures are documented in the Data Availability section of the manuscript.

---

## Getting Started

This repository provides instructions for:

- **T5-based experiments**
- **Qwen-based experiments**
- Environment setup, training, evaluation, and metric calculation

---

## 1. Environment Setup

This project uses two separate requirement files:

- **T5 environment**: `requirements_t5.txt`
- **Qwen environment**: `requirements_qwen.txt`

### 1.1 T5 Environment

```bash
pip install -r requirements_t5.txt
```

### 1.2 Qwen Environment

Please create or activate the environment used for Qwen + DeepSpeed experiments, then install:

```bash
pip install -r requirements_qwen.txt
```

If you are running on a cluster, make sure CUDA, PyTorch, and DeepSpeed are configured correctly before starting Qwen experiments.

---

## 2. Task Order


```bash
BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt
```




## 3. T5 Experiments

### 3.1 Activate the T5 Environment

```bash
source activate t5
```

### 3.2 T5 Training Commands

#### VANILLA
```bash
python mytrain.py --do_train --CL VANILLA --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### L2
```bash
python mytrain.py --do_train --CL L2 --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### GEM
```bash
python mytrain.py --do_train --CL GEM --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### AGEM
```bash
python mytrain.py --do_train --CL AGEM --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### EWC
```bash
python mytrain.py --do_train --CL EWC --reg 10 --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### LAMOL
```bash
python mytrain.py --do_train --CL LAMOL --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8 --percentage_LAM0L 0.1
```

#### ADAPTER
```bash
python mytrain.py --do_train --CL ADAPTER --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8 --test_batch_size 8 
```

#### REPLAY
```bash
python mytrain.py --do_train --CL REPLAY --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 2 --valid_batch_size 2 --test_batch_size 2
```

#### OLoRA
```bash
python mytrain_olora.py --do_train --CL OLORA --task_type NLG --test_every_step --lora_r 8 --lora_alpha 16 --lora_dropout 0.1 --ortho_lambda 0.5 --n_epochs 10 --train_batch_size 8 --valid_batch_size 8 
```

#### MULTI
```bash
python mytrain.py --do_train --CL MULTI --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8
```

#### TCL
```bash
python mytrain_tcl.py --do_train --CL ADAPTER --task_type NLG --test_every_step --n_epochs 10 --train_batch_size 8 --valid_batch_size 8 --test_batch_size 8 
```

---

## 4. Qwen Experiments

Qwen experiments are divided into **two categories**.

---

### 4.1 Qwen Standard Methods

This category includes:

- `VANILLA`
- `L2`
- `EWC`
- `REPLAY`
- `LAMOL`
- `GEM`
- `AGEM`
- `MULTI`

For these methods:

- **Training script**: `train_qwen_resume.py`
- **Testing script**: `test_qwen.py`

#### Example Training Command

```bash
deepspeed train_qwen_resume.py \
  --model_type causal \
  --model_checkpoint Qwen3-0.6B \
  --CL GEM \
  --train_batch_size 4 \
  --num_train_epochs 5 \
  --output_dir runs_NLG/Qwen3-0.6B/GEM \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --learning_rate 3e-4 \
  --valid_batch_size 4 \
  --test_batch_size 4
```

#### Example Testing Command

```bash
python test_qwen.py \
  --hf_ckpt_dir runs_NLG/qwen_standard_gem/HF_CKPT \
  --saving_dir runs_NLG/Qwen3-0.6B/GEM \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --data_root data/ \
  --test_batch_size 6
```

---

## 4.2 Qwen ADAPTER and OLORA

This category includes:

- `ADAPTER`
- `OLORA`

For these methods:

- **Training script**: `train_qwen_adapter.py`
- **Testing script**: `test_qwen_adapter.py`

#### Example ADAPTER Training Command

```bash
deepspeed train_qwen_adapter.py \
  --model_type causal \
  --model_checkpoint Qwen3-0.6B \
  --CL ADAPTER \
  --train_batch_size 4 \
  --num_train_epochs 5 \
  --output_dir runs_NLG/Qwen3-0.6B/ADAPTER \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --learning_rate 3e-4 \
  --valid_batch_size 4 \
  --test_batch_size 4
```

#### Example ADAPTER Testing Command

```bash
python test_qwen_adapter.py \
  --CL ADAPTER \
  --hf_ckpt_dir runs_NLG/Qwen3-0.6B/ADAPTER/HF_CKPT \
  --saving_dir runs_NLG/Qwen3-0.6B/ADAPTER \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --data_root data/ \
  --test_batch_size 6
```

#### Example OLORA Training Command

```bash
deepspeed train_qwen_adapter.py \
  --model_type causal \
  --model_checkpoint Qwen3-4B \
  --CL OLORA \
  --train_batch_size 4 \
  --num_train_epochs 5 \
  --output_dir runs_NLG/Qwen3_4b/OLORA \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --learning_rate 1e-5 \
  --valid_batch_size 4 \
  --test_batch_size 4
```

#### Example OLORA Testing Command

```bash
python test_qwen_adapter.py \
  --CL OLORA \
  --hf_ckpt_dir runs_NLG/Qwen3_4b/OLORA/HF_CKPT \
  --saving_dir runs_NLG/Qwen3_4b/OLORA \
  --task_sequence 'BioASQ GAD Pubmed_RCT SciFact DRUGLIB LitCovid DDI PubMedQA PubHealth ChemProt' \
  --data_root data/ \
  --test_batch_size 6
```


Optional argument for adapter-style testing:

```bash
# --adapter_bottleneck 128
```

---

## 5. Evaluation

### 5.1 T5 Experiments

For T5-based experiments, evaluation outputs are generated directly during training/testing.  
The run directory already contains files such as:

- `FINAL/generated_responses.json`
- `FINAL/result.txt`
- `FINAL/continual_metrics.json`
- `FINAL/acc_matrix.json` (when applicable)

So in general, you do **not** need to run `scorer.py` again for T5 experiments.

### 5.2 Qwen Experiments

For Qwen-based experiments, after testing you still need to run:

```bash
python scorer.py --saving_dir runs_NLG/Qwen3_4b/OLORA
```

---

## 6. Citation

If you use MedCL-Bench in your research, please cite our paper:

```bibtex
@article{zeng2026medcl,
  title={MedCL-bench: benchmarking stability-efficiency trade-offs and scaling in biomedical continual learning},
  author={Zeng, Min and Zhou, Shuang and Zhan, Zaifu and Zhang, Rui},
  journal={arXiv preprint arXiv:2603.16738},
  year={2026}
}
```

