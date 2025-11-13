# PU-ADKA: Active Domain Knowledge Acquisition with 100-Dollar Budget

[![Paper](https://img.shields.io/badge/Paper-EMNLP%202025-blue)](https://aclanthology.org/2025.findings-emnlp.713/)
[![PDF](https://img.shields.io/badge/PDF-Download-red)](https://aclanthology.org/2025.findings-emnlp.713.pdf)

[EMNLP2025 Findings] Yang Wu, Raha Moraffah, Rujing Yao, Jinhong Yu, Zhimin Tao, Xiaozhong Liu

**Official implementation of "Active Domain Knowledge Acquisition with 100-Dollar Budget: Enhancing LLMs via Cost-Efficient, Expert-Involved Interaction in Sensitive Domains"**

*Yang Wu, Raha Moraffah, Rujing Yao, Jinhong Yu, Zhimin Tao, Xiaozhong Liu*

**Published in:** Findings of the Association for Computational Linguistics: EMNLP 2025

---

## Overview

Large Language Models (LLMs) demonstrate impressive general knowledge but often struggle in highly specialized and sensitive domains such as drug discovery and rare disease research due to lack of expert knowledge, which is costly to obtain. 

**PU-ADKA** is a novel framework that efficiently enhances domain-specific LLMs by actively engaging domain experts within a fixed budget. Unlike traditional fine-tuning approaches, PU-ADKA proactively identifies and queries the most appropriate expert from a team, considering each expert's availability, competency, knowledge boundaries, and consultation cost.

### Key Features

- **Positive-Unlabeled (PU) Learning**: Models expert-question compatibility for intelligent annotation selection
- **Multi-Agent Reinforcement Learning**: Optimizes cost-effective question-expert pairing under budget constraints
- **CKAD Benchmark Dataset**: A new benchmark for cost-effective LLM domain knowledge acquisition
- **Real-world Validation**: Tested with actual drug development teams and PubMed publication data
- **Budget-Constrained Optimization**: Achieves significant performance improvements within strict budget limits (e.g., $100)

This repository provides all necessary scripts to reproduce the training pipeline and experimental results from our EMNLP 2025 paper.

##  Environment Setup

Install the required dependencies using the provided Conda environment file:

```bash
conda env create -f environment.yml
conda activate pu_adka 
```

---

##  Step 1: Get Question Embeddings

Generate question embeddings for PU learning:

```bash
python pu/training_question_embedding.py
```

This script encodes all questions in the training pool for later use in the PU learning stage.

---

##  Step 2: Train the PU Learning Model

Train the PU classifier to predict expert–question compatibility:

```bash
python pu/pu_train.py --nnpu
```

- `--nnpu`: Enable non-negative PU risk estimation (recommended).
- The trained model will be saved and used in the next step.

---

##  Step 3: Train Multi-Agent RL

Train the budget-aware question selection policy using multi-agent reinforcement learning:

```bash
python main.py --pu_model_path ./pu_result_final/pytorch_model.bin --total_budget 100
```

### Arguments:
- `--pu_model_path`: Path to the pretrained PU model.
- `--total_budget`: Total annotation budget (default: 100).

This stage coordinates multiple agents to select diverse, informative, and cost-effective expert–question pairs under budget constraints.

---

##  Project Structure

```
PU-ADKA/
├── data/                                # Dataset files
│   ├── train.json
│   ├── validation.json
│   └── test.json
├── pu/                                  # PU Learning module
│   ├── training_question_embedding.py   # Generate question embeddings
│   ├── pu_train.py                      # Train PU learning model
│   ├── pu_model.py                      # PU model architectures
│   ├── pu_loss.py                       # PU loss functions
│   └── pu_dataset.py                    # Dataset utilities
├── puma/                                # Multi-Agent RL module
│   ├── agent.py                         # Multi-agent DQN implementation
│   ├── env.py                           # Custom RL environment
│   └── utils.py                         # Utility functions
├── main.py                              # Main training script
├── environment.yml                      # Conda environment configuration
└── README.md
```

---

##  Notes

- This implementation uses GPT-4o win rate to indicate the model performance.
- Annotation cost is simulated based on publication impact factor rankings.
- The CKAD benchmark dataset is released alongside this codebase for cost-effective LLM domain knowledge acquisition research.

---

##  Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{wu2025active,
  title={Active Domain Knowledge Acquisition with 100-Dollar Budget: Enhancing LLMs via Cost-Efficient, Expert-Involved Interaction in Sensitive Domains},
  author={Wu, Yang and Moraffah, Raha and Yao, Rujing and Yu, Jinhong and Tao, Zhimin and Liu, Xiaozhong},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP 2025},
  pages={13244--13257},
  year={2025},
  url={https://aclanthology.org/2025.findings-emnlp.713/},
  doi={10.18653/v1/2025.findings-emnlp.713}
}
```

---

##  CKAD Dataset

The **CKAD (Cost-effective Knowledge Acquisition Dataset)** benchmark is designed for evaluating cost-effective LLM domain knowledge acquisition methods. It includes:

- Question-answer pairs from specialized domains
- Expert annotations with associated costs
- Expert competency and availability information
- Evaluation metrics for budget-constrained scenarios

The dataset is available in the `data/` directory.

---

##  Results

Our method demonstrates significant improvements in specialized domain performance:

- Achieves competitive performance with traditional methods using only a fraction of the annotation budget
- Effectively balances cost, expert availability, and annotation quality
- Successfully validated on real-world drug development scenarios
- Outperforms baseline approaches in budget-constrained settings

See the paper for detailed experimental results and analysis.

---

##  Contact

For questions or issues, please:
- Open an issue on GitHub
- Contact the authors via the paper correspondence

**Paper:** [https://aclanthology.org/2025.findings-emnlp.713/](https://aclanthology.org/2025.findings-emnlp.713/)  
**PDF:** [https://aclanthology.org/2025.findings-emnlp.713.pdf](https://aclanthology.org/2025.findings-emnlp.713.pdf)

---

##  License

This project is released for research purposes. Please cite our paper if you use this code or the CKAD dataset in your research.

---

