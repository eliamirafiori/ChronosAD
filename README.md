# ChronosAD: Leveraging Time Series Foundation Models for Accurate Anomaly Detection

The official implementation of the paper [ChronosAD: Leveraging Time Series Foundation Models for Accurate Anomaly Detection](https://arxiv.org/abs/2606.01300v1) accepted at the 24th IEEE International Conference on Industrial Informatics (INDIN 2026).

## Abstract

Time series anomaly detection is a crucial task in various domains, including finance, healthcare, and industry. However, existing methods often struggle to generalize across different datasets, especially when anomalies are subtle or context-dependent. To solve this issue, we introduce ChronosAD, a novel architecture for anomaly detection that uses a time series foundation model as a feature extractor. Specifically, it employs a two-stage pipeline: first, it uses the foundation model to extract embeddings for each time series in a zero-shot manner. Then, a custom-developed Temporal Block, composed of Bidirectional Long Short-Term Memory (BiLSTM) and Multi-Head Attention, refines these embeddings to capture temporal dependencies and highlight salient patterns. Unlike previous approaches, our model requires minimal task-specific tuning and demonstrates robust generalization across a wide range of domains, including industrial, medical, cyber-physical, and automotive systems. Extensive experiments on 11 benchmarks show that ChronosAD outperforms existing methods by 4.72% in AUC and 6.60% in AP on average.

## Installation

**1. Repository setup:**

```bash
git clone https://github.com/intelligolabs/ChronosAD.git

cd ChronosAD
```

**2. Environment setup:**

```bash
conda create -n ChronosAD python=3.11

conda activate ChronosAD

pip install git+https://github.com/amazon-science/chronos-forecasting.git

pip install -r requirements.txt
```

**3. Training and Testing:**

```bash
python main.py <dataset_path> --model ChronosLSTM --dataset_name <dataset_name> --batch_size 32 --context 250 --num_epochs 30 --learning_rate 0.001 --gpu_idx 0 --qualitative_results
```

## GPU COMPATIBILITY

1. Check you GPU's Comput Capability
2. Search it on [NVIDIA DEVELOPER](https://developer.nvidia.com/cuda/gpus/legacy)
   1. You should get the version
   2. Mine is 5.2 for a GTX 980 Ti
3. Search on this website the latest supported CUDA version [GPU SMITH](https://gpusmith.com/articles/en/cuda-compute-capability-table-gpu)
   1. Mine is 12.x
4. Search the right PyTorch version on [PyTorch Compatibility Matrix](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#release-compatibility-matrix)
   1. Mine is 12.4
5. Search the right command that fits your need on [PyTorch Versions](https://pytorch.org/get-started/previous-versions/)
   1. Mine is `pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124`

## Acknowledgement

We gratefully acknowledge the open-source contributions of the [Chronos Foundation Model](https://github.com/amazon-science/chronos-forecasting) team, whose work made this project possible.

## Authors

Uzair Khan<sup>1</sup>, Luigi Capogrosso<sup>2</sup>, Francesco Biondani<sup>1</sup>, Michele Magno<sup>3,2</sup>, Franco Fummi<sup>1</sup>, Francesco Setti<sup>1</sup>, Marco Cristani<sup>1,4</sup>

<sup>1</sup> *University of Verona*
<sup>2</sup> *Interdisciplinary Transformation University of Austria*
<sup>3</sup> *ETH Zurich*
<sup>4</sup> *Reykjavik University*

## NOTES

- The minimum version of Python required is now `3.11`.
- The command file omits the flag `--dataset_path`, it needs to be used

I downloaded CWRU from [Kaggle](https://www.kaggle.com/datasets/brjapon/cwru-bearing-datasets?resource=download), extracted the zip file and pointed to the folder containing `*.mat` files.

An example is:

```bash
rm -rf .cache/
```

```bash
python main.py --dataset_path ./datasets/cwru/raw/ --model ChronosLSTM --dataset_name cwru --batch_size 32 --context 250 --num_epochs 30 --learning_rate 0.001 --gpu_idx 0 --qualitative_results
```

## CROSS-TEST

```bash
python main.py \
   --dataset_path ./datasets/comcat/ --dataset_name italy \
   --cross_test austria --cross_test_path ./datasets/comcat/tests/ \
   --model ChronosLSTM --num_epochs 100 --anomaly_rate 0.2 \
   --context 5 --bin_size_days 30 --cross_test_anomaly_rate 0.2 --gpu_idx 0
```

## TRAINING ON MULTIPLE DATASETS - TEST ON A DIFFERENT DATASET

```bash
python main.py \
  --dataset_names italy,switzerland,japan \
  --dataset_paths ./datasets/comcat/,./datasets/comcat/tests/switzerland/,./datasets/comcat/tests/ \
  --cross_test austria \
  --cross_test_path ./datasets/comcat/tests/ \
  --model ChronosLSTM \
  --context 5 \
  --num_epochs 100 \
  --bin_size_days 30 \
  --anomaly_rate 0.2 \
  --cross_test_anomaly_rate 0.2 \
  --normalize \
  --gpu_idx 0
```
