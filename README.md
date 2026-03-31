# Speeding up taxonomy in the digital age: A deep learning approach for identifying cryptic freshwater snails

We demonstrate how to use multimodal siamese networks to achieve high performance in the taxonomy of cryptic species
with _Radomaniola_ as model genus.

## Dataset download

The dataset can be obtained from [https://doi.org/10.5281/zenodo.18745386](https://doi.org/10.5281/zenodo.18745386).
Before running experiments adapt the dataset directory in `experiments/experiment.py` to reflect the local data setup.

## Installation

This code was developed with python 3.10 and cuda 12.6.  
First, clone repository files into new directory:

```
mkdir taxonomy_ai && cd taxonomy_ai
git clone https://github.com/dennisrv/identifying-cryptic-snails identifying_cryptic_snails
cd identifying_cryptic_snails
```

To install requried packages run

```
pip install -r requrirements.txt
```

Now you can run experiments. For example to run the cross-validation experiment use

```
$PYTHONPATH=$PYTHONPATH:$(pwd) python experiments/crossval.py --device=cuda:0 --epochs=20 --batch_size=64 --repeats=5
```

This command makes the local library files available to python, and runs the experiment on GPU 0, with 20 epochs of
training, a batch size of 64 and 5-fold cross validation.  
For a full list of supported command line arguments see `experiments/utils/__init__.py`.

Important: Current logic puts the whole training dataset on the GPU to accelerate training. Training with the
_Radomaniola_ dataset and MobileNetV3small network requires ~4GB available VRAM and takes ~2 minutes. Use of larger
backbone models and / or datasets might drastically increase required GPU memory.

## Repository Structure

`src/` - core library code. Includes implementation of different models (`src/models`), different training regimes (
`src/experiments/training`), and validation schemes (`src/experiments/validation`).

`tests/` - unit tests for some components.

`experiments/` - implementation of the different experiments described in the paper. Dataset pre-processing logic is
located in `experiments/utils/__init__.py`.

`notebooks/` - exploratory notebooks. `graphs.ipynb` contains the logic to reproduce the graphs in the paper;
`explore_embeddings.ipynb` contains additional code to investigate the embedding space of trained models.

## Extending this code

To implement new pre-trained networks, extend `PretrainedConfModelConfig` in  `src/experiments/models/pretrained.py`; to
implement new methods for embedding learning extend `OnlineEmbeddingClassification` in
`src/experiments/training/online_embedding_classification.py`. See the respecitve directories for example
implementations of using pre-trained MobileNets or triplet learning.

New experiments should inherit from abstract class `Experiment` in `experiments/experiment.py`.

Different datasets likely need adaption of the data pre-processing logic in `experiments/utils/__init__.py` to work
properly with the code.

## License

This code is available under the MIT license. See `LICENSE.md` file for more info.

## Citation

If you use this work, please cite the corresponding paper: