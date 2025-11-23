# WIP: Hello World of AI
## Description
Small sentiment classifier. This is my first project in the world of machine learning.
## Requierements
- python
## Installation
- Clone the repository (e.g. `git clone https://github.com/Canteen43/hello-world-of-ai`)
- Download packages `pip install torch transformers datasets accelerate`
## Usage
- Enter src/ `cd src`
- Run `python train_model.py` to train the model on a training data set
- Run `python evaluate_model.py` to evaluate model accuracy with a test data set
- Run `python test_model.py` to test the model in the command line with your own examples

## CAVEAT
The current model is flawed.
It never predicts the label 'negative'.
The reason is being investigated.