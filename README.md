# Deep Learning Lab - 1BF24AI042

Continuous Evaluation Program 1: Hugging Face Hub, NumPy convolution and max-pooling, and a basic CNN for CIFAR-10 classification.

Name: Bhavani Biradar
USN: 1BF24AI042

## Files
- `cnn_part1.py`: complete program (all five parts)
- `outputs/`: saved figures from the run
  - `conv_params_effect.png`: effect of stride and padding on output size
  - `learning_curves.png`: training and validation loss and accuracy
  - `confusion_matrix.png`: confusion matrix on the test set
  - `example_predictions.png`: sample test predictions

## What the program does
1. Loads CIFAR-10 from the Hugging Face Hub and reads the dataset and model card information.
2. Implements single-channel convolution and max-pooling in NumPy and verifies them on a small matrix.
3. Uses the output size formula `O = floor((N + 2P - K) / S) + 1` to show the effect of kernel size, stride and padding.
4. Converts RGB images into normalised tensors and creates the subsets: 10,000 training, 2,000 validation and 2,000 test images.
5. Trains a basic CNN and plots the learning curves, confusion matrix and example predictions.

## Requirements
Python 3.10 or later, NumPy, Matplotlib, PyTorch, Hugging Face Datasets, huggingface_hub, Pillow.

## How to run
```bash
python -m pip install numpy matplotlib torch datasets huggingface_hub pillow
python cnn_part1.py
```
On Google Colab, use `%pip install -q datasets huggingface_hub pillow matplotlib` and a GPU runtime.

## Results
Run on GitHub Codespaces (CPU), 15 epochs:

- Final test loss: 1.1192
- Final test accuracy: 65.80%
- Final training accuracy: 87.85%
- Final validation accuracy: 66.35%

## Observations
- Training accuracy keeps rising while validation accuracy flattens at about 66-68%, which shows overfitting on the small 10,000-image training subset.
- Automobile and dog are classified best, and cat is the weakest class because it is often confused with similar animals.
