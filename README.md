# MiniGPT — GPT Transformer Built from Scratch

A GPT-style transformer language model built and trained from scratch
on an NVIDIA RTX 3050 6GB Laptop GPU using PyTorch and CUDA.

## Demo
The model learns to generate text in the style of whatever data you train it on.
Trained on Shakespeare dataset as a proof of concept.

![Training Loss](https://img.shields.io/badge/Final%20Loss-0.02-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-orange)
![CUDA](https://img.shields.io/badge/CUDA-11.8-green)

## What I Built
- Designed a transformer neural network architecture from scratch
- Implemented multi-head self-attention, positional embeddings, layer normalization
- Trained entirely locally on an NVIDIA RTX 3050 6GB using CUDA acceleration
- Built an interactive chat interface to generate text from the trained model

## Tech Stack
| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11 | Core language |
| PyTorch | 2.7 + CUDA 11.8 | Neural network + GPU training |
| tiktoken | 0.12 | GPT-4 tokenizer |
| NVIDIA RTX 3050 | 6GB VRAM | Local GPU training |

## Model Architecture
- Transformer encoder with 6 layers
- 8 attention heads
- 256 embedding dimensions
- 12.5 million parameters
- Trained on 1.1 million tokens

## Training Results
| Step | Loss |
|------|------|
| 0 | 11.02 |
| 1000 | 2.04 |
| 3000 | 0.08 |
| 5000 | 0.02 |

## How to Run

### Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install tiktoken numpy

### Add your training data
Add any plain text file as `mydata.txt` in the project folder.
You can use any text — books, articles, your own writing.

### Train the model
python train.py

### Chat with your trained AI
python chat.py

## Project Structure
my-ai/
├── model.py # Transformer architecture (MiniGPT class)
├── train.py # Training loop with CUDA + mixed precision
├── chat.py # Interactive chat interface
├── mydata.txt # Training data (not included, add your own)
└── mygpt.pt # Saved model weights (generated after training)

## What I Learned
- How transformer architecture works internally
- GPU-accelerated training with CUDA and mixed precision (float16)
- Tokenization, embeddings, and attention mechanisms
- PyTorch training loops, optimizers, and gradient scaling

## Next Steps
- Fine-tune on domain-specific data
- Build a RAG pipeline for document Q&A
- Integrate with Llama 3 for stronger base model
