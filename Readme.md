================================================================================
CSCI544: HOMEWORK 3 - NAMED ENTITY RECOGNITION (NER)
================================================================================

STUDENT: Aditya Ram Vengaladasu
DATE: March 2026
SEED: 42 (Applied to PyTorch, NumPy, and Random)

To run the full pipeline Run:

python hw3_csci544_adityaramv.py

--------------------------------------------------------------------------------
1. ENVIRONMENT & SETUP
--------------------------------------------------------------------------------
- Language: Python 3.12.13 (Google Colab Environment)
- Framework: PyTorch
- Hardware: NVIDIA T4 GPU
- Required Files: train, dev, test, glove.6B.100d.gz

--------------------------------------------------------------------------------
2. TASK 1: SIMPLE BIDIRECTIONAL LSTM
--------------------------------------------------------------------------------
Architecture: Embedding -> BLSTM -> Linear -> ELU -> Classifier

- TRAINING COMMAND (Logic):
model = BLSTM(vocab_size, tag_size)
train_model(model, train_loader) # Run for ~10-30 epochs
Optimizer: SGD (lr=0.1,momentum=0.9)

- PREDICTION COMMAND:
predictions = predict(model, test_loader)
write_output("test1.out", test_sentences, predictions)

- EVALUATION:
python eval.py -p dev1.out -g dev
Result: F1 Score = 77.28%

- OUTPUT FILES:
dev1.out
test1.out

--------------------------------------------------------------------------------
3. TASK 2: GLOVE EMBEDDINGS + CASE SENSITIVITY
--------------------------------------------------------------------------------
Strategy: Introduced a 10-dimensional casing embedding (lower, upper, 
capitalised, other) concatenated with 100-dimensional GloVe vectors to 
restore case sensitivity lost due to lowercase embeddings.

- TRAINING COMMAND (Logic):
model_2 = BLSTM_2(vocab_size, tag_size, embedding_matrix) # Input dim = 110
train_model_2(model_2, train_loader_2)

- PREDICTION COMMAND:
predictions_2 = predict_2(model_2, test_loader_2)
write_output("test2.out", test_sentences, predictions_2)

- EVALUATION:
python eval.py -p dev2.out -g dev
Result: F1 Score = 88.41%

- OUTPUT FILES:
dev2.out
test2.out

--------------------------------------------------------------------------------
4. HYPER-PARAMETERS (FINAL)
--------------------------------------------------------------------------------
- Embedding Dimension: 100 (GloVe)
- Casing Embedding Dimension: 10
- LSTM Hidden Dimension: 256
- LSTM Layers: 1 (Bidirectional)
- Linear Output Dimension: 128
- Dropout: 0.33
- Batch Size: 32
- Optimizer: SGD (learning rate = 0.1, momentum=0.9)
- Gradient Clipping: 5

--------------------------------------------------------------------------------

================================================================================
