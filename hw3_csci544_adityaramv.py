# -*- coding: utf-8 -*-
"""HW3-CSCI544_AdityaRamV.ipynb

#CSCI-544 HW-3 Assignment

### Imports and Device Setup
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import gzip
# seed for reproducibility-42
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# GPU setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

"""I used PyTorch for implementation and trained the model on a GPU (T4) to accelerate training. Random seed was set to 42 for reproducibility.

## Loading and Parse Data
"""

def read_data(file_path, is_test=False):
    sentences = []
    tags = []

    words = []
    labels = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()

            # Sentence boundary
            if line == "":
                if words:
                    sentences.append(words)
                    if not is_test:
                        tags.append(labels)
                words = []
                labels = []
            else:
                parts = line.split()
                words.append(parts[1])

                if not is_test:
                    labels.append(parts[2])

    return sentences, tags

train_sentences, train_tags = read_data("train")
dev_sentences, dev_tags = read_data("dev")
test_sentences, _ = read_data("test", is_test=True)

print(len(train_sentences), len(dev_sentences), len(test_sentences))

"""The dataset was parsed into sentence-level structures, where each sentence
is represented as a list of words and corresponding NER tags. Sentence
boundaries were preserved using blank lines in the dataset.

##Building Vocabulary
"""

PAD = "<PAD>"
UNK = "<UNK>"

word2idx = {PAD: 0, UNK: 1}
tag2idx = {"<PAD>": 0}
# Building vocab
for sentence in train_sentences:
    for word in sentence:
        if word not in word2idx:
            word2idx[word] = len(word2idx)

for tags in train_tags:
    for tag in tags:
        if tag not in tag2idx:
            tag2idx[tag] = len(tag2idx)

idx2tag = {v: k for k, v in tag2idx.items()}

"""A vocabulary was constructed from the training data, mapping each word to
a unique index. Special tokens for padding and unknown words were included.
NER tags were also mapped to indices for model training.

## Dataset and Padding
"""

class NERDataset(Dataset):
    def __init__(self, sentences, tags=None):
        self.sentences = sentences
        self.tags = tags

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        words = self.sentences[idx]
        word_ids = [word2idx.get(w, word2idx[UNK]) for w in words]

        if self.tags:
            tag_ids = [tag2idx[t] for t in self.tags[idx]]
            return torch.tensor(word_ids), torch.tensor(tag_ids)
        else:
            return torch.tensor(word_ids)

def collate_fn(batch):
    if isinstance(batch[0], tuple):
        sentences, tags = zip(*batch)
    else:
        sentences = batch
        tags = None

    lengths = [len(s) for s in sentences]
    max_len = max(lengths)

    padded_sentences = []
    padded_tags = []

    for i in range(len(sentences)):
        pad_len = max_len - len(sentences[i])

        padded_sentences.append(
            torch.cat([sentences[i], torch.full((pad_len,), word2idx[PAD], dtype=torch.long)])
        )

        if tags:
            padded_tags.append(
                torch.cat([tags[i], torch.full((pad_len,), tag2idx["<PAD>"], dtype=torch.long)])
            )

    padded_sentences = torch.stack(padded_sentences)

    if tags:
        padded_tags = torch.stack(padded_tags)
        return padded_sentences, padded_tags, lengths
    else:
        return padded_sentences, lengths

"""## DataLoaders"""

batch_size = 32

train_loader = DataLoader(
    NERDataset(train_sentences, train_tags),
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_fn
)

dev_loader = DataLoader(
    NERDataset(dev_sentences, dev_tags),
    batch_size=batch_size,
    shuffle=False,
    collate_fn=collate_fn
)

"""## Building Model (BLSTM)"""

class BLSTM(nn.Module):
    def __init__(self, vocab_size, tag_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 100, padding_idx=0)

        self.lstm = nn.LSTM(
            input_size=100,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            #dropout=0.33
        )
        self.dropout = nn.Dropout(0.33) #add
        self.fc = nn.Linear(256*2, 128)
        self.elu = nn.ELU()
        self.classifier = nn.Linear(128, tag_size)


    def forward(self, x, lengths):
        x = self.embedding(x)
        # pack sequences
        lengths = torch.tensor(lengths).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        # unpack
        x, _ = pad_packed_sequence(packed_out, batch_first=True)
        x = self.dropout(x) #before linear layer
        x = self.fc(x)
        x = self.elu(x)
        x = self.classifier(x)
        return x

"""##Training Setup"""

model = BLSTM(len(word2idx), len(tag2idx)).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tag2idx["<PAD>"])
optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

"""##Training Loop"""

def train_model(model, loader):
    model.train()
    total_loss = 0

    for sentences, tags, lengths in loader:
        sentences = sentences.to(device)
        tags = tags.to(device)

        optimizer.zero_grad()
        outputs = model(sentences, lengths)
        outputs = outputs.view(-1, outputs.shape[-1])
        tags = tags.view(-1)

        loss = criterion(outputs, tags)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

"""### Train"""

for epoch in range(30):
    loss = train_model(model, train_loader)
    scheduler.step(loss)
    print(f"Epoch {epoch+1}, Loss: {loss}")

"""The training loss decreased steadily across epochs, indicating that the model
was able to learn meaningful representations from the data. However, very low
training loss suggests potential overfitting, which was further evaluated using
development set performance.

# Prediction Function
"""

def predict(model, loader):
    model.eval()
    all_predictions = []

    with torch.no_grad():
        for sentences, lengths in loader:
            sentences = sentences.to(device)

            outputs = model(sentences, lengths)
            preds = torch.argmax(outputs, dim=-1)

            preds = preds.cpu().numpy()

            for i, length in enumerate(lengths):
                all_predictions.append(preds[i][:length])

    return all_predictions

"""#Dev DataLoader (for prediction)"""

dev_loader_pred = DataLoader(
    NERDataset(dev_sentences),
    batch_size=32,
    shuffle=False,
    collate_fn=collate_fn
)

dev_predictions = predict(model, dev_loader_pred)

"""#Generating dev1.out"""

def write_output(file_path, sentences, predictions):
    with open(file_path, "w") as f:
        for sent, pred in zip(sentences, predictions):
            for i, (word, tag_idx) in enumerate(zip(sent, pred)):
                tag = idx2tag[tag_idx]
                f.write(f"{i+1} {word} {tag}\n")
            f.write("\n")

write_output("dev1.out", dev_sentences, dev_predictions)

# !python eval.py -p dev1.out -g dev

"""### Results:
The model achieved a precision of 84.81%, recall of 70.97%, and F1 score of 77.28% on the development set.

### Observations:
Initially, the model performed poorly due to improper handling of padded sequences.
After incorporating packed padded sequences using pack_padded_sequence, the model
performance improved significantly. Additional improvements were achieved by tuning
the learning rate, applying gradient clipping, and adjusting dropout.

The final model demonstrates strong performance, particularly on LOC and MISC entities,
while maintaining balanced performance across all entity types.

Using pack_padded_sequence ensured that the LSTM processed only valid tokens
and ignored padded positions, which significantly improved sequence modeling.

## Generate test1.out
"""

test_loader = DataLoader(
    NERDataset(test_sentences),
    batch_size=32,
    shuffle=False,
    collate_fn=collate_fn
)

test_predictions = predict(model, test_loader)

write_output("test1.out", test_sentences, test_predictions)

"""## Saving Model (blstm1.pt)"""

torch.save(model.state_dict(), "blstm1.pt")

"""# Task-2

## Startegy for invoking Case Sensitivity:
To address the case-insensitivity of GloVe embeddings, I incorporated an explicit casing feature into the model. Since GloVe maps all words to lowercase representations, important capitalization cues (e.g., distinguishing “apple” from “Apple”) are lost, which are crucial for named entity recognition. To overcome this, I categorized each word into one of several casing types, such as lowercase, uppercase, capitalized, or other. These casing categories were then mapped to learnable embeddings and concatenated with the corresponding word embeddings before being fed into the BiLSTM. This approach allows the model to retain semantic information from GloVe while simultaneously capturing capitalization patterns, leading to improved recognition of named entities, particularly for proper nouns like persons and locations.

## Upload and Extract GloVe
"""

#!gunzip glove.6B.100d.gz

case2idx = {
    "lower": 0,
    "upper": 1,
    "capitalized": 2,
    "other": 3,
    "<PAD>": 4
}

def get_case(word):
    if word.islower():
        return case2idx["lower"]
    elif word.isupper():
        return case2idx["upper"]
    elif word[0].isupper():
        return case2idx["capitalized"]
    else:
        return case2idx["other"]

"""## Load GloVe"""

def load_glove(path):
    glove = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.strip().split()
            word = values[0]
            vector = np.array(values[1:], dtype=float)
            glove[word] = vector
    return glove

glove_dict = load_glove("glove.6B.100d")
print("Loaded GloVe:", len(glove_dict))

"""## Build Embedding Matrix"""

embedding_dim = 100
embedding_matrix = np.zeros((len(word2idx), embedding_dim))

for word, idx in word2idx.items():
    if word.lower() in glove_dict:
        embedding_matrix[idx] = glove_dict[word.lower()]
    else:
        embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))

"""## New Dataset"""

class NERDataset2(Dataset):
    def __init__(self, sentences, tags=None):
        self.sentences = sentences
        self.tags = tags

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        words = self.sentences[idx]

        word_ids = [word2idx.get(w, word2idx["<UNK>"]) for w in words]
        case_ids = [get_case(w) for w in words]

        if self.tags:
            tag_ids = [tag2idx[t] for t in self.tags[idx]]
            return torch.tensor(word_ids), torch.tensor(case_ids), torch.tensor(tag_ids)
        else:
            return torch.tensor(word_ids), torch.tensor(case_ids)

"""##New collate_fn"""

def collate_fn2(batch):
    if len(batch[0]) == 3:
        sentences, cases, tags = zip(*batch)
    else:
        sentences, cases = zip(*batch)
        tags = None

    lengths = [len(s) for s in sentences]
    max_len = max(lengths)

    padded_sentences, padded_cases, padded_tags = [], [], []

    for i in range(len(sentences)):
        pad_len = max_len - len(sentences[i])

        padded_sentences.append(
            torch.cat([sentences[i], torch.full((pad_len,), word2idx["<PAD>"], dtype=torch.long)])
        )

        padded_cases.append(
            torch.cat([cases[i], torch.full((pad_len,), case2idx["<PAD>"], dtype=torch.long)])
        )

        if tags:
            padded_tags.append(
                torch.cat([tags[i], torch.full((pad_len,), tag2idx["<PAD>"], dtype=torch.long)])
            )

    padded_sentences = torch.stack(padded_sentences)
    padded_cases = torch.stack(padded_cases)

    if tags:
        padded_tags = torch.stack(padded_tags)
        return padded_sentences, padded_cases, padded_tags, lengths
    else:
        return padded_sentences, padded_cases, lengths

"""## DataLoaders"""

train_loader_2 = DataLoader(
    NERDataset2(train_sentences, train_tags),
    batch_size=32,
    shuffle=True,
    collate_fn=collate_fn2
)

dev_loader_pred_2 = DataLoader(
    NERDataset2(dev_sentences),
    batch_size=32,
    shuffle=False,
    collate_fn=collate_fn2
)

test_loader_2 = DataLoader(
    NERDataset2(test_sentences),
    batch_size=32,
    shuffle=False,
    collate_fn=collate_fn2
)

"""## Model 2"""

class BLSTM_2(nn.Module):
    def __init__(self, vocab_size, tag_size, embedding_matrix):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 100, padding_idx=0)
        self.embedding.weight.data.copy_(torch.tensor(embedding_matrix, dtype=torch.float))

        self.case_embedding = nn.Embedding(5, 10)

        self.lstm = nn.LSTM(
            input_size=110,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            #dropout=0.33
        )
        self.dropout = nn.Dropout(0.33) #add
        self.fc = nn.Linear(512, 128)
        self.elu = nn.ELU()
        self.classifier = nn.Linear(128, tag_size)

    def forward(self, x, case_ids, lengths):
        word_emb = self.embedding(x)
        case_emb = self.case_embedding(case_ids)

        x = torch.cat([word_emb, case_emb], dim=-1)

        lengths = torch.tensor(lengths).cpu()

        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed_out, batch_first=True)
        x = self.dropout(x) #before linear layer
        x = self.fc(x)
        x = self.elu(x)
        x = self.classifier(x)

        return x

"""## Training"""

model_2 = BLSTM_2(len(word2idx), len(tag2idx), embedding_matrix).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=tag2idx["<PAD>"])
optimizer = optim.SGD(model_2.parameters(), lr=0.1, momentum=0.9)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

def train_model_2(model, loader):
    model.train()
    total_loss = 0

    for sentences, cases, tags, lengths in loader:
        sentences = sentences.to(device)
        cases = cases.to(device)
        tags = tags.to(device)

        optimizer.zero_grad()

        outputs = model(sentences, cases, lengths)

        outputs = outputs.view(-1, outputs.shape[-1])
        tags = tags.view(-1)

        loss = criterion(outputs, tags)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

for epoch in range(30):
    loss = train_model_2(model_2, train_loader_2)
    print(f"Epoch {epoch+1}, Loss: {loss}")

"""## Prediction"""

def predict_2(model, loader):
    model.eval()
    all_predictions = []

    with torch.no_grad():
        for sentences, cases, lengths in loader:
            sentences = sentences.to(device)
            cases = cases.to(device)

            outputs = model(sentences, cases, lengths)
            preds = torch.argmax(outputs, dim=-1)

            preds = preds.cpu().numpy()

            for i, length in enumerate(lengths):
                all_predictions.append(preds[i][:length])

    return all_predictions

"""## Dev Evaluation"""

dev_predictions_2 = predict_2(model_2, dev_loader_pred_2)
write_output("dev2.out", dev_sentences, dev_predictions_2)

#!python eval.py -p dev2.out -g dev

"""To improve performance, we initialized the embedding layer using pretrained GloVe embeddings.
Since GloVe is case-insensitive, we introduced casing features to capture capitalization
information (lowercase, uppercase, capitalized). These features were embedded and concatenated
with word embeddings before being fed into the BiLSTM. This significantly improved the model's
ability to recognize named entities.

## Test Output
"""

test_predictions_2 = predict_2(model_2, test_loader_2)
write_output("test2.out", test_sentences, test_predictions_2)

"""## Saving Model"""

torch.save(model_2.state_dict(), "blstm2.pt")

"""## Results on Dev
The model achieved a precision of 87.70%, recall of 89.13%, and F1 score of 88.41% on the development set.

## Observations
The use of pretrained GloVe embeddings significantly improved performance compared to the baseline model.
Additionally, incorporating casing features helped recover capitalization information lost due to the
case-insensitive nature of GloVe embeddings. This resulted in improved recognition of named entities,
particularly for person and location entities.
"""