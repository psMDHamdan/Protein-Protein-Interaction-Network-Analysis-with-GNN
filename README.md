# Protein-Protein Interaction Network Analysis with GNN

This project implements a Graph Neural Network (GNN) model to predict protein-protein interactions (PPI) for *Escherichia coli*. Using sequence-derived features and interaction topology from the STRING database, the model learns to identify physical interactions between proteins.

## 🚀 Overview

- **Data Source**: STRING Database (E. coli K12, taxon ID 511145)
- **Features**: Physicochemical properties (MW, pI, hydrophobicity) and amino acid composition.
- **Model**: GraphSAGE-based GNN for link prediction.
- **Performance**: Test AUC: **0.9718**, Test Average Precision: **0.9804**.

## 📁 Project Structure

```text
├── data/               # Processed data and model weights (not in git)
├── notebooks/          # Exploratory analysis
├── src/                # Source code
│   ├── data_collection.py    # STRING data downloader
│   ├── feature_engineering.py # Sequence parsing & feature extraction
│   ├── graph_construction.py  # Graph building & negative sampling
│   ├── model.py              # PyTorch Geometric GNN architecture
│   ├── train.py              # Training loop
│   └── evaluate.py           # Evaluation & visualization
├── requirements.txt    # Project dependencies
└── README.md           # Project documentation
```

## 📊 Results

### Performance Curves
![Performance Curves](data/performance_curves.png)

### Embedding Visualization
![t-SNE Embeddings](data/embedding_tsne.png)
The t-SNE plot shows the learned protein embeddings, where spatial proximity reflects structural and functional similarities that drive physical interactions.

## 🛠️ Installation & Usage

### 1. Requirements
Ensure you have Python 3.8+ and install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Pipeline Execution
Run the full pipeline from data collection to evaluation:
```bash
python src/data_collection.py
python src/feature_engineering.py
python src/graph_construction.py
python src/train.py
python src/evaluate.py
```

## 🧪 Methodology

- **Sequence Analysis**: Biopython's `ProteinAnalysis` module is used to calculate bulk properties from FASTA sequences.
- **Graph Learning**: The model uses `SAGEConv` layers to aggregate information from neighboring proteins in the interaction network.
- **Link Prediction**: Interactions are predicted using a binary classification head on concatenated node embeddings.

## 📄 License
This project is open-source under the MIT License.
