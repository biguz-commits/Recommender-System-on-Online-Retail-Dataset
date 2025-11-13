# **📘 Recommendation System Pipeline – Technical README**

This repository contains a full end-to-end workflow for building a **hybrid recommendation system** using transactional retail data. The notebook covers data ingestion, preprocessing, feature engineering, construction of sparse interaction matrices, and the implementation of a **LightFM-based recommender model** that combines collaborative filtering with item content features.

---

## **🔍 Project Overview**

The objective of this project is to generate personalized product recommendations by learning from historical customer behavior.
The system is designed to leverage:

* **Implicit feedback** from past purchases
* **User–item interaction patterns**
* **Item-level metadata and descriptive features**

The resulting model produces ranked recommendations tailored to each customer, and can be extended to real-world e-commerce environments.

---

## **📂 Dataset Description**

The dataset used is a typical online retail transaction dataset, containing:

* Transaction identifiers
* Product codes and descriptions
* Item quantities
* Unit prices
* Timestamps
* Customer identifiers
* Country of transaction

### **Data Cleaning Procedure**

The notebook performs several preprocessing steps to ensure high-quality input for the model:

1. **Invalid values removal**

   * Filters negative quantities and negative prices
   * Removes transactions without customer IDs

2. **Duplicate elimination**
   Ensures uniqueness of invoice–product records.

3. **Type normalization**

   * Converts time fields to `datetime`
   * Casts categorical identifiers to strings

4. **Creation of machine-readable item IDs** (`iid`)

5. **Construction of item feature fields**, combining descriptive information (text) and numeric metadata.

---

## **🛠 Feature Engineering**

### **1. Implicit User–Item Interactions**

Purchases are converted into interaction weights based on:

* Frequency
* Monetary value
* Total number of interactions per customer

A custom utility builds LightFM-ready sparse matrices:

```python
def build_interactions(sub_df):
    sub_users = sub_df['CustomerID'].astype(str).unique()
    ui = user_item_interactions[user_item_interactions['CustomerID'].astype(str).isin(sub_users)]
    triples = ((str(u), str(i), float(w)) for u,i,w in ui.itertuples(index=False, name=None))
    return dataset.build_interactions(triples)
```

This function is used to build:

* `interactions_train`
* `interactions_val`
* `interactions_test`

---

### **2. Item Features**

Item-level metadata is processed to build meaningful feature vectors.
Each product receives a structured feature representation combining:

* Cleaned product descriptions
* Frequency-based features
* Additional handcrafted properties

These are encoded through LightFM’s feature builder:

```python
item_features = dataset.build_item_features(
    ((iid, feats) for iid, feats in items_table[['iid','item_feature']].itertuples(index=False, name=None))
)
```

---

## **🧠 Model Architecture – LightFM Hybrid Recommender**

The core model used in this project is **LightFM**, a library that implements hybrid recommendation algorithms capable of incorporating both collaborative and content-based information.

### **Model Characteristics**

| Component           | Description                                        |
| ------------------- | -------------------------------------------------- |
| **Approach**        | Hybrid: Collaborative Filtering + Item Features    |
| **Loss Functions**  | WARP / BPR / Logistic (depending on configuration) |
| **Feedback Type**   | Implicit                                           |
| **Training Method** | Stochastic Gradient Descent                        |
| **Regularization**  | L2 penalties on latent embeddings                  |
| **Output**          | A ranked list of recommended items                 |

### **Why a Hybrid Model?**

* Captures **similarity between customers** through interaction patterns
* Leverages **item metadata**, improving performance for sparse items
* Adapts well to implicit feedback scenarios
* Performs fast training on large, sparse matrices

---

## **🧪 Train / Validation / Test Strategy**

A structured splitting approach ensures proper generalization testing.

* **Train set** → Used to learn embeddings
* **Validation set** → Used for tuning hyperparameters
* **Test set** → Used to assess final performance

This prevents leakage and simulates a realistic production workflow.

---

## **📈 Evaluation Metrics**

Although metric cells may vary, a typical evaluation setup includes:

* **Precision@k**
  Measures how many of the recommended items are actually relevant.

* **Recall@k**
  Measures how well the model retrieves relevant items.

* **AUC**
  Measures ranking quality.

* **NDCG@k**
  Gives more weight to relevant items appearing at the top of the list.

---

## **⚙️ Dependencies**

The following libraries are used:

| Library                  | Usage                                |
| ------------------------ | ------------------------------------ |
| **pandas**               | Data loading, cleaning, manipulation |
| **numpy**                | Vector operations and preprocessing  |
| **matplotlib / seaborn** | Data visualization                   |
| **LightFM**              | Hybrid recommendation model          |
| **scipy.sparse**         | Efficient sparse matrices            |

Install them via:

```bash
pip install pandas numpy lightfm matplotlib seaborn
```

---

## **📁 Notebook Structure**

1. Imports & environment setup
2. Dataset loading
3. Cleaning & preprocessing
4. Exploratory analysis
5. Feature engineering
6. Interaction matrix creation
7. Item feature encoding
8. Model training
9. Recommendation generation
10. Evaluation & discussion

---

## **🚀 How to Run**

Simply run all cells in order inside Jupyter.
No additional configuration is required.

---

## **📌 Summary**

This notebook demonstrates the complete lifecycle of a **hybrid recommender system**, including all key steps needed for real-world deployment:

* Data engineering
* Implicit feedback modeling
* Hybrid model construction (LightFM)
* Feature matrix creation
* Model evaluation
* Scalable recommendation generation

It serves as a solid technical foundation for building recommendation pipelines in retail analytics, e-commerce, and personalized marketing systems.


