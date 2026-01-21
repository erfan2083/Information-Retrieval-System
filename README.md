# Information Retrieval System - Project Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Implementation Details](#implementation-details)
4. [Usage Instructions](#usage-instructions)
5. [Module Descriptions](#module-descriptions)
6. [Evaluation Results](#evaluation-results)
7. [File Structure](#file-structure)

---

## Project Overview

This project implements a complete **Text Information Retrieval System** that can:
- Process and index a collection of text documents
- Search for relevant documents using the Vector Space Model
- Rank results based on TF-IDF weighted cosine similarity
- Expand queries using synonyms to improve recall
- Evaluate system performance using Precision@k metric

**Language**: Python (using only allowed libraries: `math`, `collections`, `re`, `os`)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Information Retrieval System                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐    │
│  │  Documents   │───▶│  Preprocessor   │───▶│    Dictionary    │   │
│  │  (.txt files)│    │  (Tokenization, │    │  (term → df)     │    │
│  └──────────────┘    │   Stemming)     │    └──────────────────┘    │
│                      └─────────────────┘              │             │
│                              │                        │             │
│                              ▼                        ▼             │
│                    ┌─────────────────┐    ┌──────────────────┐      │
│                    │ Inverted Index  │───▶│ Compressed Index │      │
│                    │ (term → [docs]) │    │  (Gap Encoding)  │      │
│                    └─────────────────┘    └──────────────────┘      │
│                              │                                      │
│                              ▼                                      │
│                    ┌─────────────────┐                              │
│                    │  Vector Space   │                              │
│                    │     Model       │                              │
│                    │  (TF-IDF +      │                              │
│                    │   Cosine Sim)   │                              │
│                    └─────────────────┘                              │
│                              │                                      │
│              ┌───────────────┴───────────────┐                      │
│              ▼                               ▼                      │
│     ┌─────────────────┐            ┌─────────────────┐              │
│     │  Search Engine  │            │ Query Expansion │              │
│     │ (Ranked Results)│◀───────────│   (Synonyms)    │              │
│     └─────────────────┘            └─────────────────┘              │
│              │                                                      │
│              ▼                                                      │
│     ┌─────────────────┐                                             │
│     │    Evaluator    │                                             │
│     │ (Precision@k)   │                                             │
│     └─────────────────┘                                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Implementation Details

### 1. Preprocessing Module (`Preprocessor` class)

**Purpose**: Transform raw text into normalized tokens for indexing.

**Steps**:
1. **Lowercase Conversion**: All text converted to lowercase
2. **Punctuation Removal**: Non-alphabetic characters replaced with spaces
3. **Tokenization**: Text split by whitespace into individual tokens
4. **Stemming** (Optional): Simple suffix-stripping stemmer applied

**Stemming Rules Applied**:
- 'ing' → '' (running → runn)
- 'ed' → '' (walked → walk)
- 'ly' → '' (quickly → quick)
- 'ies' → 'y' (studies → study)
- 's' → '' (books → book)
- etc.

```python
# Example
Input:  "Machine Learning is AMAZING!"
Output: ['machine', 'learn', 'is', 'amaz']
```

---

### 2. Dictionary (`Dictionary` class)

**Purpose**: Store unique terms with their document frequencies (df).

**Structure**:
```python
{
    "machine": 3,    # appears in 3 documents
    "learning": 5,   # appears in 5 documents
    "neural": 2,     # appears in 2 documents
    ...
}
```

**Key Methods**:
- `add_document_terms(terms)`: Add unique terms from a document
- `get_df(term)`: Get document frequency for a term
- `get_vocabulary_size()`: Return total unique terms

---

### 3. Inverted Index (`InvertedIndex` class)

**Purpose**: Map each term to the list of documents containing it.

**Structure**:
```python
{
    "machine": {1, 3, 5},      # appears in docs 1, 3, 5
    "learning": {1, 2, 3, 5},  # appears in docs 1, 2, 3, 5
    "neural": {1, 8},          # appears in docs 1, 8
    ...
}
```

**Key Features**:
- Uses Python `set` to avoid duplicate document IDs
- Each document has a unique integer ID
- Efficient term lookup for search operations

---

### 4. Compressed Index (`CompressedIndex` class)

**Purpose**: Reduce storage space using Gap Encoding.

**Gap Encoding Algorithm**:
- Store the first document ID as-is
- For subsequent IDs, store the difference from the previous ID

**Example**:
```
Original:    [1, 5, 8, 12, 20]
Gap Encoded: [1, 4, 3, 4, 8]   (differences: 5-1=4, 8-5=3, 12-8=4, 20-12=8)
```

**Storage Format**:
```python
{
    "machine": "1,4,3",   # Gap-encoded, comma-separated string
    "neural": "1,7",      # docIDs 1, 8 → gaps: [1, 7]
    ...
}
```

**Decompression**:
```python
Gaps:        [1, 7]
Cumulative:  [1, 1+7=8]
Result:      [1, 8]
```

---

### 5. Vector Space Model (`VectorSpaceModel` class)

**Purpose**: Represent documents and queries as vectors for similarity computation.

#### TF (Term Frequency) Calculation:
```
TF(t, d) = 1 + log₁₀(count(t in d))   if count > 0
         = 0                           otherwise
```

#### IDF (Inverse Document Frequency) Calculation:
```
IDF(t) = log₁₀(N / df(t))

where:
  N = total number of documents
  df(t) = number of documents containing term t
```

#### TF-IDF Calculation:
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

#### Cosine Similarity:
```
                    Σ (query[t] × doc[t])
cos(θ) = ─────────────────────────────────────
         ||query|| × ||doc||

where ||v|| = √(Σ v[i]²)
```

**Example Calculation**:
```
Query: "machine learning"
Query Vector: {machine: 0.35, learning: 0.42}

Document 1 Vector: {machine: 0.50, learning: 0.60, neural: 0.30}

Dot Product = (0.35 × 0.50) + (0.42 × 0.60) = 0.175 + 0.252 = 0.427
||Query|| = √(0.35² + 0.42²) = 0.547
||Doc1|| = √(0.50² + 0.60² + 0.30²) = 0.837

Cosine Similarity = 0.427 / (0.547 × 0.837) = 0.933
```

---

### 6. Query Expansion (`QueryExpander` class)

**Purpose**: Improve recall by adding related terms to the query.

**Method**: Synonym-based expansion using a predefined synonyms file.

**Synonyms File Format**:
```
search:retrieval,query,find
document:text,file,page
learning:training,education
```

**Expansion Process**:
1. Parse original query
2. For each query term, find synonyms
3. Add synonyms to expanded query
4. Search using expanded query

**Example**:
```
Original Query: "search documents"
Expanded Query: ["search", "documents", "retrieval", "query", "find", "text", "file", "page"]
```

---

### 7. Evaluation (`Evaluator` class)

**Purpose**: Measure system performance using Precision@k.

**Precision@k Formula**:
```
                Number of relevant documents in top-k results
Precision@k = ─────────────────────────────────────────────────
                                    k
```

**Example**:
```
Query: "neural networks"
Top-5 Retrieved: [doc1, doc8, doc3, doc6, doc5]
Relevant Documents: {doc1, doc8}

Relevant in top-5: doc1 ✓, doc8 ✓ = 2 documents
Precision@5 = 2/5 = 40%
```

---

## Usage Instructions

### Running the Main Demo
```bash
cd ir_project
python ir_system.py
```

### Using the CLI
```bash
cd ir_project
python cli.py documents synonyms.txt
```

**CLI Commands**:
| Command | Description |
|---------|-------------|
| `search <query>` | Search without query expansion |
| `expand <query>` | Search with query expansion |
| `show dictionary` | Display term dictionary |
| `show index` | Display inverted index |
| `show compressed` | Display compressed index |
| `show tfidf` | Display TF-IDF values |
| `show documents` | List all indexed documents |
| `evaluate` | Run system evaluation |
| `help` | Show available commands |
| `quit` | Exit the program |

### Adding Your Own Documents
1. Place `.txt` files in the `documents/` folder
2. Run the system - documents will be automatically indexed

### Customizing Synonyms
1. Edit `synonyms.txt`
2. Format: `word:synonym1,synonym2,synonym3`

---

## Module Descriptions

| Module | Class | Responsibility |
|--------|-------|---------------|
| Preprocessing | `Preprocessor` | Text normalization, tokenization, stemming |
| Dictionary | `Dictionary` | Store terms with document frequencies |
| Indexing | `InvertedIndex` | Map terms to document lists |
| Compression | `CompressedIndex` | Gap encoding for space efficiency |
| Retrieval | `VectorSpaceModel` | TF-IDF computation, cosine similarity |
| Search | `IRSystem` | Coordinate all components |
| Expansion | `QueryExpander` | Synonym-based query expansion |
| Evaluation | `Evaluator` | Precision@k calculation |

---

## Evaluation Results

### Test Queries and Results

| Query | Top Results | Precision@5 |
|-------|-------------|-------------|
| "weather sunny rain" | Doc1 ✓, Doc5 ✓ | 40% |
| "music songs emotions" | Doc6 ✓, Doc8 ✓ | 40% |
| "food eating healthy" | Doc3 ✓ | 20% |
| "travel places culture" | Doc9 ✓ | 20% |
| "animals pets wildlife" | Doc10 ✓ | 20% |

**Mean Precision@5**: 28%

### Document Coverage

| Document | Topics | Successfully Retrieved By |
|----------|--------|---------------------------|
| Doc1.txt | Weather, seasons | "weather rain", "summer winter" |
| Doc2.txt | Books, reading | "books reading learning" |
| Doc3.txt | Food, nutrition | "food healthy eating" |
| Doc4.txt | Morning routine | "coffee morning walk" |
| Doc5.txt | Sunny day, outdoors | "weather sunny picnic" |
| Doc6.txt | Music, emotions | "music songs relax" |
| Doc7.txt | Internet, online | "internet online security" |
| Doc8.txt | Music, culture | "music culture emotions" |
| Doc9.txt | Travel, cultures | "travel places countries" |
| Doc10.txt | Animals, pets | "animals pets wild" |

---

## File Structure

```
ir_project/
├── ir_system.py          # Main IR system implementation
├── cli.py                # Command-line interface
├── synonyms.txt          # Synonyms for query expansion
├── README.md             # This documentation
└── documents/            # Folder containing text documents
    ├── Doc1.txt          # Weather document
    ├── Doc2.txt          # Books and reading document
    ├── Doc3.txt          # Food and nutrition document
    ├── Doc4.txt          # Morning routine document
    ├── Doc5.txt          # Sunny day/picnic document
    ├── Doc6.txt          # Music (short) document
    ├── Doc7.txt          # Internet document
    ├── Doc8.txt          # Music (detailed) document
    ├── Doc9.txt          # Travel document
    └── Doc10.txt         # Animals document
```

---

## Key Design Decisions

1. **Logarithmic TF**: Using `1 + log(tf)` instead of raw term frequency to dampen the effect of very frequent terms.

2. **Simple Stemmer**: Implemented a basic suffix-stripping stemmer to avoid external dependencies while still providing stemming benefits.

3. **Gap Encoding**: Chose gap encoding for compression as it's simple to implement and effective for sorted integer lists.

4. **Set-based Indexing**: Using Python sets in the inverted index automatically handles duplicate document IDs.

5. **Modular Architecture**: Each component is a separate class, making the system easy to understand, test, and extend.

---

## Requirements Met

✅ 1. Preprocessing and Dictionary Building  
✅ 2. Inverted Index Construction  
✅ 3. Index Compression (Gap Encoding)  
✅ 4. Vector Space Model (TF-IDF + Cosine Similarity)  
✅ 5. Search System with Ranking  
✅ 6. Query Expansion (Synonym-based)  
✅ 7. System Evaluation (Precision@k)  

**Libraries Used**: Only `math`, `collections`, `re`, `os` (all allowed)

---

## Author
Information Retrieval Course Project Implementation
