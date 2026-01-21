"""
Information Retrieval System
============================
A complete IR system implementing:
1. Preprocessing and Dictionary Building
2. Inverted Index Construction
3. Index Compression (Gap Encoding)
4. Vector Space Model (TF-IDF + Cosine Similarity)
5. Search System
6. Query Expansion
7. System Evaluation

Author: IR Course Project
"""

import os
import re
import math
from collections import defaultdict

# ============================================================================
# SECTION 1: PREPROCESSING MODULE
# ============================================================================

class Preprocessor:
    """Handles text preprocessing: lowercase, punctuation removal, tokenization"""
    
    def __init__(self, use_stemming=True):
        self.use_stemming = use_stemming
        # Simple stemming rules (Porter-like simplified)
        self.suffix_rules = [
            ('ing', ''), ('ed', ''), ('ly', ''), ('ies', 'y'),
            ('es', ''), ('s', ''), ('tion', 't'), ('ment', '')
        ]
    
    def preprocess(self, text):
        """
        Preprocess text:
        1. Convert to lowercase
        2. Remove punctuation and non-alphabetic characters
        3. Tokenize
        4. Apply simple stemming (optional)
        """
        # Step 1: Convert to lowercase
        text = text.lower()
        
        # Step 2: Remove punctuation and non-alphabetic characters
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # Step 3: Tokenize (split by whitespace)
        tokens = text.split()
        
        # Step 4: Apply stemming if enabled
        if self.use_stemming:
            tokens = [self.simple_stem(token) for token in tokens]
        
        # Remove empty tokens and short words (length < 2)
        tokens = [t for t in tokens if len(t) >= 2]
        
        return tokens
    
    def simple_stem(self, word):
        """Apply simple suffix stripping stemming"""
        for suffix, replacement in self.suffix_rules:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)] + replacement
        return word


# ============================================================================
# SECTION 2: DICTIONARY BUILDER
# ============================================================================

class Dictionary:
    """
    Builds and maintains the term dictionary with document frequencies (df).
    Structure: term -> df (number of documents containing the term)
    """
    
    def __init__(self):
        self.terms = {}  # term -> df
    
    def add_document_terms(self, terms):
        """Add unique terms from a single document"""
        unique_terms = set(terms)
        for term in unique_terms:
            if term in self.terms:
                self.terms[term] += 1
            else:
                self.terms[term] = 1
    
    def get_df(self, term):
        """Get document frequency for a term"""
        return self.terms.get(term, 0)
    
    def get_vocabulary_size(self):
        """Return the number of unique terms"""
        return len(self.terms)
    
    def get_all_terms(self):
        """Return all terms in the dictionary"""
        return list(self.terms.keys())
    
    def display(self, top_n=20):
        """Display dictionary entries"""
        print(f"\n{'='*60}")
        print("DICTIONARY (Term -> Document Frequency)")
        print(f"{'='*60}")
        print(f"Total unique terms: {self.get_vocabulary_size()}")
        print(f"\nTop {top_n} terms by document frequency:")
        print("-" * 40)
        
        sorted_terms = sorted(self.terms.items(), key=lambda x: x[1], reverse=True)
        for term, df in sorted_terms[:top_n]:
            print(f"  {term:20s} -> df: {df}")


# ============================================================================
# SECTION 3: INVERTED INDEX
# ============================================================================

class InvertedIndex:
    """
    Inverted Index: term -> [docID1, docID2, ...]
    Each term maps to a list of document IDs where it appears.
    """
    
    def __init__(self):
        self.index = defaultdict(set)  # Using set to avoid duplicates
    
    def add_document(self, doc_id, terms):
        """Add a document's terms to the inverted index"""
        for term in terms:
            self.index[term].add(doc_id)
    
    def get_postings(self, term):
        """Get the list of document IDs for a term"""
        return sorted(list(self.index.get(term, set())))
    
    def get_postings_set(self, term):
        """Get the set of document IDs for a term"""
        return self.index.get(term, set())
    
    def display(self, top_n=15):
        """Display inverted index entries"""
        print(f"\n{'='*60}")
        print("INVERTED INDEX (Term -> Document IDs)")
        print(f"{'='*60}")
        print(f"Total indexed terms: {len(self.index)}")
        print(f"\nSample entries:")
        print("-" * 40)
        
        count = 0
        for term, doc_ids in sorted(self.index.items()):
            if count >= top_n:
                break
            print(f"  {term:20s} -> {sorted(doc_ids)}")
            count += 1


# ============================================================================
# SECTION 4: COMPRESSED INDEX (Gap Encoding)
# ============================================================================

class CompressedIndex:
    """
    Compressed Inverted Index using Gap Encoding.
    Instead of storing [1, 5, 8, 12], we store [1, 4, 3, 4] (differences).
    """
    
    def __init__(self, inverted_index):
        self.compressed_index = {}
        self.compress(inverted_index)
    
    def compress(self, inverted_index):
        """Compress the inverted index using gap encoding"""
        for term, doc_ids in inverted_index.index.items():
            sorted_ids = sorted(doc_ids)
            if len(sorted_ids) == 0:
                continue
            
            # Gap encoding: store first ID, then differences
            gaps = [sorted_ids[0]]  # First ID stored as-is
            for i in range(1, len(sorted_ids)):
                gaps.append(sorted_ids[i] - sorted_ids[i-1])
            
            # Store as comma-separated string for additional compression
            self.compressed_index[term] = ','.join(map(str, gaps))
    
    def decompress(self, term):
        """Decompress and return the original document IDs for a term"""
        if term not in self.compressed_index:
            return []
        
        # Parse the compressed string
        gaps = list(map(int, self.compressed_index[term].split(',')))
        
        # Reconstruct original IDs
        doc_ids = [gaps[0]]
        for i in range(1, len(gaps)):
            doc_ids.append(doc_ids[-1] + gaps[i])
        
        return doc_ids
    
    def get_compression_stats(self, inverted_index):
        """Calculate compression statistics"""
        original_size = 0
        compressed_size = 0
        
        for term, doc_ids in inverted_index.index.items():
            # Original size: each docID as string
            original_size += sum(len(str(doc_id)) for doc_id in doc_ids)
            original_size += len(doc_ids) - 1  # Separators
            
            # Compressed size
            if term in self.compressed_index:
                compressed_size += len(self.compressed_index[term])
        
        return original_size, compressed_size
    
    def display(self, inverted_index, top_n=10):
        """Display compressed index with comparison"""
        print(f"\n{'='*60}")
        print("COMPRESSED INDEX (Gap Encoding)")
        print(f"{'='*60}")
        
        orig_size, comp_size = self.get_compression_stats(inverted_index)
        ratio = (1 - comp_size/orig_size) * 100 if orig_size > 0 else 0
        
        print(f"Original size (chars): {orig_size}")
        print(f"Compressed size (chars): {comp_size}")
        print(f"Compression ratio: {ratio:.1f}% reduction")
        print(f"\nSample compressed entries:")
        print("-" * 60)
        print(f"{'Term':<20} {'Original IDs':<20} {'Gaps (Compressed)':<20}")
        print("-" * 60)
        
        count = 0
        for term in sorted(self.compressed_index.keys()):
            if count >= top_n:
                break
            original = sorted(inverted_index.index[term])
            compressed = self.compressed_index[term]
            print(f"{term:<20} {str(original):<20} [{compressed}]")
            count += 1


# ============================================================================
# SECTION 5: VECTOR SPACE MODEL (TF-IDF)
# ============================================================================

class VectorSpaceModel:
    """
    Vector Space Model implementation with TF-IDF weighting.
    - TF (Term Frequency): How often a term appears in a document
    - IDF (Inverse Document Frequency): How rare a term is across all documents
    - TF-IDF = TF * IDF
    - Cosine Similarity: Measures angle between document and query vectors
    """
    
    def __init__(self, documents, dictionary, num_docs):
        """
        Initialize VSM with document collection.
        documents: dict of {doc_id: list of terms}
        dictionary: Dictionary object with df values
        num_docs: Total number of documents
        """
        self.documents = documents
        self.dictionary = dictionary
        self.num_docs = num_docs
        self.tf = {}        # {doc_id: {term: tf_value}}
        self.idf = {}       # {term: idf_value}
        self.tfidf = {}     # {doc_id: {term: tfidf_value}}
        self.doc_lengths = {}  # {doc_id: vector_length}
        
        self._compute_tf()
        self._compute_idf()
        self._compute_tfidf()
        self._compute_doc_lengths()
    
    def _compute_tf(self):
        """Compute Term Frequency for each term in each document"""
        for doc_id, terms in self.documents.items():
            self.tf[doc_id] = {}
            term_counts = defaultdict(int)
            for term in terms:
                term_counts[term] += 1
            
            # TF with logarithmic scaling: 1 + log(tf) if tf > 0, else 0
            for term, count in term_counts.items():
                self.tf[doc_id][term] = 1 + math.log10(count) if count > 0 else 0
    
    def _compute_idf(self):
        """Compute Inverse Document Frequency for each term"""
        for term in self.dictionary.get_all_terms():
            df = self.dictionary.get_df(term)
            if df > 0:
                self.idf[term] = math.log10(self.num_docs / df)
            else:
                self.idf[term] = 0
    
    def _compute_tfidf(self):
        """Compute TF-IDF for each term in each document"""
        for doc_id in self.documents:
            self.tfidf[doc_id] = {}
            for term, tf_val in self.tf[doc_id].items():
                idf_val = self.idf.get(term, 0)
                self.tfidf[doc_id][term] = tf_val * idf_val
    
    def _compute_doc_lengths(self):
        """Compute vector length (magnitude) for each document"""
        for doc_id in self.tfidf:
            length = math.sqrt(sum(v**2 for v in self.tfidf[doc_id].values()))
            self.doc_lengths[doc_id] = length if length > 0 else 1
    
    def compute_query_vector(self, query_terms):
        """Compute TF-IDF vector for a query"""
        query_tf = defaultdict(int)
        for term in query_terms:
            query_tf[term] += 1
        
        query_vector = {}
        for term, count in query_tf.items():
            tf_val = 1 + math.log10(count) if count > 0 else 0
            idf_val = self.idf.get(term, 0)
            query_vector[term] = tf_val * idf_val
        
        return query_vector
    
    def cosine_similarity(self, query_vector, doc_id):
        """Compute cosine similarity between query and document"""
        doc_vector = self.tfidf.get(doc_id, {})
        
        # Compute dot product
        dot_product = 0
        for term, q_weight in query_vector.items():
            if term in doc_vector:
                dot_product += q_weight * doc_vector[term]
        
        # Compute query length
        query_length = math.sqrt(sum(v**2 for v in query_vector.values()))
        if query_length == 0:
            return 0
        
        # Cosine similarity = dot_product / (|query| * |doc|)
        doc_length = self.doc_lengths.get(doc_id, 1)
        return dot_product / (query_length * doc_length)
    
    def search(self, query_terms, top_k=5):
        """
        Search for documents matching the query.
        Returns top-k documents ranked by cosine similarity.
        """
        query_vector = self.compute_query_vector(query_terms)
        
        # Compute similarity scores for all documents
        scores = []
        for doc_id in self.documents:
            similarity = self.cosine_similarity(query_vector, doc_id)
            if similarity > 0:
                scores.append((doc_id, similarity))
        
        # Sort by similarity (descending) and return top-k
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def display_tfidf(self, top_n=10):
        """Display TF-IDF values"""
        print(f"\n{'='*60}")
        print("TF-IDF VALUES")
        print(f"{'='*60}")
        
        print("\nIDF values (top terms by IDF):")
        print("-" * 40)
        sorted_idf = sorted(self.idf.items(), key=lambda x: x[1], reverse=True)
        for term, idf_val in sorted_idf[:top_n]:
            print(f"  {term:20s} -> IDF: {idf_val:.4f}")
        
        print("\nSample TF-IDF values per document:")
        print("-" * 40)
        for doc_id in sorted(self.documents.keys())[:3]:
            print(f"\n  Document {doc_id}:")
            sorted_tfidf = sorted(self.tfidf[doc_id].items(), key=lambda x: x[1], reverse=True)
            for term, val in sorted_tfidf[:5]:
                print(f"    {term:15s}: {val:.4f}")


# ============================================================================
# SECTION 6: QUERY EXPANSION
# ============================================================================

class QueryExpander:
    """
    Query Expansion using synonyms.
    Adds related terms to the original query to improve recall.
    """
    
    def __init__(self, synonyms_file=None):
        self.synonyms = defaultdict(list)
        if synonyms_file and os.path.exists(synonyms_file):
            self._load_synonyms(synonyms_file)
    
    def _load_synonyms(self, filepath):
        """Load synonyms from file. Format: word:syn1,syn2,syn3"""
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if ':' in line:
                    word, syns = line.split(':', 1)
                    word = word.strip().lower()
                    syn_list = [s.strip().lower() for s in syns.split(',')]
                    self.synonyms[word] = syn_list
                    # Also add reverse mappings
                    for syn in syn_list:
                        if word not in self.synonyms[syn]:
                            self.synonyms[syn].append(word)
    
    def expand_query(self, query_terms, preprocessor=None):
        """
        Expand query by adding synonyms.
        Returns expanded list of terms.
        """
        expanded = list(query_terms)  # Start with original terms
        
        for term in query_terms:
            if term in self.synonyms:
                for syn in self.synonyms[term]:
                    if preprocessor:
                        syn = preprocessor.simple_stem(syn)
                    if syn not in expanded:
                        expanded.append(syn)
        
        return expanded
    
    def display_expansion(self, original_terms, expanded_terms):
        """Display query expansion results"""
        print(f"\n{'='*60}")
        print("QUERY EXPANSION")
        print(f"{'='*60}")
        print(f"Original query terms: {original_terms}")
        print(f"Expanded query terms: {expanded_terms}")
        added = [t for t in expanded_terms if t not in original_terms]
        print(f"Added terms: {added}")


# ============================================================================
# SECTION 7: EVALUATION
# ============================================================================

class Evaluator:
    """
    System evaluation using Precision@k metric.
    Precision@k = (Number of relevant documents in top-k) / k
    """
    
    def __init__(self):
        self.results = []
    
    def precision_at_k(self, retrieved_docs, relevant_docs, k):
        """
        Calculate Precision@k.
        retrieved_docs: list of (doc_id, score) tuples
        relevant_docs: set of relevant document IDs
        k: number of top results to consider
        """
        top_k = retrieved_docs[:k]
        relevant_in_top_k = sum(1 for doc_id, _ in top_k if doc_id in relevant_docs)
        return relevant_in_top_k / k if k > 0 else 0
    
    def evaluate_query(self, query_name, retrieved_docs, relevant_docs, k=5):
        """Evaluate a single query and store results"""
        precision = self.precision_at_k(retrieved_docs, relevant_docs, k)
        result = {
            'query': query_name,
            'retrieved': retrieved_docs[:k],
            'relevant': relevant_docs,
            'precision_at_k': precision,
            'k': k
        }
        self.results.append(result)
        return precision
    
    def display_results(self):
        """Display all evaluation results"""
        print(f"\n{'='*60}")
        print("EVALUATION RESULTS")
        print(f"{'='*60}")
        
        total_precision = 0
        for result in self.results:
            print(f"\nQuery: '{result['query']}'")
            print(f"  Relevant docs: {result['relevant']}")
            print(f"  Top-{result['k']} retrieved:")
            for doc_id, score in result['retrieved']:
                is_relevant = "✓" if doc_id in result['relevant'] else "✗"
                print(f"    {is_relevant} {doc_id} (score: {score:.4f})")
            print(f"  Precision@{result['k']}: {result['precision_at_k']:.2%}")
            total_precision += result['precision_at_k']
        
        if self.results:
            avg_precision = total_precision / len(self.results)
            print(f"\n{'='*60}")
            print(f"Mean Precision@k: {avg_precision:.2%}")
            print(f"{'='*60}")


# ============================================================================
# SECTION 8: MAIN IR SYSTEM
# ============================================================================

class IRSystem:
    """
    Complete Information Retrieval System integrating all components.
    """
    
    def __init__(self, documents_path, synonyms_file=None, use_stemming=True):
        self.documents_path = documents_path
        self.synonyms_file = synonyms_file
        self.preprocessor = Preprocessor(use_stemming)
        self.dictionary = Dictionary()
        self.inverted_index = InvertedIndex()
        self.compressed_index = None
        self.vsm = None
        self.query_expander = QueryExpander(synonyms_file)
        self.evaluator = Evaluator()
        
        # Document storage
        self.raw_documents = {}      # {doc_id: raw_text}
        self.processed_documents = {}  # {doc_id: [terms]}
        self.doc_names = {}          # {doc_id: filename}
        
        # Build the system
        self._load_documents()
        self._build_index()
    
    def _load_documents(self):
        """Load and preprocess all documents from the documents folder"""
        print(f"\n{'='*60}")
        print("LOADING AND PREPROCESSING DOCUMENTS")
        print(f"{'='*60}")
        
        # Natural sort function to handle Doc1, Doc2, ..., Doc10 correctly
        def natural_sort_key(filename):
            import re
            return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', filename)]
        
        doc_id = 1
        files = sorted([f for f in os.listdir(self.documents_path) if f.endswith('.txt')], 
                      key=natural_sort_key)
        
        for filename in files:
                filepath = os.path.join(self.documents_path, filename)
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Store raw content
                self.raw_documents[doc_id] = content
                self.doc_names[doc_id] = filename
                
                # Preprocess
                terms = self.preprocessor.preprocess(content)
                self.processed_documents[doc_id] = terms
                
                print(f"  Loaded: {filename} (DocID: {doc_id}, Terms: {len(terms)})")
                doc_id += 1
        
        print(f"\nTotal documents loaded: {len(self.raw_documents)}")
    
    def _build_index(self):
        """Build dictionary, inverted index, and compressed index"""
        print(f"\n{'='*60}")
        print("BUILDING INDEX")
        print(f"{'='*60}")
        
        # Build dictionary and inverted index
        for doc_id, terms in self.processed_documents.items():
            # Add to dictionary (only unique terms counted)
            self.dictionary.add_document_terms(terms)
            
            # Add to inverted index
            self.inverted_index.add_document(doc_id, terms)
        
        print(f"Dictionary built: {self.dictionary.get_vocabulary_size()} unique terms")
        print(f"Inverted index built: {len(self.inverted_index.index)} terms indexed")
        
        # Build compressed index
        self.compressed_index = CompressedIndex(self.inverted_index)
        print("Compressed index built using Gap Encoding")
        
        # Build Vector Space Model
        self.vsm = VectorSpaceModel(
            self.processed_documents,
            self.dictionary,
            len(self.raw_documents)
        )
        print("Vector Space Model (TF-IDF) computed")
    
    def search(self, query, top_k=5, use_expansion=False):
        """
        Search for documents matching the query.
        Returns ranked list of (doc_id, score) tuples.
        """
        # Preprocess query
        query_terms = self.preprocessor.preprocess(query)
        
        # Optionally expand query
        if use_expansion:
            query_terms = self.query_expander.expand_query(query_terms, self.preprocessor)
        
        # Search using VSM
        results = self.vsm.search(query_terms, top_k)
        
        return results, query_terms
    
    def interactive_search(self):
        """Interactive search mode via command line"""
        print(f"\n{'='*60}")
        print("INTERACTIVE SEARCH MODE")
        print(f"{'='*60}")
        print("Enter your queries (type 'quit' to exit)")
        print("Add '!expand' to use query expansion")
        print()
        
        while True:
            query = input("Query> ").strip()
            
            if query.lower() == 'quit':
                break
            
            if not query:
                continue
            
            use_expansion = '!expand' in query.lower()
            query = query.replace('!expand', '').replace('!EXPAND', '').strip()
            
            results, query_terms = self.search(query, top_k=5, use_expansion=use_expansion)
            
            print(f"\nQuery terms: {query_terms}")
            if use_expansion:
                print("(Query expansion enabled)")
            print(f"\nTop-5 Results:")
            print("-" * 40)
            
            if not results:
                print("  No matching documents found.")
            else:
                for doc_id, score in results:
                    filename = self.doc_names[doc_id]
                    print(f"  {filename} (DocID: {doc_id}) - Score: {score:.4f}")
            print()
    
    def run_evaluation(self, test_queries):
        """
        Run evaluation on test queries.
        test_queries: list of (query_text, relevant_doc_ids) tuples
        """
        print(f"\n{'='*60}")
        print("RUNNING SYSTEM EVALUATION")
        print(f"{'='*60}")
        
        k = 5  # Precision@5
        
        for query_text, relevant_docs in test_queries:
            # Without expansion
            results, _ = self.search(query_text, top_k=k, use_expansion=False)
            self.evaluator.evaluate_query(
                f"{query_text} (no expansion)",
                results,
                relevant_docs,
                k
            )
            
            # With expansion
            results_expanded, expanded_terms = self.search(query_text, top_k=k, use_expansion=True)
            self.evaluator.evaluate_query(
                f"{query_text} (with expansion)",
                results_expanded,
                relevant_docs,
                k
            )
        
        self.evaluator.display_results()
    
    def display_all_structures(self):
        """Display all index structures"""
        self.dictionary.display()
        self.inverted_index.display()
        self.compressed_index.display(self.inverted_index)
        self.vsm.display_tfidf()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main function to demonstrate the complete IR system"""
    
    print("\n" + "="*70)
    print("   INFORMATION RETRIEVAL SYSTEM - COMPLETE IMPLEMENTATION")
    print("="*70)
    
    # Initialize the IR system
    documents_path = "/documents"
    synonyms_file = "synonyms.txt"
    
    ir_system = IRSystem(
        documents_path=documents_path,
        synonyms_file=synonyms_file,
        use_stemming=True
    )
    
    # Display all data structures
    ir_system.display_all_structures()
    
    # Test queries with search
    print(f"\n{'='*70}")
    print("   SEARCH DEMONSTRATIONS")
    print("="*70)
    
    test_searches = [
        "weather summer winter rain",
        "music songs emotions relax",
        "books reading learning",
        "food healthy eating diet",
        "travel places countries culture",
        "animals pets wild",
    ]
    
    for query in test_searches:
        print(f"\n{'─'*50}")
        print(f"Query: \"{query}\"")
        print(f"{'─'*50}")
        
        # Search without expansion
        results, terms = ir_system.search(query, top_k=5, use_expansion=False)
        print(f"\nPreprocessed terms: {terms}")
        print("\nResults (without expansion):")
        for doc_id, score in results:
            filename = ir_system.doc_names[doc_id]
            print(f"  {filename} (DocID: {doc_id}) - Score: {score:.4f}")
        
        # Search with expansion
        results_exp, terms_exp = ir_system.search(query, top_k=5, use_expansion=True)
        print(f"\nExpanded terms: {terms_exp}")
        print("\nResults (with expansion):")
        for doc_id, score in results_exp:
            filename = ir_system.doc_names[doc_id]
            print(f"  {filename} (DocID: {doc_id}) - Score: {score:.4f}")
    
    # Define test queries with their relevant documents for evaluation
    # Based on document contents (after natural sorting):
    # Doc1.txt (ID=1): Weather (summer, winter, rain, snow, meteorologists)
    # Doc2.txt (ID=2): Books (reading, fiction, non-fiction, learning)
    # Doc3.txt (ID=3): Food (healthy eating, nutrients, diet, meals)
    # Doc4.txt (ID=4): Morning routine (coffee, walk, emails, neighborhood)
    # Doc5.txt (ID=5): Nice weather outside (sun, birds, flowers, picnic, park)
    # Doc6.txt (ID=6): Music (emotions, genres, relaxation, songs)
    # Doc7.txt (ID=7): Internet (online, shopping, security, information)
    # Doc8.txt (ID=8): Music (culture, genres, emotions, digital, universal)
    # Doc9.txt (ID=9): Traveling (places, cultures, educational, countries)
    # Doc10.txt (ID=10): Animals (pets, wild animals, endangered species)
    
    evaluation_queries = [
        ("weather sunny rain", {1, 5}),           # Doc1 and Doc5 are about weather
        ("music songs emotions", {6, 8}),         # Doc6 and Doc8 are about music
        ("food eating healthy", {3}),             # Doc3 is about food
        ("travel places culture", {9}),           # Doc9 is about traveling
        ("animals pets wildlife", {10}),          # Doc10 is about animals
    ]
    
    # Run evaluation
    ir_system.run_evaluation(evaluation_queries)
    
    # Demonstrate compressed index search
    print(f"\n{'='*70}")
    print("   COMPRESSED INDEX VERIFICATION")
    print("="*70)
    
    # Test that compressed index can be decompressed correctly
    test_terms = ['weather', 'music', 'food', 'people']
    print("\nVerifying compressed index decompression:")
    for term in test_terms:
        original = ir_system.inverted_index.get_postings(term)
        decompressed = ir_system.compressed_index.decompress(term)
        match = "✓" if original == decompressed else "✗"
        print(f"  {term:15s}: Original={original}, Decompressed={decompressed} {match}")
    
    print("\n" + "="*70)
    print("   SYSTEM DEMONSTRATION COMPLETE")
    print("="*70)
    
    return ir_system


if __name__ == "__main__":
    ir_system = main()
