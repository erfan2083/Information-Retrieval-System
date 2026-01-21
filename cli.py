#!/usr/bin/env python3
"""
Information Retrieval System - Command Line Interface
======================================================
Interactive command-line interface for the IR system.

Usage:
    python cli.py [documents_path] [synonyms_file]

Commands:
    search <query>         - Search for documents
    expand <query>         - Search with query expansion
    show dictionary        - Display the dictionary
    show index             - Display the inverted index
    show compressed        - Display the compressed index
    show tfidf             - Display TF-IDF values
    show documents         - List all documents
    evaluate               - Run system evaluation
    help                   - Show available commands
    quit                   - Exit the program
"""

import sys
import os

# Import the IR system
from ir_system import IRSystem


def print_header():
    """Print the system header"""
    print("\n" + "="*60)
    print("   INFORMATION RETRIEVAL SYSTEM - CLI")
    print("="*60)


def print_help():
    """Print available commands"""
    print("\nAvailable Commands:")
    print("-" * 40)
    print("  search <query>     - Search for documents")
    print("  expand <query>     - Search with query expansion")
    print("  show dictionary    - Display the dictionary")
    print("  show index         - Display the inverted index")
    print("  show compressed    - Display the compressed index")
    print("  show tfidf         - Display TF-IDF values")
    print("  show documents     - List all documents")
    print("  evaluate           - Run system evaluation")
    print("  help               - Show this help message")
    print("  quit/exit          - Exit the program")


def main():
    """Main CLI function"""
    print_header()
    
    # Get paths from command line or use defaults
    documents_path = sys.argv[1] if len(sys.argv) > 1 else "documents"
    synonyms_file = sys.argv[2] if len(sys.argv) > 2 else "synonyms.txt"
    
    if not os.path.exists(documents_path):
        print(f"Error: Documents path '{documents_path}' not found!")
        print("Usage: python cli.py [documents_path] [synonyms_file]")
        sys.exit(1)
    
    print(f"\nInitializing IR System...")
    print(f"Documents path: {documents_path}")
    print(f"Synonyms file: {synonyms_file}")
    
    # Initialize the IR system
    ir_system = IRSystem(
        documents_path=documents_path,
        synonyms_file=synonyms_file if os.path.exists(synonyms_file) else None,
        use_stemming=True
    )
    
    print("\nSystem ready! Type 'help' for available commands.\n")
    
    # Predefined test queries for evaluation
    evaluation_queries = [
        ("weather sunny rain", {1, 5}),           # Doc1 and Doc5 are about weather
        ("music songs emotions", {6, 8}),         # Doc6 and Doc8 are about music
        ("food eating healthy", {3}),             # Doc3 is about food
        ("travel places culture", {9}),           # Doc9 is about traveling
        ("animals pets wildlife", {10}),          # Doc10 is about animals
    ]
    
    # Command loop
    while True:
        try:
            user_input = input("IR> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        parts = user_input.split(maxsplit=1)
        command = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""
        
        if command in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        elif command == 'help':
            print_help()
        
        elif command == 'search':
            if not args:
                print("Usage: search <query>")
                continue
            
            results, terms = ir_system.search(args, top_k=10, use_expansion=False)
            print(f"\nQuery terms: {terms}")
            print(f"\nTop results for '{args}':")
            print("-" * 40)
            
            if not results:
                print("  No matching documents found.")
            else:
                for i, (doc_id, score) in enumerate(results, 1):
                    filename = ir_system.doc_names[doc_id]
                    print(f"  {i}. {filename} (Score: {score:.4f})")
            print()
        
        elif command == 'expand':
            if not args:
                print("Usage: expand <query>")
                continue
            
            results, terms = ir_system.search(args, top_k=10, use_expansion=True)
            print(f"\nExpanded query terms: {terms}")
            print(f"\nTop results for '{args}' (with expansion):")
            print("-" * 40)
            
            if not results:
                print("  No matching documents found.")
            else:
                for i, (doc_id, score) in enumerate(results, 1):
                    filename = ir_system.doc_names[doc_id]
                    print(f"  {i}. {filename} (Score: {score:.4f})")
            print()
        
        elif command == 'show':
            what = args.lower()
            
            if what == 'dictionary':
                ir_system.dictionary.display(top_n=30)
            
            elif what == 'index':
                ir_system.inverted_index.display(top_n=20)
            
            elif what == 'compressed':
                ir_system.compressed_index.display(ir_system.inverted_index, top_n=15)
            
            elif what == 'tfidf':
                ir_system.vsm.display_tfidf(top_n=15)
            
            elif what == 'documents':
                print("\nLoaded Documents:")
                print("-" * 40)
                for doc_id in sorted(ir_system.doc_names.keys()):
                    filename = ir_system.doc_names[doc_id]
                    term_count = len(ir_system.processed_documents[doc_id])
                    print(f"  DocID {doc_id}: {filename} ({term_count} terms)")
                print()
            
            else:
                print("Usage: show [dictionary|index|compressed|tfidf|documents]")
        
        elif command == 'evaluate':
            ir_system.evaluator = type(ir_system.evaluator)()  # Reset evaluator
            ir_system.run_evaluation(evaluation_queries)
        
        else:
            print(f"Unknown command: '{command}'. Type 'help' for available commands.")


if __name__ == "__main__":
    main()
