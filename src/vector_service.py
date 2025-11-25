import pandas as pd
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from chromadb.utils import embedding_functions
from langchain_core.documents import Document
from typing import List
from data_scrapper import fetch_arxiv_papers
from chromadb.errors import NotFoundError

# --- Configuration ---
# Path for persistent storage (This is why your 'chroma_data/' folder exists)
CHROMA_DATA_PATH = "chroma_data/" 
COLLECTION_NAME = "arxiv_innovation_collection" 
# The fast, free, open-source embedding model [16]
EMBED_MODEL = "all-MiniLM-L6-v2" 

def load_or_create_vector_store(documents: pd.DataFrame):
    """
    Loads an existing ChromaDB collection or creates a new one from the given documents.
    Uses Sentence Transformers for embeddings and persists data to disk.
    """
    
    # 1. Initialize Persistent Client 
    client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)
    
    # 2. Define the Embedding Function
    # ChromaDB uses this function to turn text into vectors automatically 
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )

    # 3. Check for existing collection
    try:
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_func
        )
        if collection.count() > 0:
            print(f"-> Collection '{COLLECTION_NAME}' loaded. Items: {collection.count()} (Indexing skipped for persistence).")
            return collection
            
    except NotFoundError:
        pass 
    
    # 4. Collection Creation and Indexing (Only if collection doesn't exist)
    print(f"-> Collection '{COLLECTION_NAME}' not found. Indexing new data...")
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_func,
        metadata={"hnsw:space": "cosine"} 
    )

    # --- NLP Step 2: Chunking (Splitting Documents) ---
    
    # Convert DataFrame records to LangChain Document objects
    langchain_documents: List = [
        Document(
            page_content=row['abstract'],
            metadata={
                'id': row['id'],
                'title': row['title'],
                'link': row['link'],
                'categories': row['categories']
            }
        )
        for index, row in documents.iterrows()
    ]
    
    # Text Splitter: breaks documents into chunks with overlap for context 
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=7500,  
        chunk_overlap=150 
    )
    texts = text_splitter.split_documents(langchain_documents)
    
    print(f"-> Original documents split into {len(texts)} chunks.")
    
    # 5. Add Documents to ChromaDB (Vectorization and Indexing)
    collection.add(
        documents=[t.page_content for t in texts],
        metadatas=[t.metadata for t in texts],
        ids=[f"doc_{i}" for i in range(len(texts))]
    )
    
    print(f"-> Indexing complete. Total items in collection: {collection.count()}")
    return collection


if __name__ == '__main__':
    data_df = fetch_arxiv_papers(max_results=50) 

    if not data_df.empty:
        #... (code to initialize collection is here)
        collection = load_or_create_vector_store(data_df)
        
        # 3. Test Semantic Search (Your Recommendation Feature)
        test_query = "a new technique for training deep learning models with human feedback"
        print(f"\n--- Testing Semantic Search (Recommendation) for: '{test_query}' ---")
        
        # Perform semantic search (similarity search)
        results = collection.query(
            query_texts=[test_query],
            n_results=3, # Retrieve Top 3 most relevant context chunks
            include=['documents', 'metadatas']
        )
        
        # --- FIX START: Safely extract the data lists ---
        
        # The 'documents' list contains lists of chunks; we flatten it to the first inner list
        # Normalize Chroma's nested-return format. Chroma returns lists per query,
        # so for a single query the structure is typically: {'documents': [[doc1,doc2,...]], 'metadatas': [[m1,m2,...]]}
        docs_outer = results.get('documents', [])
        metas_outer = results.get('metadatas', [])

        # Unwrap one level if needed (single-query case)
        if len(docs_outer) == 1 and isinstance(docs_outer[0], list):
            retrieved_chunks = docs_outer[0]
        else:
            retrieved_chunks = docs_outer

        if len(metas_outer) == 1 and isinstance(metas_outer[0], list):
            retrieved_metadatas = metas_outer[0]
        else:
            retrieved_metadatas = metas_outer

        # Iterate safely pairing each chunk with its metadata (metadata may be missing)
        for i, doc_chunk in enumerate(retrieved_chunks):
            metadata_dict = retrieved_metadatas[i] if i < len(retrieved_metadatas) else {}


            print(f"\nResult {i+1} (Recommended Article Snippet):")
            print(f"Title: {metadata_dict.get('title')}")
            # doc_chunk should be a string here; guard in case it's not
            snippet = doc_chunk if isinstance(doc_chunk, str) else (doc_chunk[0] if doc_chunk else "")
            print(f"Snippet: {snippet[:150]}...")
            print(f"Source Link: {metadata_dict.get('link')}")
    else:
        print("Data fetch failed. Cannot initialize vector store.")