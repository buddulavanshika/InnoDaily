import streamlit as st
import pandas as pd
import os
import time # Used for unique key generation in feedback widget
import evaluate # NEW: Import the evaluation library
from transformers import pipeline
from data_scrapper import fetch_arxiv_papers
from vector_service import load_or_create_vector_store, CHROMA_DATA_PATH, EMBED_MODEL
from chromadb.api.models.Collection import Collection
from typing import Dict, Any, List

# --- Configuration ---
PROFILE_FILE = "user_profiles.csv"

# --- LLM and Vector Store Initialization (Cached for performance) ---

@st.cache_resource
def get_summarizer():
    """Load the BART summarization model (Local-First LLM)."""
    print("Loading BART-Large-CNN Summarization Model...")
    try:
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        print("BART model loaded successfully.")
        return summarizer
    except Exception as e:
        st.error(f"Error loading BART model: {e}. Please ensure 'pip install transformers' was run.")
        return None

@st.cache_resource
def get_chroma_collection(df: pd.DataFrame) -> Collection:
    """Load or create the persistent ChromaDB collection (runs only once)."""
    return load_or_create_vector_store(df)

# --- User Profile Management (CSV persistence) ---

def load_user_profiles() -> pd.DataFrame:
    """Loads the persistent user profile data from CSV."""
    if os.path.exists(PROFILE_FILE):
        return pd.read_csv(PROFILE_FILE)
    return pd.DataFrame(columns=['email', 'topics'])

def save_user_profile(email: str, topics: List[str]):
    """Appends a new user profile to the CSV file (Simulated Database)."""
    df = load_user_profiles()
    
    if email not in df['email'].values:
        new_row = pd.DataFrame([{'email': email, 'topics': ', '.join(topics)}])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(PROFILE_FILE, index=False)
        return True 
    return False 

# --- RAG Core Logic: Retrieval + Generation ---

def generate_recommendation_and_summary(collection: Collection, summarizer: pipeline, topics: List[str]) -> Dict[str, Any]:
    """
    Executes the full RAG pipeline and calculates core metrics (Similarity & ROUGE-L).
    """
    query_text = "new research or innovation related to " + ", ".join(topics)
    
    # 1. Semantic Search (The Recommendation)
    results = collection.query(
        query_texts=[query_text],
        n_results=5, 
        # NEW: Include 'distances' for the similarity metric
        include=['documents', 'metadatas', 'distances'] 
    )
    
    if not results or not results.get('documents'):
        return {"summary": "No relevant innovation articles found for your selected topics.", "source_docs": []}

    # --- METRIC 1: SIMILARITY SCORE (RETRIEVAL QUALITY) ---
    # Chroma returns distances nested per query; normalize to a single float (0 = identical)
    distances_outer = results.get('distances', [])
    top_distance = 1.0
    if isinstance(distances_outer, list) and len(distances_outer) > 0:
        if isinstance(distances_outer[0], list) and len(distances_outer[0]) > 0:
            top_distance = distances_outer[0][0]
        elif isinstance(distances_outer[0], (int, float)):
            top_distance = distances_outer[0]
    try:
        similarity_score = float(max(0.0, 1.0 - float(top_distance)))
    except Exception:
        similarity_score = 0.0
    # --- END METRIC 1 ---

    # 2. Augmentation and Context Preparation
    docs_outer = results.get('documents', [])
    metas_outer = results.get('metadatas', [])

    # Unwrap list nesting from ChromaDB output (single-query returns inner list)
    if len(docs_outer) == 1 and isinstance(docs_outer[0], list):
        context_chunks = docs_outer[0]
    else:
        context_chunks = docs_outer

    if len(metas_outer) == 1 and isinstance(metas_outer[0], list):
        retrieved_metadatas = metas_outer[0]
    else:
        retrieved_metadatas = metas_outer

    full_context = " ".join([c for c in context_chunks if isinstance(c, str)])

    # Extract unique source metadata for citation
    source_docs = []
    seen_ids = set()
    for metadata_dict in retrieved_metadatas:
        # metadata_dict may itself be a list in some formats; ensure it's a dict
        if isinstance(metadata_dict, list) and len(metadata_dict) > 0:
            metadata_dict = metadata_dict[0]
        if not isinstance(metadata_dict, dict):
            continue
        doc_id = metadata_dict.get('id')
        if doc_id and doc_id not in seen_ids:
            source_docs.append({
                'title': metadata_dict.get('title'),
                'link': metadata_dict.get('link'),
                'categories': metadata_dict.get('categories'),
                'abstract': metadata_dict.get('abstract')
            })
            seen_ids.add(doc_id)

    # 3. LLM Generation (Abstractive Summarization)
    try:
        summary_result = summarizer(
            full_context,
            max_length=600,
            min_length=100,
            do_sample=False 
        )
        # HuggingFace summarization pipeline returns a list of dicts
        if isinstance(summary_result, list) and len(summary_result) > 0:
            summary = summary_result[0].get('summary_text', '')
        elif isinstance(summary_result, dict):
            summary = summary_result.get('summary_text', '')
        else:
            summary = str(summary_result)
    except Exception as e:
        summary = f"Error during summarization: LLM failed. {e}"

    # --- METRIC 2: ROUGE-L SCORE (GENERATIVE QUALITY) ---
    rouge_l_f1 = "N/A"
    # Use the best retrieved chunk (most relevant context) as the reference for ROUGE-L [1]
    # Use the most relevant retrieved chunk as the reference for ROUGE (first chunk)
    reference_text = ""
    if isinstance(context_chunks, list) and len(context_chunks) > 0 and isinstance(context_chunks[0], str):
        reference_text = context_chunks[0]
    elif isinstance(context_chunks, str):
        reference_text = context_chunks

    if summary and reference_text:
        try:
            rouge_metric = evaluate.load('rouge')
            rouge_results = rouge_metric.compute(
                predictions=[summary], 
                references=[reference_text],
                rouge_types=['rougeL']
            )
            # ROUGE-L F1 score is a standardized measure of overlap [1]
            rouge_l_f1 = rouge_results['rougeL'] 
        except Exception as e:
            print(f"ROUGE calculation error: {e}")
            rouge_l_f1 = "Error"
    # --- END METRIC 2 ---

    return {
        "summary": summary, 
        "source_docs": source_docs, 
        "similarity_score": similarity_score,
        "rouge_l_score": rouge_l_f1
    }

# --- Streamlit UI Components ---

def setup_onboarding_form():
    """Sets up the Streamlit form for collecting user profile data."""
    st.subheader("Personalized Daily Innovation Report Setup")
    
    topic_options = [
        "Artificial Intelligence (AI)",
        "Natural Language Processing (NLP)",
        "Computer Vision (CV)",
        "Machine Learning (ML)",
        "Robotics",
        "Sustainability",
        "Healthcare",
        "Biotech",
        "Edge Computing",
        "Quantum Computing"
    ]

    with st.form("onboarding_form"):
        email = st.text_input("Enter your email address:", placeholder="user@example.com")
        topics = st.multiselect(
            "Select your innovation interests (Max 2):",
            options=topic_options,
            default=["Artificial Intelligence (AI)", "Natural Language Processing (NLP)"],
            max_selections=2
        )
        st.caption("This system will use these topics to perform semantic search daily.")
        submitted = st.form_submit_button("Start Receiving Daily Reports")

        if submitted:
            if not email or "@" not in email:
                st.error("Please enter a valid email address.")
            elif not topics:
                st.error("Please select at least one topic.")
            else:
                if save_user_profile(email, topics):
                    st.success(f"Success! {email} is now subscribed for reports on: {', '.join(topics)}. Scroll down to test the generator.")
                else:
                    st.warning(f"Email {email} is already subscribed.")

def display_test_interface(collection: Collection, summarizer: pipeline):
    """Provides a live interface to test the RAG engine against saved profiles."""
    st.markdown("---")
    st.subheader("🧪 Test Your Personalized Recommendation Engine (Live Demo)")
    
    profiles_df = load_user_profiles()
    
    if profiles_df.empty:
        st.info("Please fill out the form above to save at least one user profile before testing.")
        return

    test_email = st.selectbox("Select a subscribed email to test the daily recommendation:", profiles_df['email'].tolist())
    
    if st.button("Generate Today's Personalized Recommendation"):
        
        selected_topics_str = profiles_df[profiles_df['email'] == test_email]['topics'].iloc[0]
        selected_topics = [t.strip() for t in selected_topics_str.split(',')]
        
        st.info(f"Running RAG pipeline for **{test_email}** on topics: {', '.join(selected_topics)}")
        
        with st.spinner("Retrieving relevant documents and generating abstractive summary..."):
            result = generate_recommendation_and_summary(collection, summarizer, selected_topics)
            
        st.success("Report Generated!")
        
        col1, col2 = st.columns(2)
        
        # METRIC 1: Cosine Similarity (Retrieval Quality)
        sim_val = result.get('similarity_score', 'N/A')
        sim_display = f"{sim_val:.4f}" if isinstance(sim_val, (int, float)) else str(sim_val)
        col1.metric(
            label="Semantic Similarity Score (0.0 to 1.0)",
            value=sim_display,
            help="Measures how closely the query matches the retrieved content (closer to 1.0 is better)."
        )

        # METRIC 2: ROUGE-L Score (Generative Quality)
        rouge_val = result.get('rouge_l_score', 'N/A')
        rouge_display = f"{rouge_val:.4f}" if isinstance(rouge_val, (int, float)) else str(rouge_val)
        col2.metric(
            label="LLM Summarization Quality (ROUGE-L F1)",
            value=rouge_display,
            help="Measures the quality of the summary (1.0 is perfect overlap with the source abstract). [1]"
        )
        
        # Display the LLM's Abstractive Summary 
        st.markdown(f"#### 📰 LLM-Generated Abstractive Summary:")
        st.markdown(result['summary'])
        
        # Display the Source Attribution (The Recommendation List)
        st.markdown("---")
        st.markdown("#### 📚 Source Articles (Semantic Recommendations)")
        
        for i, doc in enumerate(result['source_docs']):
            st.markdown(f"**{i+1}. [{doc['title']}]({doc['link']})**")
            st.caption(f"Categories: {doc['categories']}")
        
        # Collect Feedback for Evaluation Metrics (Precision@K) 
        st.markdown("---")
        st.markdown("##### Was this recommendation relevant to your interests?")
        st.feedback(
            options="thumbs", 
            key=f"feedback_{test_email}_{time.time()}", # Unique key for persistence
        )
        st.caption("This binary feedback is the 'ground truth' for calculating RAG Precision@K.")


def main():
    st.set_page_config(
        page_title="InnoDaily RAG MVP", 
        layout="wide",
    )
    st.title("InnoDaily: Personalized Innovation Recommender (RAG MVP)")
    st.caption("Leveraging NLP/LLMs for SDG 9 (Innovation) content discovery.")
    
    # 1. Data Ingestion & Indexing Check (Cached)
    with st.spinner("Fetching data and initializing vector store..."):
        data_df = fetch_arxiv_papers(max_results=200) 
        if data_df.empty:
            st.error("Failed to load data. Cannot initialize system.")
            return

        collection = get_chroma_collection(data_df)
    
    # 2. LLM Loading (Cached)
    summarizer = get_summarizer()
    if summarizer is None:
        return
        
    st.sidebar.title("System Status")
    st.sidebar.metric("Documents Indexed", collection.count())
    st.sidebar.markdown(f"Embeddings: `{EMBED_MODEL}`")
    
    # 3. User Interface
    setup_onboarding_form()
    
    # 4. Test Interface
    display_test_interface(collection, summarizer)
    
    # Final Attribution [2]
    st.sidebar.markdown("---")
    st.sidebar.markdown("_Acknowledgment: Thank you to arXiv for use of its open access interoperability._")


if __name__ == '__main__':
    if not os.path.exists(PROFILE_FILE):
        load_user_profiles().to_csv(PROFILE_FILE, index=False)
        
    main()