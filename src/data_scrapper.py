import feedparser
import pandas as pd
import urllib.request
from typing import List

# --- Configuration ---
# API endpoint for the ArXiv search service
BASE_URL = 'http://export.arxiv.org/api/query?'
# Search query for AI, NLP, and innovation papers
# This query searches for recent papers in Computer Science categories:
# cs.CL (Computation and Language), cs.AI (Artificial Intelligence), cs.LG (Machine Learning), cs.CV (Computer Vision)
SEARCH_QUERY = 'cat:cs.CL+OR+cat:cs.AI+OR+cat:cs.LG+OR+cat:cs.CV'
MAX_RESULTS = 100 

def fetch_arxiv_papers(query: str = SEARCH_QUERY, max_results: int = MAX_RESULTS) -> pd.DataFrame:
    """
    Fetches documents from the ArXiv API, parses the Atom XML, and returns a clean DataFrame.
    Includes initial NLP steps: Lowercasing and newline removal for text normalization.
    """
    
    url = f"{BASE_URL}search_query={query}&max_results={max_results}&sortBy=submittedDate&sortOrder=descending"
    
    print(f"-> Fetching {max_results} papers from ArXiv for query: '{query}'...")
    
    try:
        # Use urllib to make the HTTP request [2]
        response = urllib.request.urlopen(url).read()
        # Use feedparser to parse the Atom XML response 
        feed = feedparser.parse(response)
    except Exception as e:
        print(f"Error fetching data from ArXiv: {e}")
        return pd.DataFrame()

    # FIX: Initialize the list correctly to store paper dictionaries
    paper_data: List[dict] = []
    
    for entry in feed.entries:
        abstract_text = entry.get('summary', 'No abstract available')
        title = entry.get('title', 'No Title')
        
        # Extract main link/URL
        link = ""
        for item in entry.links:
            if item.get('rel') == 'alternate':
                link = item.href
                break

        categories = [tag.get('term', '') for tag in entry.tags]
        
        paper_data.append({
            'id': entry.id.split('/')[-1],
            'title': title,
            'abstract': abstract_text,
            'link': link,
            'categories': ', '.join(categories)
        })
    
    df = pd.DataFrame(paper_data)
    
    # NLP Preprocessing (Text Standardization)
    # Lowercasing and replacing newlines for consistent vector creation [5]
    df['abstract'] = df['abstract'].str.lower().str.replace('\n', ' ', regex=False)
    df['title'] = df['title'].str.lower()
    
    print(f"-> Successfully fetched and preprocessed {len(df)} documents.")
    return df

if __name__ == '__main__':
    data_df = fetch_arxiv_papers()
    data_df.to_csv("arxiv_papers.csv",index=False)
    if not data_df.empty:
        print("\n--- Sample Preprocessed Abstract ---")
        # Print the first abstract after cleaning
        print(data_df['abstract'].iloc[0])