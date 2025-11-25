import pandas as pd
import smtplib
import ssl
import schedule
import time
import os
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from transformers import pipeline
from chromadb.api.models.Collection import Collection
from typing import List
from data_scrapper import fetch_arxiv_papers
from vector_service import load_or_create_vector_store
from app import get_summarizer, load_user_profiles, generate_recommendation_and_summary # Reuse core functions

# --- Configuration ---
SENDER_EMAIL = "YOUR_SENDER_EMAIL@gmail.com"  # MUST be a Gmail or SMTP-enabled address
SENDER_PASSWORD = "YOUR_APP_PASSWORD"         # Use an App Password for security, not your main password
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587 # For starttls 

def send_email(receiver_email: str, subject: str, body_html: str):
    """Sends the HTML-formatted recommendation email securely."""
    
    message = MIMEMultipart("alternative")
    message["Subject"] = subject
    message["From"] = SENDER_EMAIL
    message["To"] = receiver_email
    
    # Attach HTML content 
    part_html = MIMEText(body_html, "html")
    message.attach(part_html)

    context = ssl.create_default_context()
    
    try:
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
            server.starttls(context=context) # Secure the connection 
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, receiver_email, message.as_string())
        print(f"EMAIL SENT successfully to {receiver_email}")
        return True
    except Exception as e:
        print(f"EMAIL FAILED for {receiver_email}. Error: {e}")
        print("ACTION: Check SENDER_EMAIL/PASSWORD/SMTP settings.")
        return False

def generate_html_report(email: str, topics: List[str], summary: str, sources: List[dict]) -> str:
    """Formats the RAG output into a readable HTML email body."""
    
    source_list_html = ""
    for i, doc in enumerate(sources):
        source_list_html += f"""
        <li>
            <strong><a href="{doc['link']}" style="color: #007bff;">{doc['title']}</a></strong> 
            <br><small>Categories: {doc['categories']}</small>
        </li>
        """
    
    return f"""
    <html>
        <body style="font-family: Arial, sans-serif; color: #333;">
            <h3 style="color: #4CAF50;">Good Morning! Your Personalized Innovation Report is Here.</h3>
            <p>Based on your interests in: <strong>{', '.join(topics)}</strong></p>
            
            <h4 style="border-bottom: 2px solid #ddd; padding-bottom: 5px;">LLM Abstractive Summary:</h4>
            <p style="background-color: #f7f7f7; padding: 15px; border-radius: 5px;">{summary}</p>
            
            <h4 style="border-bottom: 2px solid #ddd; padding-bottom: 5px;">Source Articles (The Recommendation):</h4>
            <ul style="list-style-type: none; padding-left: 0;">
                {source_list_html}
            </ul>
            <p style="font-size: 10px; color: #999;">Acknowledgment: Thank you to arXiv for use of its open access interoperability.</p>
        </body>
    </html>
    """

def daily_report_job():
    """The main job function executed daily by the scheduler."""
    print(f"\n--- DAILY REPORT JOB STARTED: {time.ctime()} ---")
    
    # 1. Load Data/Initialize RAG Components
    data_df = fetch_arxiv_papers(max_results=50) 
    if data_df.empty:
        print("FATAL: Cannot fetch fresh data. Job failed.")
        return
        
    collection = load_or_create_vector_store(data_df)
    summarizer = get_summarizer() # Uses the cached BART model
    
    # 2. Load User Profiles
    profiles_df = load_user_profiles()
    if profiles_df.empty:
        print("No users subscribed. Job ended.")
        return

    # 3. Process each user
    for index, row in profiles_df.iterrows():
        email = row['email']
        topics = [t.strip() for t in row['topics'].split(',')]
        
        print(f"Processing report for: {email} on {topics}")
        
        # Execute RAG Pipeline (Semantic Search + Summarization)
        result = generate_recommendation_and_summary(collection, summarizer, topics)
        
        # Format and Send Email
        html_body = generate_html_report(email, topics, result['summary'], result['source_docs'])
        subject = f"InnoDaily Report: {', '.join(topics[:2])} Innovation"
        send_email(email, subject, html_body)
    
    print(f"--- DAILY REPORT JOB FINISHED ---")


def start_scheduler():
    """Initializes and runs the scheduling loop."""
    # Schedule the job to run every day at 8:00 AM 
    schedule.every().day.at("08:00").do(daily_report_job)
    print("Scheduler initialized. Waiting for 08:00 AM to run...")
    
    # Run the job immediately once for testing purposes
    daily_report_job()

    # Main loop to keep the scheduler running in the background 
    while True:
        schedule.run_pending()
        time.sleep(1)

if __name__ == '__main__':
    # WARNING: Replace placeholder email and password with your actual credentials
    # For Gmail: You MUST use a generated App Password for security, not your regular password.
    if SENDER_PASSWORD == "YOUR_APP_PASSWORD":
        print("WARNING: Please update SENDER_EMAIL and SENDER_PASSWORD in daily_runner.py before scheduling!")
    
    # Ensure all components are loaded before starting the loop
    get_summarizer() 
    
    start_scheduler()