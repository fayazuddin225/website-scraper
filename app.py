import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time
import json
import re
import os
from datetime import datetime
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from groq import Groq

# Load environment variables
load_dotenv()

# --- Page Config ---
st.set_page_config(
    page_title="SiteScrape AI",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Black + Bluish Theme ---
st.markdown("""
    <style>
    /* Main Background with Animated Gradient */
    .stApp {
        background: linear-gradient(-45deg, #0f172a, #1e293b, #0f172a, #1e293b);
        background-size: 400% 400%;
        animation: gradient 15s ease infinite;
        color: #ffffff !important;
    }

    @keyframes gradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    /* Ensure all labels and standard text are white */
    .stText, .stMarkdown, p, span, label, .stSelectbox label, .stTextInput label, .stTextArea label, .stNumberInput label {
        color: #ffffff !important;
        font-family: 'Outfit', sans-serif;
    }

    /* Headers with Gradient Text */
    h1, h2, h3, h4, h5, h6 {
        background: linear-gradient(90deg, #60a5fa, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Outfit', sans-serif;
        font-weight: 800 !important;
        letter-spacing: -0.02em;
    }
    
    /* Sidebar Enhanced */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
    }
    
    section[data-testid="stSidebar"] .stMarkdown, 
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {
        color: #e2e8f0 !important;
    }
    
    /* Premium Glassmorphism Cards */
    div.stButton > button {
        background: linear-gradient(90deg, #2563eb, #3b82f6);
        color: white !important;
        border-radius: 12px;
        border: none;
        padding: 0.7rem 1.5rem;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
        width: 100%;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #1d4ed8, #2563eb);
        box-shadow: 0 8px 25px rgba(37, 99, 235, 0.5);
        transform: translateY(-3px) scale(1.02);
    }
    
    /* Metrics Refined */
    [data-testid="stMetricValue"] {
        color: #60a5fa !important;
        font-size: 2.5rem !important;
        font-weight: 800;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        font-size: 0.8rem;
    }
    
    /* Modern Input Styling */
    input, textarea, select {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .stTextInput input, .stTextArea textarea, .stNumberInput input {
        background-color: rgba(30, 41, 59, 0.7) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 12px !important;
        backdrop-filter: blur(5px);
        transition: border-color 0.3s ease;
    }
    
    .stTextInput input:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent;
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #94a3b8 !important;
        background-color: rgba(30, 41, 59, 0.4);
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        color: #ffffff !important;
        background-color: rgba(59, 130, 246, 0.2);
        border-bottom: 2px solid #3b82f6 !important;
    }
    
    /* Dataframe Cleanup */
    .stDataFrame, [data-testid="stTable"] {
        background-color: rgba(30, 41, 59, 0.4);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Status Boxes */
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
        background-color: rgba(30, 41, 59, 0.8) !important;
        backdrop-filter: blur(10px);
    }

    /* Custom Status Classes */
    .success-msg { color: #10b981 !important; font-weight: bold; }
    .error-msg { color: #ef4444 !important; font-weight: bold; }
    .info-msg { color: #3b82f6 !important; }
    </style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if 'scraped_data' not in st.session_state:
    st.session_state.scraped_data = []
if 'total_pages' not in st.session_state:
    st.session_state.total_pages = 0
if 'total_chars' not in st.session_state:
    st.session_state.total_chars = 0
if 'base_url' not in st.session_state:
    st.session_state.base_url = ""

# --- Helper Functions ---

def is_valid_url(url, base_domain):
    """Check if URL is same domain and not a non-HTML file."""
    parsed = urlparse(url)
    if parsed.netloc != base_domain:
        return False
    
    # Exclude common non-HTML extensions
    excluded_exts = {'.pdf', '.jpg', '.jpeg', '.png', '.gif', '.svg', '.zip', '.mp4', '.webp', '.css', '.js', '.xml'}
    path = parsed.path.lower()
    if any(path.endswith(ext) for ext in excluded_exts):
        return False
    
    return True

def clean_text(text):
    """Collapse whitespace and clean text."""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def scrape_page(url, timeout):
    """Scrape a single page and return its content."""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
    }
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        # Verify content type
        content_type = response.headers.get('Content-Type', '').lower()
        if 'text/html' not in content_type:
            return None

        soup = BeautifulSoup(response.text, 'lxml')
        
        # Remove scripts and styles
        for script in soup(["script", "style"]):
            script.decompose()

        title = soup.title.string if soup.title else "No Title"
        
        # Headings
        headings = {
            "h1": [h.get_text(strip=True) for h in soup.find_all('h1')],
            "h2": [h.get_text(strip=True) for h in soup.find_all('h2')],
            "h3": [h.get_text(strip=True) for h in soup.find_all('h3')]
        }
        
        # Tables
        tables = []
        for table in soup.find_all('table'):
            table_text = table.get_text(separator=' | ', strip=True)
            tables.append(table_text)
            
        cleaned_text = clean_text(soup.get_text())
        
        # Links for crawling
        links = []
        for a in soup.find_all('a', href=True):
            links.append(urljoin(url, a['href']))

        return {
            "url": url,
            "title": title,
            "text": cleaned_text,
            "headings": headings,
            "tables": tables,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "links": links
        }
    except Exception as e:
        return {"error": str(e), "url": url}

def crawl_website(start_url, max_pages, max_depth, timeout, delay):
    """Crawl website starting from a URL."""
    base_domain = urlparse(start_url).netloc
    to_visit = [(start_url, 0)]
    visited = set()
    results = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    count_text = st.empty()

    while to_visit and len(results) < max_pages:
        current_url, depth = to_visit.pop(0)
        
        if current_url in visited or depth > max_depth:
            continue
        
        visited.add(current_url)
        
        status_text.markdown(f"**Scraping:** `{current_url}`")
        
        page_data = None
        # Retry logic
        for attempt in range(3):
            page_data = scrape_page(current_url, timeout)
            if page_data and "error" not in page_data:
                break
            time.sleep(min(2 ** attempt, 10)) # Exponential backoff
            
        if page_data and "error" not in page_data:
            results.append(page_data)
            
            # Add new links
            for link in page_data['links']:
                normalized_link = link.split('#')[0].rstrip('/')
                if is_valid_url(normalized_link, base_domain) and normalized_link not in visited:
                    to_visit.append((normalized_link, depth + 1))
            
            # UI Updates
            progress = len(results) / max_pages
            progress_bar.progress(min(progress, 1.0))
            count_text.markdown(f"**Total Pages Scraped:** `{len(results)}`")
            
            if delay > 0:
                time.sleep(delay)
        else:
            st.error(f"Failed to scrape: {current_url} - {page_data.get('error', 'Unknown error') if page_data else 'Network error'}")

    return results

# --- AI Integration ---

class AIProvider:
    def __init__(self, provider, api_key, model_name):
        self.provider = provider
        self.api_key = api_key
        self.model_name = model_name
        
    def query(self, system_prompt, user_prompt):
        if self.provider == "Groq":
            return self._query_groq(system_prompt, user_prompt)
        elif self.provider == "Gemini":
            return self._query_gemini(system_prompt, user_prompt)
            
    def _query_groq(self, system_prompt, user_prompt):
        try:
            client = Groq(api_key=self.api_key)
            completion = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,
                max_tokens=4096,
            )
            return completion.choices[0].message.content
        except Exception as e:
            return f"Error with Groq: {str(e)}"

    def _query_gemini(self, system_prompt, user_prompt):
        try:
            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(f"{system_prompt}\n\nUser Question: {user_prompt}")
            return response.text
        except Exception as e:
            return f"Error with Gemini: {str(e)}"

# --- Retrieval Logic ---

def get_relevant_context(query, documents, max_chars=18000):
    if not documents:
        return "", []
    
    texts = [doc['text'] for doc in documents]
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(texts + [query])
    
    # Calculate similarity between query (last item) and docs
    cosine_sim = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
    
    # Get indices of documents sorted by similarity
    related_docs_indices = cosine_sim.argsort()[::-1]
    
    context = ""
    sources = []
    
    for i in related_docs_indices:
        if len(context) + len(texts[i]) > max_chars:
            # If the first best doc is too big, truncate it
            if context == "":
                context = texts[i][:max_chars]
                sources.append(documents[i]['url'])
            break
        context += f"\n--- Source: {documents[i]['url']} ---\n{texts[i]}\n"
        sources.append(documents[i]['url'])
        
    return context, sources

# --- UI Components ---

def main():
    st.title("AI WEB SCRAPER")
    st.markdown("---")

    # --- Sidebar Configuration ---
    st.sidebar.title("Configuration")
    
    provider = st.sidebar.selectbox("LLM Provider", ["Groq", "Gemini"])
    
    if provider == "Groq":
        model_name = st.sidebar.text_input("Groq Model", value="llama-3.3-70b-versatile")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            api_key = st.sidebar.text_input("Enter Groq API Key", type="password")
    else:
        model_name = st.sidebar.text_input("Gemini Model", value="gemini-2.5-flash")
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            api_key = st.sidebar.text_input("Enter Gemini API Key", type="password")

    st.sidebar.subheader("Scraper Settings")
    max_pages = st.sidebar.number_input("Max Pages", min_value=1, max_value=500, value=30)
    max_depth = st.sidebar.number_input("Max Depth", min_value=0, max_value=10, value=2)
    timeout = st.sidebar.number_input("Timeout (sec)", min_value=1, max_value=60, value=20)
    delay = st.sidebar.number_input("Crawl Delay (sec)", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

    # --- Scraper Action ---
    col1, col2 = st.columns([3, 1])
    with col1:
        target_url = st.text_input("Enter Website URL (e.g., https://example.com)", placeholder="https://")
    with col2:
        st.write("##")
        scrape_btn = st.button("🚀 Start Scraping", use_container_width=True)

    if scrape_btn:
        if not target_url.startswith("http"):
            st.error("Please enter a valid URL including http:// or https://")
        else:
            with st.status("🔍 Crawling and Scraping...", expanded=True) as status:
                results = crawl_website(target_url, max_pages, max_depth, timeout, delay)
                st.session_state.scraped_data = results
                st.session_state.total_pages = len(results)
                st.session_state.total_chars = sum(len(d.get('text', '')) for d in results)
                status.update(label="✅ Scraping Complete!", state="complete", expanded=False)
            st.rerun()

    # --- Stats ---
    if st.session_state.scraped_data:
        s1, s2, s3 = st.columns(3)
        s1.metric("Pages Scraped", st.session_state.total_pages)
        s2.metric("Total Characters", f"{st.session_state.total_chars:,}")
        s3.metric("Status", "Ready for AI Analysis")

        # --- Tabs ---
        tab1, tab2, tab3 = st.tabs(["💬 Q&A Mode", "📊 Structured Extraction", "💾 Download & Raw Data"])

        ai = AIProvider(provider, api_key, model_name)

        # --- Tab 1: Q&A ---
        with tab1:
            st.subheader("Ask questions about the scraped content")
            user_query = st.text_input("Enter your question:", placeholder="e.g., What are the operating hours?")
            q_btn = st.button("🔍 Get Answer")

            if q_btn:
                if not api_key:
                    st.error("API Key missing. Please provide it in the sidebar or .env file.")
                else:
                    with st.spinner("🤖 Thinking..."):
                        context, sources = get_relevant_context(user_query, st.session_state.scraped_data)
                        
                        system_prompt = "You are a factual assistant. Answer ONLY from the provided website context. If the answer is not in the context, respond exactly: 'Not found in scraped pages.' Do not invent details."
                        user_prompt = f"Context:\n{context}\n\nQuestion: {user_query}"
                        
                        answer = ai.query(system_prompt, user_prompt)
                        
                        st.markdown(f"### Answer:\n{answer}")
                        if "Not found in scraped pages" not in answer:
                            with st.expander("Sources used"):
                                for src in sources:
                                    st.write(src)

        # --- Tab 2: Extraction ---
        with tab2:
            st.subheader("Extract structured data into a table")
            extract_instruction = st.text_area("Extraction Instruction:", 
                                             placeholder="e.g., Extract doctors: name, specialization, fee, qualification, address, timing, phone")
            max_rows = st.number_input("Max Rows to display", min_value=1, max_value=10000, value=5000)
            e_btn = st.button("🧬 Extract Data")

            if e_btn:
                if not api_key:
                    st.error("API Key missing.")
                else:
                    with st.spinner("🧠 Processing extraction..."):
                        # For extraction, we might need to process in batches if the data is large
                        # For now, we'll take top context but try to be efficient
                        all_extracted = []
                        
                        # We process page by page or in small chunks of pages to avoid token limits
                        # To keep it simple and effective, let's group pages
                        batch_size = 5 # pages per batch
                        pages = st.session_state.scraped_data
                        
                        p_bar = st.progress(0)
                        for i in range(0, len(pages), batch_size):
                            batch = pages[i:i+batch_size]
                            batch_context = "\n".join([f"Page: {p['url']}\nContent: {p['text']}" for p in batch])
                            
                            system_prompt = "Extract information from the provided website context. Output ONLY valid JSON (no markdown, no commentary). Return a JSON array of objects. Keys must exactly match the requested fields. Use empty string if unknown. Do not hallucinate."
                            user_prompt = f"Instruction: {extract_instruction}\nContext:\n{batch_context}"
                            
                            raw_json = ai.query(system_prompt, user_prompt)
                            
                            # Clean JSON (remove markdown blocks if LLM included them)
                            clean_json_str = re.sub(r'```json\n?|\n?```', '', raw_json).strip()
                            
                            try:
                                data = json.loads(clean_json_str)
                                if isinstance(data, list):
                                    all_extracted.extend(data)
                                elif isinstance(data, dict):
                                    all_extracted.append(data)
                            except:
                                # Try to fix minor issues like trailing commas if possible, 
                                # but usually simple regex cleanup is enough
                                st.warning(f"Skipping a batch due to invalid JSON format from LLM.")
                            
                            p_bar.progress((i + batch_size) / len(pages) if (i + batch_size) < len(pages) else 1.0)

                        if all_extracted:
                            df = pd.DataFrame(all_extracted)
                            df = df.drop_duplicates().head(max_rows)
                            st.session_state.extracted_df = df
                            
                            st.success(f"Extracted {len(df)} unique rows!")
                            st.dataframe(df, use_container_width=True)
                        else:
                            st.error("No data could be extracted. Try refining your instruction.")

        # --- Tab 3: Downloads ---
        with tab3:
            st.subheader("Download Extracted Data")
            if 'extracted_df' in st.session_state:
                csv_filename = st.text_input("CSV Filename", value="extracted.csv")
                csv_data = st.session_state.extracted_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Extracted CSV",
                    data=csv_data,
                    file_name=csv_filename,
                    mime='text/csv',
                )
            else:
                st.info("No extracted data yet. Go to 'Structured Extraction' tab first.")

            st.write("---")
            st.subheader("Raw Scraped Pages")
            raw_pages_df = pd.DataFrame([
                {"URL": p['url'], "Title": p['title'], "Content Length": len(p['text']), "Timestamp": p['timestamp']}
                for p in st.session_state.scraped_data
            ])
            st.dataframe(raw_pages_df, use_container_width=True)
            
            raw_csv = raw_pages_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Raw Pages CSV",
                data=raw_csv,
                file_name="raw_scraped_pages.csv",
                mime='text/csv',
            )

    else:
        st.info("👋 Welcome! Enter a URL and click 'Start Scraping' to begin.")

if __name__ == "__main__":
    main()
