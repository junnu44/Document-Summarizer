"""
Smart Document Summarizer
A Streamlit application for extracting and summarizing text from PDF documents.
Uses sumy library with LexRank algorithm for lightweight, extractive summarization.
"""

import streamlit as st
import nltk
from io import BytesIO

# Ensure NLTK data is available (required for sumy)
@st.cache_resource
def download_nltk_data():
    """Download required NLTK data for sumy tokenization."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)

# Download NLTK data on app startup
download_nltk_data()

# Import remaining dependencies after NLTK setup
from PyPDF2 import PdfReader
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words


# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Smart Document Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# Custom CSS Styling
# =============================================================================
st.markdown("""
<style>
    /* Main container styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 1.1rem;
    }
    
    /* Summary container */
    .summary-container {
        background: linear-gradient(145deg, #f8f9fa 0%, #e9ecef 100%);
        border-left: 4px solid #667eea;
        padding: 1.5rem;
        border-radius: 0 10px 10px 0;
        margin: 1rem 0;
    }
    
    /* Ad space styling */
    .ad-space {
        background: linear-gradient(145deg, #2d3436 0%, #636e72 100%);
        border: 2px dashed #fdcb6e;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        min-height: 250px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    
    .ad-space-label {
        color: #fdcb6e;
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .ad-space-instructions {
        color: #b2bec3;
        font-size: 0.85rem;
    }
    
    /* Stats cards */
    .stat-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    
    .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    
    .stat-label {
        color: #636e72;
        font-size: 0.9rem;
    }
    
    /* Upload section */
    .upload-section {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
    }
    
    /* Bullet points styling */
    .bullet-point {
        background: white;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        border-left: 3px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Helper Functions
# =============================================================================

def extract_text_from_pdf(pdf_file: BytesIO) -> str:
    """
    Extract text content from an uploaded PDF file.
    
    Args:
        pdf_file: BytesIO object containing the PDF data
        
    Returns:
        Extracted text as a string
        
    Raises:
        ValueError: If the PDF is empty or cannot be read
    """
    try:
        reader = PdfReader(pdf_file)
        
        if len(reader.pages) == 0:
            raise ValueError("The PDF file contains no pages.")
        
        text_content = []
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
            except Exception as e:
                st.warning(f"⚠️ Could not extract text from page {page_num + 1}: {str(e)}")
                continue
        
        full_text = "\n".join(text_content)
        
        if not full_text.strip():
            raise ValueError(
                "No readable text found in the PDF. "
                "The file may be image-based or scanned."
            )
        
        return full_text
        
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Error reading PDF file: {str(e)}")


def summarize_text(text: str, num_sentences: int = 5, language: str = "english") -> list:
    """
    Generate a summary of the input text using LexRank algorithm.
    
    Args:
        text: The text to summarize
        num_sentences: Number of sentences to include in the summary
        language: Language of the text (default: english)
        
    Returns:
        List of summary sentences as bullet points
    """
    try:
        # Clean the text - remove excessive whitespace
        cleaned_text = " ".join(text.split())
        
        if len(cleaned_text) < 100:
            return ["The document is too short to summarize effectively."]
        
        # Parse the text
        parser = PlaintextParser.from_string(cleaned_text, Tokenizer(language))
        
        # Initialize the summarizer with stemmer and stop words
        stemmer = Stemmer(language)
        summarizer = LexRankSummarizer(stemmer)
        summarizer.stop_words = get_stop_words(language)
        
        # Generate summary
        summary_sentences = summarizer(parser.document, num_sentences)
        
        # Convert to list of strings
        bullet_points = [str(sentence) for sentence in summary_sentences]
        
        if not bullet_points:
            return ["Could not generate summary. The text may not contain enough content."]
        
        return bullet_points
        
    except Exception as e:
        raise ValueError(f"Error during summarization: {str(e)}")


# =============================================================================
# Sidebar - Ad Space & Settings
# =============================================================================

with st.sidebar:
    st.markdown("### ⚙️ Settings")
    
    num_sentences = st.slider(
        "Summary Length (sentences)",
        min_value=3,
        max_value=15,
        value=5,
        help="Number of key sentences to include in the summary"
    )
    
    st.markdown("---")
    
    # AD SPACE CONTAINER
    st.markdown("""
    <div class="ad-space">
        <div class="ad-space-label">📢 AD SPACE</div>
        <div class="ad-space-instructions">
            Replace this div with your<br>
            Google AdSense / AdMob script
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Instructions for adding ads (hidden in expander)
    with st.expander("📋 How to Add Your Ad"):
        st.markdown("""
        **To add your Google AdSense script:**
        
        1. Replace the `ad-space` div above with your AdSense code
        2. Or use `st.components.v1.html()` to embed your ad script:
        
        ```python
        import streamlit.components.v1 as components
        
        components.html('''
            <!-- Your AdSense code here -->
            <script async src="..."></script>
            <ins class="adsbygoogle"...></ins>
        ''', height=250)
        ```
        """)
    
    st.markdown("---")
    
    st.markdown("""
    <div style="text-align: center; color: #636e72; font-size: 0.8rem;">
        <p>Built with ❤️ using Streamlit</p>
        <p>Powered by sumy LexRank</p>
    </div>
    """, unsafe_allow_html=True)


# =============================================================================
# Main Content Area
# =============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>📄 Smart Document Summarizer</h1>
    <p>Upload a PDF and get an AI-powered summary in seconds</p>
</div>
""", unsafe_allow_html=True)

# File uploader section
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
st.markdown("### 📤 Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Upload a PDF document to extract and summarize its content"
)
st.markdown('</div>', unsafe_allow_html=True)

# Process uploaded file
if uploaded_file is not None:
    # Display file info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">File Name</div>
            <div style="font-weight: 600; color: #2d3436; word-break: break-all;">
                {uploaded_file.name}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        file_size_kb = uploaded_file.size / 1024
        size_display = f"{file_size_kb:.1f} KB" if file_size_kb < 1024 else f"{file_size_kb/1024:.2f} MB"
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">File Size</div>
            <div class="stat-number">{size_display}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">Status</div>
            <div style="color: #00b894; font-weight: 600;">✅ Ready</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Process button
    if st.button("🚀 Generate Summary", type="primary", use_container_width=True):
        
        try:
            # Step 1: Extract text
            with st.spinner("📖 Extracting text from PDF..."):
                extracted_text = extract_text_from_pdf(uploaded_file)
            
            # Show extraction success
            word_count = len(extracted_text.split())
            char_count = len(extracted_text)
            
            st.success(f"✅ Successfully extracted {word_count:,} words ({char_count:,} characters)")
            
            # Step 2: Generate summary
            with st.spinner("🧠 Generating summary..."):
                summary_bullets = summarize_text(extracted_text, num_sentences=num_sentences)
            
            # Display summary
            st.markdown("### 📝 Document Summary")
            st.markdown('<div class="summary-container">', unsafe_allow_html=True)
            
            for i, bullet in enumerate(summary_bullets, 1):
                st.markdown(f"""
                <div class="bullet-point">
                    <strong>•</strong> {bullet}
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Copy-friendly text version
            with st.expander("📋 Copy Summary as Text"):
                summary_text = "\n".join([f"• {bullet}" for bullet in summary_bullets])
                st.text_area(
                    "Summary (select all and copy):",
                    value=summary_text,
                    height=200,
                    label_visibility="collapsed"
                )
            
            # Optional: Show extracted text
            with st.expander("📄 View Full Extracted Text"):
                st.text_area(
                    "Extracted text:",
                    value=extracted_text,
                    height=300,
                    label_visibility="collapsed"
                )
                
        except ValueError as e:
            st.error(f"❌ {str(e)}")
            
        except Exception as e:
            st.error(f"❌ An unexpected error occurred: {str(e)}")
            st.info("💡 Please try uploading a different PDF file.")

else:
    # Empty state
    st.info("👆 Upload a PDF file to get started!")
    
    # Feature highlights
    st.markdown("### ✨ Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **📤 Easy Upload**
        
        Simply drag and drop or browse to upload your PDF document.
        """)
    
    with col2:
        st.markdown("""
        **🧠 Smart Summarization**
        
        Uses LexRank algorithm to extract the most important sentences.
        """)
    
    with col3:
        st.markdown("""
        **⚡ Lightning Fast**
        
        Get your summary in seconds, not minutes.
        """)


# =============================================================================
# Footer Ad Space (Alternative placement)
# =============================================================================

st.markdown("---")

# Another ad placement option in the main content area
st.markdown("""
<div class="ad-space" style="margin-top: 2rem;">
    <div class="ad-space-label">📢 AD SPACE (Footer)</div>
    <div class="ad-space-instructions">
        Alternative ad placement area<br>
        Replace with your AdSense / AdMob script
    </div>
</div>
""", unsafe_allow_html=True)
