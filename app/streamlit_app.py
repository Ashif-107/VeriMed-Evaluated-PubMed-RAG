import os
import sys
import json
import logging
import warnings

import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("transformers").setLevel(logging.ERROR)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="MedRAG - Type 2 Diabetes Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ===== BASE STYLES ===== */
    * {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }

    /* ===== HEADER ===== */
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(15, 23, 42, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .main-header p {
        color: rgba(255, 255, 255, 0.75);
        font-size: 0.95rem;
        margin: 0.5rem 0 0 0;
        font-weight: 400;
    }

    /* ===== CHAT MESSAGES ===== */
    .chat-container {
        background: white;
        border-radius: 18px;
        padding: 2rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        min-height: 450px;
        margin-bottom: 1.5rem;
        border: 1px solid #f0f4f8;
    }

    .message-wrapper {
        margin: 1.2rem 0;
        animation: fadeIn 0.3s ease-in;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .user-msg {
        background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
        border-radius: 18px 18px 4px 18px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #93c5fd;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.08);
    }
    
    .user-msg-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #1e40af;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    
    .user-msg p {
        margin: 0;
        color: #1e293b;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    .assistant-msg {
        background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%);
        border-radius: 18px 18px 18px 4px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #86efac;
        box-shadow: 0 2px 8px rgba(34, 197, 94, 0.08);
    }
    
    .assistant-msg-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #15803d;
        margin-bottom: 0.4rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
    }
    
    .assistant-msg p {
        margin: 0;
        color: #1e293b;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    /* ===== SOURCE CHIPS ===== */
    .source-chip {
        display: inline-block;
        background: linear-gradient(135deg, #f0f4f8 0%, #e8eef5 100%);
        color: #334155;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 8px;
        margin: 0.2rem 0.3rem 0.2rem 0;
        border: 1px solid #d1d5db;
        transition: all 0.2s ease;
        cursor: default;
    }
    
    .source-chip:hover {
        background: linear-gradient(135deg, #e8eef5 0%, #dfe6f0 100%);
        border-color: #9ca3af;
        transform: translateY(-1px);
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }

    .sources-container {
        margin-top: 1rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
    
    .sources-label {
        font-size: 0.7rem;
        font-weight: 700;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
    }

    /* ===== INPUT AREA ===== */
    .input-area {
        background: white;
        border-radius: 18px;
        padding: 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
        border: 1px solid #f0f4f8;
    }
    
    .stTextInput > div > div {
        border-radius: 14px !important;
        border: 2px solid #e2e8f0 !important;
        padding: 0.6rem 1rem !important;
        transition: all 0.3s ease !important;
        background: white !important;
        font-size: 0.95rem !important;
    }
    
    .stTextInput > div > div:focus-within {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.12) !important;
    }

    /* ===== SIDEBAR ===== */
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1a2f4a 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    div[data-testid="stSidebar"] .sidebar-content {
        color: #e2e8f0;
    }

    .sidebar-title {
        color: white !important;
        font-weight: 700 !important;
        letter-spacing: 0.5px !important;
    }

    .sidebar-text {
        color: #cbd5e1 !important;
    }

    /* ===== BUTTONS ===== */
    .stButton > button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.2) !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35) !important;
    }
    
    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* ===== SPINNERS & ALERTS ===== */
    .stSpinner > div {
        border-color: #3b82f6 !important;
    }

    .stAlert {
        border-radius: 14px !important;
        border-left: 4px solid !important;
        padding: 1rem 1.2rem !important;
    }

    /* ===== WELCOME MESSAGE ===== */
    .welcome-text {
        text-align: center;
        padding: 4rem 2rem;
        color: #64748b;
    }
    
    .welcome-text .emoji {
        font-size: 4rem;
        margin-bottom: 1rem;
    }
    
    .welcome-text h3 {
        font-size: 1.5rem;
        font-weight: 600;
        color: #1e293b;
        margin: 0 0 0.5rem 0;
    }
    
    .welcome-text p {
        font-size: 0.95rem;
        color: #64748b;
        margin: 0;
        line-height: 1.6;
    }

    /* ===== SOURCE TEXT DISPLAY ===== */
    .source-text-box {
        background: #f8fafc !important;
        padding: 1rem !important;
        border-radius: 12px !important;
        border: 1px solid #e2e8f0 !important;
        font-size: 0.85rem !important;
        color: #475569 !important;
        max-height: 250px !important;
        overflow-y: auto !important;
        line-height: 1.6 !important;
    }

    /* ===== DARK MODE ===== */
    @media (prefers-color-scheme: dark) {
        .stApp {
            background: #0f172a;
        }
        
        .chat-container {
            background: #1e293b;
            border-color: #334155;
        }
        
        .input-area {
            background: #1e293b;
            border-color: #334155;
        }
        
        .user-msg {
            background: linear-gradient(135deg, #1e3a8a 0%, #1e40af 100%);
            border-color: #1e40af;
        }
        
        .user-msg p {
            color: #e0e7ff;
        }
        
        .assistant-msg {
            background: linear-gradient(135deg, #14532d 0%, #166534 100%);
            border-color: #15803d;
        }
        
        .assistant-msg p {
            color: #dcfce7;
        }
        
        .stTextInput > div > div {
            border-color: #475569 !important;
            background: #0f172a !important;
            color: #e2e8f0 !important;
        }
        
        .stTextInput > div > div input {
            color: #e2e8f0 !important;
        }
        
        .welcome-text h3 {
            color: #e2e8f0;
        }
        
        .source-text-box {
            background: #0f172a !important;
            border-color: #475569 !important;
            color: #cbd5e1 !important;
        }
    }

    /* ===== RESPONSIVE DESIGN ===== */
    @media (max-width: 768px) {
        .main-header {
            padding: 1.5rem;
        }
        
        .main-header h1 {
            font-size: 1.5rem;
        }
        
        .chat-container {
            padding: 1.5rem;
        }
        
        .user-msg, .assistant-msg {
            padding: 1rem;
        }
    }

    /* ===== UTILITY CLASSES ===== */
    .st-emotion-cache-1y4p8pa { padding: 2rem 1rem; }
    .st-emotion-cache-zt5igj { gap: 0; }
    .st-emotion-cache-1v0mbdj { width: 100%; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE MANAGEMENT
# ============================================================================
def init_session_state():
    """Initialize Streamlit session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag" not in st.session_state:
        st.session_state.rag = None
    if "show_sources" not in st.session_state:
        st.session_state.show_sources = {}


# ============================================================================
# RAG PIPELINE LOADER
# ============================================================================
def load_rag_pipeline():
    """Load the RAG pipeline, handling any errors gracefully."""
    if st.session_state.rag is None:
        with st.spinner("⏳ Loading RAG pipeline..."):
            from rag_pipeline import RAGPipeline
            try:
                st.session_state.rag = RAGPipeline()
            except Exception as e:
                st.error(f"❌ Failed to load pipeline: {e}")
                return False
    return True




# ============================================================================
# SIDEBAR CONTENT
# ============================================================================
def render_sidebar():
    """Render the sidebar with app information and controls."""
    with st.sidebar:
        # Header Section
        st.markdown("""
        <div style="text-align: center; padding: 1.5rem 0 2rem 0; border-bottom: 1px solid rgba(255,255,255,0.1);">
            <div style="font-size: 3.5rem; margin-bottom: 0.7rem;">🏥</div>
            <h2 style="color: white; font-weight: 700; margin: 0 0 0.2rem 0; font-size: 1.5rem;">MedRAG</h2>
            <p style="color: #94a3b8; font-size: 0.8rem; margin: 0; font-weight: 400;">Type 2 Diabetes Assistant</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # About Section
        st.markdown("""
        <div>
            <p style="color: #cbd5e1; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 0.6rem 0;">About</p>
            <p style="color: #94a3b8; font-size: 0.8rem; line-height: 1.6; margin: 0;">
                Retrieval-Augmented Generation system providing evidence-based answers about Type 2 Diabetes using medical literature.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Sources Section
        st.markdown("""
        <div>
            <p style="color: #cbd5e1; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 0.6rem 0;">Sources</p>
            <div style="color: #94a3b8; font-size: 0.8rem; line-height: 1.7;">
                <p style="margin: 0.3rem 0;">📄 Advances in T2DM Targets</p>
                <p style="margin: 0.3rem 0;">💊 Role of Insulin Therapy</p>
                <p style="margin: 0.3rem 0;">🔬 Medical Literature DB</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Stats Section
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div style="background: rgba(59,130,246,0.1); border: 1px solid rgba(59,130,246,0.3); border-radius: 10px; padding: 0.8rem; text-align: center;">
                <p style="color: #94a3b8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 0.3rem 0;">Messages</p>
                <p style="color: #3b82f6; font-size: 1.5rem; font-weight: 700; margin: 0;">{len(st.session_state.messages)}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div style="background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.3); border-radius: 10px; padding: 0.8rem; text-align: center;">
                <p style="color: #94a3b8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; margin: 0 0 0.3rem 0;">Model</p>
                <p style="color: #22c55e; font-size: 1rem; font-weight: 700; margin: 0;">llama 70b</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Actions
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑 Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        
        with col2:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()

        st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid rgba(255,255,255,0.1);'>", unsafe_allow_html=True)

        # Footer
        st.markdown("""
        <div style="text-align: center; padding-top: 1rem; color: #64748b; font-size: 0.75rem;">
            <p style="margin: 0;">Built with Streamlit & LLM</p>
        </div>
        """, unsafe_allow_html=True)




# ============================================================================
# CHAT DISPLAY
# ============================================================================
def render_chat():
    """Render the chat message history."""

    if not st.session_state.messages:
        # Welcome state
        st.markdown("""
        <div class="welcome-text">
            <div class="emoji">🩺</div>
            <h3>Ask me anything about Type 2 Diabetes</h3>
            <p>Get evidence-based answers about treatments, medications, prevention, complications, and management strategies.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Display messages
        for idx, msg in enumerate(st.session_state.messages):
            if msg["role"] == "user":
                st.markdown(f"""
                <div class="message-wrapper">
                    <div class="user-msg">
                        <div class="user-msg-label">👤 You</div>
                        <p>{msg["content"]}</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Assistant message
                answer = msg["content"]
                citations = msg.get("citations", [])
                chunks = msg.get("chunks", [])

                st.markdown(f"""
                <div class="message-wrapper">
                    <div class="assistant-msg">
                        <div class="assistant-msg-label">🤖 MedRAG Assistant</div>
                        <p>{answer}</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Sources section (always show if chunks exist)
                if chunks:
                    source_labels = [f"Source {i+1}" for i in range(len(chunks))]
                    
                    chips_html = " ".join(
                        f'<span class="source-chip">{l}</span>'
                        for l in source_labels
                    )
                    st.markdown(f"""
                    <div class="sources-container">
                        <div class="sources-label">📚 Sources Used</div>
                        <div>{chips_html}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button(
                        "📖 View Source Details",
                        key=f"btn_{idx}",
                        help="Expand to see detailed source text"
                    ):
                        st.session_state.show_sources[idx] = not st.session_state.show_sources.get(idx, False)

                    if st.session_state.show_sources.get(idx, False):
                        for ci, ch in enumerate(chunks):
                            relevance_score = ch['score']
                            src_name = ch['source']
                            
                            with st.expander(
                                f"📄 {src_name}",
                                expanded=(ci == 0)
                            ):
                                st.markdown(f"""
                                <div class="source-text-box">
                                    {ch['text'][:600]}
                                    {"<br><br><em>... (truncated)</em>" if len(ch['text']) > 600 else ""}
                                </div>
                                """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)




# ============================================================================
# INPUT HANDLER
# ============================================================================
def render_input():    
    col1, col2 = st.columns([6, 1], gap="small")
    
    with col1:
        query = st.chat_input(
            "🔍 Ask about Type 2 Diabetes...",
            key="chat_input"
        )
    
    with col2:
        send_clicked = st.button(
            "Send",
            use_container_width=True,
            key="send_btn"
        )
    
    st.markdown('</div>', unsafe_allow_html=True)

    # Process input
    if query or send_clicked:
        if not query and send_clicked:
            return

        user_msg = query.strip() if query else ""
        if not user_msg:
            return

        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": user_msg})

        # Load RAG pipeline
        if not load_rag_pipeline():
            st.session_state.messages.pop()
            return

        # Get AI response
        with st.spinner("🔍 Searching medical literature..."):
            try:
                result = st.session_state.rag.query(user_msg)
                answer = result["answer"]
                citations = result.get("citations", [])
                chunks = result.get("chunks_used", [])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "chunks": chunks,
                })
            except Exception as e:
                st.error(f"❌ Error processing query: {str(e)}")
                st.session_state.messages.pop()
                return

        st.rerun()




# ============================================================================
# MAIN APP
# ============================================================================
def main():
    """Main application entry point."""
    # Initialize state
    init_session_state()
    
    # Render sidebar
    render_sidebar()

    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 VeriMed Assistant</h1>
        <p>Evidence-based answers from medical literature on Type 2 Diabetes</p>
    </div>
    """, unsafe_allow_html=True)

    # Main content
    render_chat()
    render_input()


if __name__ == "__main__":
    main()
