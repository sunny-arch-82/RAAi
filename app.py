"""
Streamlit UI for the RAAi: Agentic Research Assistant
"""

import streamlit as st
import os
from agent import ResearchAssistant, ResearchState
from datetime import datetime
import json
from dotenv import load_dotenv
import traceback
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAAi: Agentic Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .stage-header {
        font-size: 1.3rem;
        font-weight: bold;
        color: #2ca02c;
        margin-top: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .result-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .progress-message {
        background: rgba(15, 23, 42, 0.85); /* dark slate */
        color: #e5e7eb !important;          /* light text */
        padding: 10px 12px;
        margin: 8px 0;
        border-radius: 10px;
        border-left: 4px solid #22c55e;
        font-size: 14px;
        line-height: 1.4;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "assistant" not in st.session_state:
    try:
        st.session_state.assistant = ResearchAssistant()
    except ValueError as e:
        st.error(f"Error initializing assistant: {e}")
        st.info("Please set the GROQ_API_KEY environment variable.")
        st.stop()

if "current_research_state" not in st.session_state:
    st.session_state.current_research_state = None

if "research_history" not in st.session_state:
    st.session_state.research_history = []

# Sidebar
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    st.markdown("### About")
    st.markdown("""
    **RAAi** is a fully autonomous research tool that:
    - Plans research strategies
    - Executes targeted searches
    - Analyzes findings
    - Verifies facts
    - Generates comprehensive reports
      """)
    
    st.markdown("---")
    
    st.markdown("### History")
    if st.session_state.research_history:
        selected_idx = st.selectbox(
            "Previous Searches:",
            range(len(st.session_state.research_history)),
            format_func=lambda i: f"{i+1}. {st.session_state.research_history[i][0][:50]}"
        )
        if st.button("Load Selected Research"):
            st.session_state.current_research_state = st.session_state.research_history[selected_idx][1]
            st.rerun()
    
    if st.button("Clear History"):
        st.session_state.research_history = []
        st.session_state.current_research_state = None
        st.rerun()

# Main content
st.markdown("<div class=\"main-header\">🔬 RAAi: Agentic Research Assistant</div>", unsafe_allow_html=True)

st.markdown("""
This is a **purely agentic** research assistant that conducts deep, multi-stage research on any topic.
It combines planning, searching, analyzing, and verification to produce comprehensive reports.
""")

# Input section
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input(
        "Enter your research query:",
        placeholder="e.g., What are the latest developments in quantum computing?",
        label_visibility="collapsed"
    )

with col2:
    search_button = st.button("🚀 Research", use_container_width=True)

# Research execution
if search_button and query:
    progress_placeholder = st.empty()
    progress_messages = []
    
    def update_progress(message):
        progress_messages.append(message)
        with progress_placeholder.container():
            st.subheader("Agent's Thought Process")
            for i, msg in enumerate(progress_messages, 1):
                st.markdown(f"**{i}.** {msg}")

    st.session_state.current_research_state = None # Clear previous research
    with st.spinner("Conducting research..."):
        try:
            # The conduct_research method now returns the final state directly
            final_state: ResearchState = st.session_state.assistant.conduct_research(query, max_iterations=3)
            st.session_state.current_research_state = final_state
            st.session_state.research_history.append((query, final_state))
            st.rerun()
        except Exception as e:
            st.error(f"Error during research: {str(e)}")
            st.code(traceback.format_exc())

# Display results
if st.session_state.current_research_state:
    state = st.session_state.current_research_state
    
    st.markdown("---")
    st.markdown(f"### 📊 Research Results for: *{state["query"]}*")
    st.markdown(f"*Conducted at: {datetime.now().isoformat()}*") # Use current time for display
    
    # Display progress messages
    if state["progress_messages"]:
        st.markdown("#### Agent's Thought Process:")
        for msg in state["progress_messages"]:
            st.markdown(f"<div class=\"progress-message\">{msg}</div>", unsafe_allow_html=True)

    # Create tabs for different stages
    tabs = st.tabs([
        "📋 Planning",
        "🔍 Search Results",
        "📈 Analysis",
        "✅ Verification",
        "📄 Final Report"
    ])
    
    # Tab 1: Planning
    with tabs[0]:
        st.markdown("<div class=\"stage-header\">Research Strategy</div>", unsafe_allow_html=True)
        st.markdown(state["research_plan"])
    
    # Tab 2: Search Results
    with tabs[1]:
        st.markdown("<div class=\"stage-header\">Search Results</div>", unsafe_allow_html=True)
        search_results = state["search_results"]
        
        if search_results:
            for i, result in enumerate(search_results, 1):
                with st.expander(f"📌 {i}. {result.get("title", "N/A")[:60]}..."):
                    st.markdown(f"**Title:** {result.get("title", "N/A")}")
                    st.markdown(f"**Content:** {result.get("body", "N/A")[:500]}...")
                    st.markdown(f"**Source:** [{result.get("href", "N/A")}]({result.get("href", "N/A")})")
        else:
            st.info("No search results found.")
    
    # Tab 3: Analysis
    with tabs[2]:
        st.markdown("<div class=\"stage-header\">Analysis of Findings</div>", unsafe_allow_html=True)
        st.markdown(state["analysis"])
    
    # Tab 4: Verification
    with tabs[3]:
        st.markdown("<div class=\"stage-header\">Fact Verification & Critical Review</div>", unsafe_allow_html=True)
        st.markdown(state["verification"])
    
    # Tab 5: Final Report
    with tabs[4]:
        st.markdown("<div class=\"stage-header\">Comprehensive Research Report</div>", unsafe_allow_html=True)
        st.markdown(state["report"])
        
        # Download button
        report_json = json.dumps(state, indent=2)
        st.download_button(
            label="📥 Download Full Report (JSON)",
            data=report_json,
            file_name=f"research_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json",
            mime="application/json"
        )

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem;">
            <p>Built for autonomous research</p>
</div>
""", unsafe_allow_html=True)
