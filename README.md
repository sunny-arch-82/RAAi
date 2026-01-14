# 🔬 RAAi: Agentic Research Assistant 

A **purely agentic** autonomous research assistant built with **Python, LangGraph, and Streamlit**.  
RAAi performs deep, multi-stage research on any topic by orchestrating autonomous agents for planning, searching, analysis, verification, and report generation.

> This project is designed as a **research demo and reference implementation** for modern agentic AI systems.

---

## ✨ Features

### 🧠 Fully Agentic Research Pipeline
RAAi is not a chatbot. It is a **goal-driven agent system**.

- **Planning Agent** – Generates a structured research strategy  
- **Search Agent** – Executes targeted web searches  
- **Analysis Agent** – Synthesizes findings into insights  
- **Verification Agent** – Critically reviews claims and gaps  
- **Report Agent** – Produces a comprehensive final report  

Each stage operates autonomously and shares state via LangGraph.

---

### 🔌 Pluggable LLM Providers (User-Configurable)

RAAi supports **multiple LLM backends**, selectable via environment variables:

- **Groq** (default – fast, free tier)
- **OpenAI**
- **Anthropic**

Users can bring **any supported LLM API key** without modifying code.

---

### 🌐 Web Search (No API Key)
- Uses **DuckDuckGo (`ddgs`)**
- No API key required
- Privacy-friendly, free web search

---

### 🖥️ Interactive Streamlit UI
- Real-time agent progress
- Stage-by-stage transparency
- Tabbed inspection (Plan → Search → Analysis → Verification → Report)
- Download full research state as JSON

---

## 🚀 Quick Start

### Prerequisites
- Python **3.9+**
- At least one LLM API key (Groq recommended)
