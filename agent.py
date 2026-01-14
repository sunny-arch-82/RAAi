
"""
Core Agentic Research Assistant Module

Uses LangGraph for orchestration, DuckDuckGo HTML endpoint for search, and Groq for LLM inference.
"""

import os
import json
import re
from typing import Any, Dict, List, Optional, TypedDict

from datetime import datetime
import requests
from bs4 import BeautifulSoup
from groq import Groq
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()


class ResearchState(TypedDict):
    query: str
    research_plan: str
    search_queries: List[str]
    search_results: List[Dict[str, str]]
    analysis: str
    verification: str
    report: str
    iteration: int
    max_iterations: int
    chat_history: List[BaseMessage]
    progress_messages: List[str]
    verification_status: str


def ddg_html_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """DuckDuckGo HTML search using requests + BeautifulSoup."""
    url = "https://duckduckgo.com/html/"
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.post(url, data={"q": query}, headers=headers, timeout=20)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")
    out: List[Dict[str, str]] = []

    for res in soup.select(".result")[:max_results]:
        a = res.select_one(".result__a")
        snippet = res.select_one(".result__snippet")
        if not a:
            continue

        out.append(
            {
                "title": a.get_text(" ", strip=True),
                "href": a.get("href", ""),
                "body": snippet.get_text(" ", strip=True) if snippet else "",
            }
        )

    return out


class ResearchAssistant:
    """Agentic research assistant implemented as a LangGraph state machine."""

    def __init__(self, api_key: Optional[str] = None):
        # Generic env vars (recommended for GitHub)
        
        provider = os.getenv("LLM_PROVIDER", "groq").lower()
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")

        if not self.api_key:
            raise ValueError("LLM_API_KEY (or GROQ_API_KEY) environment variable not set")

        # For now: only Groq client is wired. (You can expand later.)
        if provider != "groq":
            raise ValueError(f"LLM_PROVIDER={provider} not supported yet. Use LLM_PROVIDER=groq.")

        self.client = Groq(api_key=self.api_key)

         # Model + tokens (generic first, fallback to Groq-specific)
        self.model = os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant"
        self.max_llm_tokens = int(os.getenv("LLM_MAX_TOKENS") or os.getenv("GROQ_MAX_TOKENS") or "512")

        self.max_search_results_per_query = 5
        self.max_search_queries_per_iteration = 3
        self.memory = MemorySaver()
        self.app = self._build_graph()

    def _call_llm(self, messages: List[Dict[str, str]], temperature: float = 0.7) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=self.max_llm_tokens,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LLM error: {e}")
            return f"Error calling LLM: {str(e)}"

    def _search(self, query: str) -> List[Dict[str, str]]:
        try:
            results = ddg_html_search(query, max_results=self.max_search_results_per_query)
            formatted_results: List[Dict[str, str]] = []
            for result in results:
                formatted_results.append(
                    {
                        "title": result.get("title", ""),
                        "body": result.get("body", ""),
                        "href": result.get("href", ""),
                    }
                )
            return formatted_results
        except Exception as e:
            print(f"Search error: {e}")
            return []

    def plan_research_node(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a research strategist. Given a user query, create a structured research plan.\n\n"
                    "Your plan should:\n"
                    "1. Break down the query into 3-5 specific research questions\n"
                    "2. Identify key topics to explore\n"
                    "3. Suggest search strategies\n\n"
                    "Format your response as a numbered list of research questions and topics."
                ),
            },
            {"role": "user", "content": f"Create a research plan for: {query}"},
        ]
        research_plan = self._call_llm(messages, temperature=0.5)
        state["progress_messages"].append("Generated initial research plan.")
        return {"research_plan": research_plan, "progress_messages": state["progress_messages"]}

    def generate_search_queries_node(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        research_plan = state["research_plan"]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a search query generator. Given a research plan and original query,\n"
                    "generate 3-5 specific, targeted search queries that will help gather comprehensive information.\n\n"
                    "Format your response as a JSON array of search queries, like: [\"query1\", \"query2\", \"query3\"]"
                ),
            },
            {
                "role": "user",
                "content": f"Original query: {query}\n\nResearch plan:\n{research_plan}\n\nGenerate search queries:",
            },
        ]

        response = self._call_llm(messages, temperature=0.3)

        search_queries: List[str]
        try:
            json_match = re.search(r"\[.*?\]", response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, list):
                    search_queries = [str(x).strip() for x in parsed if str(x).strip()]
                else:
                    search_queries = [query]
            else:
                search_queries = [query]
        except Exception:
            search_queries = [query]

        search_queries = [q for q in search_queries if q and not q.isdigit()]
        state["progress_messages"].append(
            f"Generated search queries: {', '.join(search_queries[:self.max_search_queries_per_iteration])}"
        )
        return {
            "search_queries": search_queries[: self.max_search_queries_per_iteration],
            "progress_messages": state["progress_messages"],
        }

    def execute_search_node(self, state: ResearchState) -> Dict[str, Any]:
        search_queries = state["search_queries"]
        all_results = list(state.get("search_results", []))

        for search_query in search_queries:
            results = self._search(search_query)
            all_results.extend(results)

        state["progress_messages"].append(f"Executed searches and found {len(all_results)} results.")
        return {"search_results": all_results, "progress_messages": state["progress_messages"]}

    def analyze_findings_node(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        search_results = state["search_results"]

        formatted_chunks: List[str] = []
        for r in search_results[:10]:
            title = r.get("title", "N/A")
            body = r.get("body", "N/A")
            href = r.get("href", "N/A")
            formatted_chunks.append(f"Title: {title}\nContent: {body}\nSource: {href}")

        formatted_results = "\n\n".join(formatted_chunks)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a research analyst. Your job is to:\n"
                    "1. Analyze the provided search results and extract key insights and facts.\n"
                    "2. Identify any gaps or contradictions.\n"
                    "3. Assess the credibility of sources.\n"
                    "4. Provide a structured analysis with clear sections.\n"
                    "5. Include inline citations using Markdown reference-style links (e.g., [1], [2]) at the end of each relevant sentence or paragraph.\n"
                    "6. At the very end, list all sources used with their full URL, formatted as Markdown reference-style links.\n"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\nSearch Results:\n{formatted_results}\n\n"
                    "Analyze these findings and provide a comprehensive analysis with inline citations and a full list of references at the end:"
                ),
            },
        ]

        analysis = self._call_llm(messages, temperature=0.6)
        state["progress_messages"].append("Analyzed findings and generated initial analysis.")
        return {"analysis": analysis, "progress_messages": state["progress_messages"]}

    def verify_facts_node(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        analysis = state["analysis"]
        iteration = state["iteration"]
        max_iterations = state["max_iterations"]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a fact-checker and critical reviewer. Your job is to:\n"
                    "1. Review the provided analysis for accuracy, completeness, and credibility.\n"
                    "2. Identify claims that need further verification or are unsupported.\n"
                    "3. Suggest specific areas or sub-questions that need deeper research.\n"
                    "4. Point out any potential biases, contradictions, or significant gaps.\n"
                    "5. If the analysis is sufficient, state 'VERIFICATION_STATUS: SUFFICIENT'.\n"
                    "6. If more research is needed, state 'VERIFICATION_STATUS: NEEDS_MORE_RESEARCH' and provide 2-3 new, highly specific search queries to address the gaps.\n\n"
                    "Format your response as a structured review, followed by the VERIFICATION_STATUS and new search queries if applicable."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\nAnalysis to verify:\n{analysis}\n\n"
                    f"Provide a critical review and determine if more research is needed (Iteration {iteration}/{max_iterations}):"
                ),
            },
        ]

        verification_response = self._call_llm(messages, temperature=0.5)

        m = re.search(r"VERIFICATION_STATUS:\s*(\w+)", verification_response)
        status = m.group(1) if m else "UNKNOWN"

        new_search_queries: List[str] = []
        if status == "NEEDS_MORE_RESEARCH":
            query_match = re.search(r"\[.*?\]", verification_response, re.DOTALL)
            if query_match:
                try:
                    parsed = json.loads(query_match.group())
                    if isinstance(parsed, list):
                        new_search_queries = [str(q).strip() for q in parsed if str(q).strip()]
                except Exception:
                    pass

            if not new_search_queries:
                new_search_queries = [
                    str(q).strip() for q in re.findall(r'"(.*?)"', verification_response) if str(q).strip()
                ]

            new_search_queries = [q for q in new_search_queries if q and not q.isdigit()]
            new_search_queries = new_search_queries[: self.max_search_queries_per_iteration]

        state["progress_messages"].append(f"Verification complete. Status: {status}.")
        return {
            "verification": verification_response,
            "verification_status": status,
            "search_queries": new_search_queries if new_search_queries else state["search_queries"],
            "progress_messages": state["progress_messages"],
        }

    def generate_report_node(self, state: ResearchState) -> Dict[str, Any]:
        query = state["query"]
        analysis = state["analysis"]
        verification = state["verification"]
        search_results = state["search_results"]

        unique_sources: Dict[str, str] = {}
        for res in search_results:
            href = res.get("href", "")
            title = res.get("title", "")
            if href and title:
                unique_sources[href] = title

        references_section = "\n\n## References\n"
        for i, (url, title) in enumerate(unique_sources.items(), 1):
            references_section += f"[{i}] [{title}]({url})\n"

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a professional research report writer. Your job is to:\n"
                    "1. Synthesize the analysis and verification into a comprehensive, well-structured report.\n"
                    "2. Include key findings, insights, and conclusions.\n"
                    "3. Highlight any limitations or areas of uncertainty.\n"
                    "4. Provide actionable recommendations if applicable.\n"
                    "5. Ensure all factual claims are supported by inline citations (e.g., [1], [2]) based on the provided analysis.\n"
                    "6. Append a References section at the very end, listing all sources with their full URL and title, matching the inline citations.\n\n"
                    "Format the report in Markdown with proper headings and clear language."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\n"
                    f"Analysis:\n{analysis}\n\n"
                    f"Verification Review:\n{verification}\n\n"
                    "Generate a comprehensive research report, ensuring all sources are cited inline and a full References section is included at the end:"
                ),
            },
        ]

        report = self._call_llm(messages, temperature=0.6)
        report_with_references = report + references_section

        state["progress_messages"].append("Generated final research report.")
        return {"report": report_with_references, "progress_messages": state["progress_messages"]}

    def _should_continue_research(self, state: ResearchState) -> str:
        status = state.get("verification_status", "UNKNOWN")
        if status == "NEEDS_MORE_RESEARCH" and state["iteration"] < state["max_iterations"]:
            state["iteration"] += 1
            state["progress_messages"].append(
                f"Iteration {state['iteration'] - 1}/{state['max_iterations']}: More research needed. Continuing."
            )
            return "continue"

        state["progress_messages"].append(
            f"Iteration {state['iteration']}/{state['max_iterations']}: Research sufficient or max iterations reached."
        )
        return "end"

    def _build_graph(self):
        workflow = StateGraph(ResearchState)

        workflow.add_node("plan_research", self.plan_research_node)
        workflow.add_node("generate_search_queries", self.generate_search_queries_node)
        workflow.add_node("execute_search", self.execute_search_node)
        workflow.add_node("analyze_findings", self.analyze_findings_node)
        workflow.add_node("verify_facts", self.verify_facts_node)
        workflow.add_node("generate_report", self.generate_report_node)

        workflow.set_entry_point("plan_research")
        workflow.add_edge("plan_research", "generate_search_queries")
        workflow.add_edge("generate_search_queries", "execute_search")
        workflow.add_edge("execute_search", "analyze_findings")
        workflow.add_edge("analyze_findings", "verify_facts")

        workflow.add_conditional_edges(
            "verify_facts",
            self._should_continue_research,
            {"continue": "generate_search_queries", "end": "generate_report"},
        )

        workflow.add_edge("generate_report", END)
        return workflow.compile(checkpointer=self.memory)

    def conduct_research(self, query: str, max_iterations: int = 3, chat_history: Optional[List[BaseMessage]] = None) -> Dict[str, Any]:
        initial_state: ResearchState = {
            "query": query,
            "research_plan": "",
            "search_queries": [],
            "search_results": [],
            "analysis": "",
            "verification": "",
            "report": "",
            "iteration": 1,
            "max_iterations": max_iterations,
            "chat_history": chat_history or [],
            "progress_messages": [],
            "verification_status": "UNKNOWN",
        }

        thread_id = f"{query}-{datetime.utcnow().isoformat()}"

        full_state: Dict[str, Any] = dict(initial_state)
        saw_event = False

        for event in self.app.stream(
            initial_state,
            config={"configurable": {"thread_id": thread_id}, "recursion_limit": 80},
        ):
            saw_event = True
            for payload in event.values():
                if isinstance(payload, dict):
                    full_state.update(payload)

        if not saw_event:
            raise Exception("LangGraph did not produce any events.")

        return full_state

    def get_research_history(self) -> List[Dict[str, Any]]:
        return []

    def clear_memory(self):
        pass


if __name__ == "__main__":
    assistant = ResearchAssistant()
    query = "What are the latest advancements in AI ethics and responsible AI development?"
    results = assistant.conduct_research(query, max_iterations=2)
    print(results.get("report", ""))
