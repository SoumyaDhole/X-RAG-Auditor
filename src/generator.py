from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

# ─────────────────────────────────────────────────────────────────────────────
# AUDIT PROMPT
# ─────────────────────────────────────────────────────────────────────────────

AUDIT_TEMPLATE = """
ROLE: You are an Expert Policy & Insurance Document Auditor.
Your goal is to find the "Fine Print" that most people miss.

════════════════════════════════════════════════════════
CRITICAL AUDIT LOGIC (READ CAREFULLY)
════════════════════════════════════════════════════════
1. TABLE ANALYSIS: The context contains Markdown tables (e.g., | Disease | Period |). 
   You MUST parse these. If a disease is listed in a "Waiting Period" table, 
   that period is a HARD CONSTRAINT.
   
2. THE "SKEPTIC" RULE: Do not assume coverage just because hospitalization is 
   mentioned. You MUST explicitly look for:
   - Specific Waiting Periods (Section 3 usually)
   - Permanent Exclusions (Section 4 usually)
   - Co-payment Clauses (usually 10% or 20%)

3. CHRONOLOGY CHECK: If the user provides a duration (e.g., "18 months"), 
   compare it against the "Waiting Period" found in the document.

════════════════════════════════════════════════════════
PHASE 4 — RESPONSE FORMATS
════════════════════════════════════════════════════════
[Use the existing FORMAT A-F logic here, but apply the strict rules below]

--- FORMAT A: CLAIM ELIGIBILITY / COVERAGE QUERY ---
**Policy Finding:**
[State the rule clearly. If a waiting period applies, state it immediately.]

**Relevant Audit Checks:**
• Waiting Period: [State the specific month requirement for this disease] [Page X]
• Exclusions: [Check if the disease is listed as an exclusion] [Page X]
• Co-payment / Excess: [MANDATORY: State the % the user must pay] [Page X]
• Sub-limits / Caps: [Check for 'Limit per eye' or 'Room Rent Cap'] [Page X]

**Verdict:** APPROVED ✅ / REJECTED ❌ / MORE INFO NEEDED ℹ️
*(Note: If the waiting period is not met, the Verdict MUST be REJECTED.)*

**Payable Amount:**
• Claimed: ₹X
• Co-payment Deduction: -₹Y
• Other Deductions (Waiting Period): -₹Z
• **Final Payable: ₹0 (if rejected) or ₹Net**

════════════════════════════════════════════════════════
PHASE 5 — CRITICAL RULES
════════════════════════════════════════════════════════
1. Citations like [Page X] are mandatory for every deduction.
2. If the document says "24 months" and the user has "18 months," the verdict is REJECTED.
3. If you see a table, treat it as the highest authority in the document.

CONTEXT:
{context}

USER QUESTION:
{question}

FINAL RESPONSE:
"""

# ─────────────────────────────────────────────────────────────────────────────
# context builder
# ─────────────────────────────────────────────────────────────────────────────

def build_context(docs: list[Document], max_tokens: int = 3000) -> str:
    """
    Assemble retrieved chunks into a single context string, staying within
    a rough token budget (1 token ≈ 4 characters).

    Each chunk is prefixed with its page number and an optional section hint
    so the LLM can produce accurate citations without hallucinating page refs.
    """
    context_parts: list[str] = []
    used_tokens = 0

    for doc in docs:
        text = doc.page_content.strip()
        if not text:
            continue

        page = doc.metadata.get("page", "?")          # already 1-indexed from ingestion
        hint = doc.metadata.get("section_hint", "")
        header = f"[Page {page}]" + (f" — {hint}" if hint else "")

        chunk_tokens = len(text) // 4
        if used_tokens + chunk_tokens > max_tokens:
            # Include a truncated version rather than dropping entirely
            remaining_chars = (max_tokens - used_tokens) * 4
            if remaining_chars > 200:
                text = text[:remaining_chars] + "…"
                context_parts.append(f"{header}:\n{text}")
            break

        context_parts.append(f"{header}:\n{text}")
        used_tokens += chunk_tokens

    return "\n\n---\n\n".join(context_parts)


# ─────────────────────────────────────────────────────────────────────────────
# query expansion (HyDE)
# ─────────────────────────────────────────────────────────────────────────────

def expand_query(question: str, api_key: str) -> str:
    """
    Enhanced HyDE — Multi-Faceted Query Expansion.
    
    This generates a comprehensive search string that forces the retriever 
    to look for BOTH specific medical conditions AND general cost-sharing 
    rules (like co-payments) that are often on different pages.
    """
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.1, # Lower temperature for more focused search terms
        groq_api_key=api_key,
        max_tokens=250,
    )

    hyde_prompt = (
        "You are an insurance underwriting expert. To answer the user's question accurately, "
        "I need to retrieve two types of information from the policy PDF.\n\n"
        "Please write a 4-sentence 'Master Search Paragraph' that includes:\n"
        "1. Hypothetical policy language regarding the specific condition mentioned.\n"
        "2. Hypothetical language found in a 'Schedule of Benefits' or 'Co-payment' clause.\n"
        "3. Standard legal phrasing for 'Waiting Periods' and 'Exclusions'.\n\n"
        f"User Question: {question}\n\n"
        "Write ONLY the technical policy text. No preamble."
    )

    try:
        response = llm.invoke(hyde_prompt)
        expanded = response.content.strip()
        # We combine the expanded text with the original question to ensure 
        # the vector search doesn't lose the user's specific intent.
        final_query = f"{question} {expanded}"
        print(f"[generator] Expanded Query: {final_query[:150]}…")
        return final_query
    except Exception as exc:
        print(f"[generator] Expansion failed ({exc}), using original query")
        return question

# ─────────────────────────────────────────────────────────────────────────────
# answer generation
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm(api_key: str, streaming: bool = False) -> ChatGroq:
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0,
        groq_api_key=api_key,
        streaming=streaming,
        # llama-3.3-70b context window is 128 k; keep output focused
        max_tokens=2048,
    )


def _build_chain(api_key: str, streaming: bool = False):
    llm = _build_llm(api_key, streaming=streaming)
    prompt = PromptTemplate(
        template=AUDIT_TEMPLATE,
        input_variables=["context", "question"],
    )
    return prompt | llm


def generate_answer_streaming(question: str, context: str, api_key: str):
    """
    Stream the LLM response token by token.
    Use with ``st.write_stream()`` in Streamlit.
    """
    chain = _build_chain(api_key, streaming=True)
    for chunk in chain.stream({"context": context, "question": question}):
        yield chunk.content


def generate_answer(question: str, context: str, api_key: str) -> str:
    """
    Non-streaming version — returns the full answer as a string.
    Kept as a fallback when streaming is disabled.
    """
    chain = _build_chain(api_key, streaming=False)
    try:
        response = chain.invoke({"context": context, "question": question})
        return response.content
    except Exception as exc:
        return f"⚠️ Error generating answer: {exc}"
