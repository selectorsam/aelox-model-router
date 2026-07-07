"""Task Decomposition — splits complex queries into sub-problems.
Heuristic-based (no LLM call needed). Each sub-problem routed independently.
"""

import re


# Patterns that suggest a multi-part query
SPLIT_PATTERNS = [
    # Multiple questions joined with "and"
    (r'\s+and\s+(?:what|where|when|why|how|who|which)\b', True),
    # Explicit separators
    (r'\s+and\s+also\s+', True),
    (r'\s+also\s+', True),
    (r'\s*;\s*', True),
    # Bullet points
    (r'\n\s*[-*]\s+', True),
    # Numbered lists
    (r'\n\s*\d+[.)]\s+', True),
    # Multiple questions
    (r'\?\s+', True),  # question mark followed by more text
]

# Complex topic indicators — queries with these might benefit from decomposition
COMPLEX_INDICATORS = [
    r'\b(compare|contrast|difference between|pros and cons)\b',
    r'\b(explain|describe|tell me about)\s+(both|all|each|multiple|several)\b',
    r'\b(list|show|find|give me)\s+(all|every|multiple|several|various)\b',
    r'\b(and|also|plus)\s+(also|another|other|separate)\b',
]


def is_complex(query: str) -> bool:
    """Check if a query is complex enough to decompose."""
    query_lower = query.strip().lower()
    
    # Long queries are more likely complex
    if len(query_lower.split()) > 30:
        return True
    
    # Contains multiple sentences with different intents
    for pattern in COMPLEX_INDICATORS:
        if re.search(pattern, query_lower):
            return True
    
    # Has explicit conjunction between distinct topics
    has_and = re.search(r'\s+and\s+', query_lower)
    # Has multiple question words (including contractions like "whats")
    has_question_words = len(re.findall(r'\b(what|how|why|where|when|who)\w*\b', query_lower)) > 1
    
    if has_and and has_question_words:
        return True
    
    return False


def decompose(query: str) -> list[str]:
    """Split a complex query into sub-queries.
    Returns a list of sub-query strings. If query isn't complex, returns [query].
    """
    # Always try newline/bullet split first (formatting is intentional)
    lines = query.strip().split('\n')
    if len(lines) > 1:
        sub_queries = []
        for line in lines:
            cleaned = re.sub(r'^\s*[-*]\s*|\s*\d+[.)]\s*', '', line).strip()
            if cleaned:
                sub_queries.append(cleaned)
        if len(sub_queries) > 1:
            return sub_queries

    if not is_complex(query):
        return [query]

    # Try splitting on " and also " / " also "
    for pattern, use in SPLIT_PATTERNS:
        parts = re.split(pattern, query)
        parts = [p.strip().rstrip('.!?') for p in parts if p.strip()]
        # Clean up trailing/leading connectors
        parts = [p for p in parts if p.lower() not in ('and', 'also', 'or', 'but')]
        if len(parts) > 1:
            return parts

    # Split on question marks for multi-question queries
    questions = re.split(r'\?', query)
    questions = [q.strip().rstrip('.!?') + '?' for q in questions if q.strip() and len(q.strip()) > 5]
    if len(questions) > 1:
        return questions

    # Fallback: return as single query
    return [query]


# ── Quick tests ──
if __name__ == "__main__":
    tests = [
        "write a python script to scrape a website",
        "what's the weather in Denver and what time does the airport close",
        "compare DeepSeek vs Claude for coding, also what's the best model for creative writing",
        "hello",
        "explain how to set up a VPS and deploy a web app and configure nginx",
        "what is the capital of France",
        "- set up the server\n- configure nginx\n- deploy the app",
    ]
    print("── Decomposition Tests ──")
    for t in tests:
        parts = decompose(t)
        print(f"\n  Original ({len(t.split())} words, complex={is_complex(t)}):")
        for i, p in enumerate(parts):
            print(f"    [{i+1}] {p}")
