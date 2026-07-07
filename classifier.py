"""Classifier v2 — Hybrid: keyword pre-filter + 1-NN embedding match.
Fixes the centroid-blur issue from v1.
"""

import re
import numpy as np
from sentence_transformers import SentenceTransformer

# ── Hard keyword rules (fast path, no embedding needed) ──
KEYWORD_RULES = [
    # Code
    (r"\b(code|script|function|debug|bug|error|compile|syntax|regex|"
     r"algorithm|refactor|implement|function|class|import|api call|"
     r"sql|query|database|python|javascript|typescript|bash|shell|"
     r"terminal|git|commit|deploy|server crash|stack trace)\b", "code"),

    # Quick / social
    (r"^(hi|hey|hello|yo|sup|good morning|good night|what'?s up|howdy"
     r"|thanks|ty|thx|thank you|ok|okay|k|sure|yeah|nope|lol|lmao"
     r"|nice|great|awesome|cool)$", "quick"),

    # Vision / multimodal (MUST be before research/what to avoid over-match)
    (r"\b(describe .{0,40}?(image|picture|photo|scene|chart|diagram|graph)|"
     r"what('?s| is) .{0,20}?(image|picture|photo)|"
     r"what('?s| is) (in |on |shown in |displayed |inside )?(this |the |that )?(image|picture|photo)|"
     r"analyze (this |the )?(image|picture|chart|diagram|graph)|"
     r"read (the |this )?(text|words?|caption) (from |in |on )|"
     r"identify (the |this |what )?(object|person|animal|thing|logo)|"
     r"is there (a |an |the )?(person|dog|cat|car|building|object) |"
     r"can you see (what|anything|something|the |this )|"
     r"what do you see|what can you tell me about this (image|picture|photo))\b", "vision"),

    # System commands
    (r"^(switch|change|set|run |please |configure|restart|stop|start|status|check)\b", "system"),

    # Critical / decisions
    (r"\b(should I|worth it|is this a good|risk|liability|contract|"
     r"legal|decision|important|double.?check|verify|confirm|review this)\b", "critical"),

    # Research
    (r"\b(search|look up|research|find|google|investigate|"
     r"what (is|are|was|were|does|do) |who (is|was|are) |"
     r"how (does|do|did|can) |compare|difference between|"
     r"latest|news|price of|cost of)\b", "research"),

    # Creative
    (r"\b(write|create|draft|compose|brainstorm|trademark|slogan|"
     r"tagline|brand|name|description|rewrite|make this|come up with)\b", "creative"),
]


# ── Embedding exemplars (for semantic matching when keywords miss) ──
CATEGORY_EXEMPLARS = {
    "code": [
        "write a python script to scrape a website",
        "how do I fix this bug in my code",
        "explain what this function does",
        "what's the time complexity of this algorithm",
        "refactor this code to be cleaner",
        "debug this error message",
        "show me how to use this API",
        "write a SQL query for this report",
        "implement a binary search tree in python",
        "what's wrong with my regex pattern",
        "why is my server returning 500 errors",
        "help me understand this stack trace",
        "how do I deploy this to production",
        "write a bash script to backup files",
        "optimize this database query",
    ],
    "critical": [
        "should I accept this business deal",
        "what are the legal implications of this contract",
        "analyze this agreement before I sign",
        "how much should I charge for this service",
        "make a decision about the business partnership",
        "review this document for errors before I send",
        "double check these numbers are correct",
        "this is important, be careful with your answer",
        "verify these calculations",
        "what's the risk here",
        "help me decide between these two options",
    ],
    "creative": [
        "write a tagline for my music brand",
        "come up with a name for this product",
        "help me write a professional email",
        "make this sound more compelling",
        "write a product description for this item",
        "help me brainstorm content ideas",
        "write a social media post about this",
        "create a slogan for the brand",
        "rewrite this to be more engaging",
        "draft an announcement for my audience",
    ],
    "research": [
        "search the web for the best affiliate programs",
        "look up information about luxury watch brands",
        "what are the latest trends in AI music",
        "compare these two credit cards",
        "find pricing data on used rolex watches",
        "research this company for me",
        "what's the current price of bitcoin",
        "how does openclaw compare to other agents",
        "find me a list of top rated hotels in denver",
    ],
    "quick": [
        "hello",
        "hey how are you",
        "what's up",
        "thanks",
        "ok sounds good",
        "good morning",
        "good night",
        "how are you doing",
        "yes that works",
        "sure go ahead",
        "lol nice",
        "cool thanks",
    ],
    "system": [
        "switch model to claude",
        "change your settings",
        "run this system command",
        "check the status of the server",
        "restart the gateway",
        "configure your system prompt",
        "set memory mode",
    ],
    "general": [
        "tell me about ancient rome",
        "what do you think about AI safety",
        "explain how gravity works",
        "how does nuclear fusion work",
        "why is the sky blue",
        "what is the meaning of life",
        "give me advice on time management",
        "tell me a fun fact",
        "what's the best way to learn piano",
    ],
    "vision": [
        "describe what's in this image",
        "what is shown in this picture",
        "analyze this chart for me",
        "can you see what's in this photo",
        "identify the object in this image",
        "describe the scene in this picture",
        "what does this diagram show",
        "look at this image and tell me what you see",
        "is there a person in this photo",
        "read the text from this image",
    ],
}


class IntentClassifier:
    """Hybrid classifier: keyword rules (fast) → 1-NN embedding (accurate)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"[CLASSIFIER] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)

        # Pre-compute exemplar embeddings
        self.category_names = list(CATEGORY_EXEMPLARS.keys())
        self.exemplar_texts = []
        self.exemplar_labels = []
        self.exemplar_embeddings = []

        for cat, examples in CATEGORY_EXEMPLARS.items():
            embeddings = self.model.encode(examples, convert_to_numpy=True)
            # Normalize each embedding
            for i, emb in enumerate(embeddings):
                norm = np.linalg.norm(emb)
                if norm > 0:
                    embeddings[i] = emb / norm
            self.exemplar_texts.extend(examples)
            self.exemplar_labels.extend([cat] * len(examples))
            self.exemplar_embeddings.append(embeddings)

        self.all_embeddings = np.vstack(self.exemplar_embeddings) if self.exemplar_embeddings else np.array([])

        print(f"[CLASSIFIER] Ready — {len(self.category_names)} categories, "
              f"{len(self.exemplar_texts)} exemplars, "
              f"embedding dim={self.all_embeddings.shape[1] if self.all_embeddings.size else 0}")

    def _keyword_match(self, text: str) -> tuple[str | None, float]:
        """Fast keyword pre-filter. Returns (category, confidence) or (None, 0)."""
        text_lower = text.strip().lower()

        for pattern, category in KEYWORD_RULES:
            if re.search(pattern, text_lower):
                # Higher confidence for short queries that exactly match
                if len(text_lower.split()) <= 3:
                    return category, 0.85
                return category, 0.70

        return None, 0.0

    def _embedding_match(self, text: str) -> tuple[str, float]:
        """1-NN: find the single closest exemplar by cosine similarity."""
        if self.all_embeddings.size == 0:
            return "general", 0.0

        query_vec = self.model.encode(text, convert_to_numpy=True)
        query_norm = np.linalg.norm(query_vec)
        if query_norm > 0:
            query_vec = query_vec / query_norm

        # Cosine similarities against all exemplars
        sims = np.dot(self.all_embeddings, query_vec)

        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        best_cat = self.exemplar_labels[best_idx]
        best_text = self.exemplar_texts[best_idx]

        return best_cat, best_score

    def classify(self, text: str) -> tuple[str, float]:
        """Hybrid classify: try keyword first, fall back to embedding 1-NN."""
        if not text or not text.strip():
            return "quick", 1.0

        # Phase 1: Fast keyword match
        kw_cat, kw_conf = self._keyword_match(text)
        if kw_cat and kw_conf >= 0.7:
            return kw_cat, kw_conf

        # Phase 2: Embedding 1-NN
        emb_cat, emb_conf = self._embedding_match(text)

        # If embedding confidence is very low, use general
        if emb_conf < 0.25:
            return "general", emb_conf

        # If keyword gave us something with lower confidence, compare
        if kw_cat and emb_conf < kw_conf:
            return kw_cat, kw_conf

        return emb_cat, emb_conf


# ── Quick test ──
if __name__ == "__main__":
    c = IntentClassifier()
    tests = [
        "write a python script to scrape a website",
        "hello how are you",
        "should I accept this job offer",
        "what's the capital of France",
        "write a tagline for my music brand",
        "switch model to claude",
        "search the web for best affiliate programs",
        "thanks",
        "why is my server returning 500",
        "help me decide between these two offers",
        "explain quantum physics to me",
        "good morning",
        "run check the server status",
        "create a social media post about the new album",
        "whats the current price of bitcoin",
    ]
    print("\n── Classifier v2 Tests ──")
    ok = 0
    expected = {
        "write a python script to scrape a website": "code",
        "hello how are you": "quick",
        "should I accept this job offer": "critical",
        "what's the capital of France": "general",
        "write a tagline for my music brand": "creative",
        "switch model to claude": "system",
        "search the web for best affiliate programs": "research",
        "thanks": "quick",
        "why is my server returning 500": "code",
        "help me decide between these two offers": "critical",
        "explain quantum physics to me": "general",
        "good morning": "quick",
        "run check the server status": "system",
        "create a social media post about the new album": "creative",
        "whats the current price of bitcoin": "research",
    }
    for t in tests:
        cat, conf = c.classify(t)
        exp = expected.get(t, "?")
        match = "✓" if cat == exp else "✗"
        print(f"  {match} [{cat:>10} ({conf:.2f})] {t}")
        if cat == exp:
            ok += 1
    print(f"\n  {ok}/{len(tests)} correct")
