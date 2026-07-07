"""Quality Discriminator — re-ranks candidate responses using embedding similarity.
Uses the existing sentence-transformers model (already loaded in the classifier).
No additional model needed.
"""

import numpy as np


class QualityDiscriminator:
    """Reranks candidate responses by:
    1. Query-response relevance (cosine similarity)
    2. Consensus score (similarity to other candidates)
    3. Length bonus (prefers substantive answers, penalizes minimal ones)
    """

    def __init__(self, classifier):
        self.model = classifier.model  # Reuse the loaded sentence-transformer

    def _embed(self, text: str) -> np.ndarray:
        vec = self.model.encode(text, convert_to_numpy=True)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def score_candidates(self, query: str, candidates: list[tuple[str, str]]) -> list[dict]:
        """Score a list of (model_id, response_text) candidates.
        
        Returns list of dicts sorted by quality score descending:
        [{"model_id": str, "response": str, "score": float, "relevance": float, "consensus": float}]
        """
        if len(candidates) == 1:
            return [{"model_id": candidates[0][0], "response": candidates[0][1],
                     "score": 1.0, "relevance": 1.0, "consensus": 1.0}]

        # Embed query and all responses
        q_vec = self._embed(query)

        response_vecs = []
        scored = []
        for model_id, response in candidates:
            r_vec = self._embed(response)
            response_vecs.append(r_vec)

            # Relevance = cosine similarity between query and response
            relevance = float(np.dot(q_vec, r_vec))

            # Length score: prefer 50-2000 char responses
            length = len(response)
            if length < 20:
                length_score = 0.3  # too short, probably trivial
            elif length < 100:
                length_score = 0.7  # short but ok
            elif length < 3000:
                length_score = 1.0  # sweet spot
            else:
                length_score = 0.8  # very long, might ramble

            scored.append({
                "model_id": model_id,
                "response": response,
                "relevance": relevance,
                "length_score": length_score,
                "response_vec": r_vec,
            })

        # Consensus: how similar is each response to ALL others?
        for item in scored:
            other_sims = []
            for other in scored:
                if other["model_id"] == item["model_id"]:
                    continue
                sim = float(np.dot(item["response_vec"], other["response_vec"]))
                other_sims.append(sim)
            item["consensus"] = np.mean(other_sims) if other_sims else 0.5

        # Clean up embedding vectors
        for item in scored:
            del item["response_vec"]

        # Final score: weighted combination
        for item in scored:
            item["score"] = (
                0.35 * item["relevance"] +     # how well it answers the query
                0.35 * item["consensus"] +      # how well it agrees with other models
                0.30 * item["length_score"]     # substantive vs trivial
            )

        # Sort by score descending
        scored.sort(key=lambda x: -x["score"])

        return scored

    def pick_best(self, query: str, candidates: list[tuple[str, str]],
                  min_score: float = 0.3) -> tuple[str, str, float]:
        """Pick the best candidate. Returns (model_id, response, score).
        If no candidate meets min_score, returns the highest-scoring anyway.
        """
        if not candidates:
            return ("none", "⚠️ No candidates to evaluate.", 0.0)

        scored = self.score_candidates(query, candidates)
        best = scored[0]
        return (best["model_id"], best["response"], best["score"])
