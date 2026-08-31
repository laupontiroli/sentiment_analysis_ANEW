import pandas as pd


anew = pd.read_csv("././data/anew.csv")
anew["term"] = anew["term"].str.lower()
anew_dict = dict(zip(anew["term"], anew["pleasure"]))

def score_text(text, lexicon):
    words = text.split()
    matched = [lexicon[w] for w in words if w in lexicon]
    if not matched:
        return pd.Series({"valence_score": None, "coverage": 0.0, "matched_words": 0})
    return pd.Series({
        "valence_score": sum(matched) / len(matched),
        "coverage": len(matched) / len(words),
        "matched_words": len(matched),
    })

# --- Score na base isolada (review por review) ---
db_isolated = pd.read_csv("././data/reviews_isolated.csv")
db_isolated = db_isolated.join(db_isolated["full_review"].apply(lambda t: score_text(t, anew_dict)))

score_isolated_by_category = (
    db_isolated.dropna(subset=["valence_score"])
    .groupby("categories")
    .agg(
        mean_valence=("valence_score", "mean"),
        avg_real_rating=("reviews.rating", "mean"),
        n_reviews=("id", "count"),
        mean_coverage=("coverage", "mean"),
    )
    .reset_index()
)
score_isolated_by_category.to_csv("././data/score_isolated_by_category.csv", index=False)

# --- Score na base concatenada (texto único por categoria) ---
db_aggregated = pd.read_csv("././data/reviews_aggregated.csv")
db_aggregated = db_aggregated.join(db_aggregated["full_review"].apply(lambda t: score_text(t, anew_dict)))
db_aggregated.to_csv("././data/score_aggregated_by_category.csv", index=False)

print("Scores calculados e salvos.")