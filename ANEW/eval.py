import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

isolated = pd.read_csv("././data/score_isolated_by_category.csv")
aggregated = pd.read_csv("././data/score_aggregated_by_category.csv")

comparison = isolated.merge(
    aggregated[["categories", "valence_score", "avg_rating"]],
    on="categories",
).rename(columns={"valence_score": "valence_score_aggregated"})

# --- Pontos neutros de cada escala ---
ANEW_MIN, ANEW_MAX = 1, 100
ANEW_MID = (ANEW_MIN + ANEW_MAX) / 2

RATING_MIN, RATING_MAX = 0, 5
RATING_MID = (RATING_MIN + RATING_MAX) / 2

def label_sentiment(value):
    return "POSITIVO" if value >= ANEW_MID else "NEGATIVO"

# ============================================================
# 1) Top 5 categorias — só lista
# ============================================================
top5_isolated = comparison.sort_values("mean_valence", ascending=False).head(5)
top5_aggregated = comparison.sort_values("valence_score_aggregated", ascending=False).head(5)

lines = ["=== Top 5 categorias — reviews isoladas ==="]
for _, row in top5_isolated.iterrows():
    lines.append(f"{row['categories']}: {row['mean_valence']:.2f} ({label_sentiment(row['mean_valence'])})")
lines.append("")
lines.append("=== Top 5 categorias — reviews concatenadas ===")
for _, row in top5_aggregated.iterrows():
    lines.append(f"{row['categories']}: {row['valence_score_aggregated']:.2f} ({label_sentiment(row['valence_score_aggregated'])})")

top5_report = "\n".join(lines)
print(top5_report)
with open("./output/top5_categories.txt", "w") as f:
    f.write(top5_report)

# ============================================================
# 2) <<< AQUI ENTRA O BLOCO NOVO — "o que de fato mudou" >>>
# ============================================================
comparison["rank_isolated"] = comparison["mean_valence"].rank(ascending=False, method="min")
comparison["rank_aggregated"] = comparison["valence_score_aggregated"].rank(ascending=False, method="min")
comparison["rank_change"] = comparison["rank_isolated"] - comparison["rank_aggregated"]

comparison["score_diff"] = comparison["valence_score_aggregated"] - comparison["mean_valence"]

comparison["label_isolated"] = comparison["mean_valence"].apply(label_sentiment)
comparison["label_aggregated"] = comparison["valence_score_aggregated"].apply(label_sentiment)
comparison["sign_flipped"] = comparison["label_isolated"] != comparison["label_aggregated"]

biggest_movers = comparison.reindex(
    comparison["rank_change"].abs().sort_values(ascending=False).index
).head(10)

flipped = comparison[comparison["sign_flipped"]]

biggest_score_diff = comparison.reindex(
    comparison["score_diff"].abs().sort_values(ascending=False).index
).head(10)

lines_diff = ["=== Categorias com maior mudança de posição no ranking (isolado -> concatenado) ==="]
for _, row in biggest_movers.iterrows():
    lines_diff.append(
        f"{row['categories']}: rank {int(row['rank_isolated'])} -> {int(row['rank_aggregated'])} "
        f"(Δ={int(row['rank_change'])}) | score {row['mean_valence']:.2f} -> {row['valence_score_aggregated']:.2f}"
    )

lines_diff.append("")
lines_diff.append("=== Categorias com maior diferença absoluta de score ===")
for _, row in biggest_score_diff.iterrows():
    lines_diff.append(
        f"{row['categories']}: {row['mean_valence']:.2f} -> {row['valence_score_aggregated']:.2f} "
        f"(Δ={row['score_diff']:.2f})"
    )

lines_diff.append("")
if len(flipped) > 0:
    lines_diff.append(f"=== Categorias onde o SINAL mudou ({len(flipped)} no total) ===")
    for _, row in flipped.iterrows():
        lines_diff.append(
            f"{row['categories']}: {row['label_isolated']} (isolado) -> {row['label_aggregated']} (concatenado)"
        )
else:
    lines_diff.append("=== Nenhuma categoria mudou de sinal (positivo/negativo) entre os dois métodos ===")

diff_report = "\n".join(lines_diff)
print(diff_report)
with open("./output/differences_report.txt", "w") as f:
    f.write(diff_report)

# ============================================================
# 3) Gráficos (isolado vs. concatenado, e vs. nota real) — como já estavam
# ============================================================
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(comparison["mean_valence"], comparison["valence_score_aggregated"])
lims = [comparison[["mean_valence", "valence_score_aggregated"]].min().min(),
        comparison[["mean_valence", "valence_score_aggregated"]].max().max()]
ax.plot(lims, lims, linestyle="--", color="gray", label="y = x")
ax.set_xlabel("Score (isolado)")
ax.set_ylabel("Score (concatenado)")
ax.set_title("Isolado vs. Concatenado por categoria")
ax.legend()
plt.tight_layout()
plt.savefig("././output/isolated_vs_aggregated.png")
plt.close(fig)

corr_isolated, _ = spearmanr(comparison["mean_valence"], comparison["avg_real_rating"])
corr_aggregated, _ = spearmanr(comparison["valence_score_aggregated"], comparison["avg_rating"])
print(f"Spearman (isolado vs. nota real): {corr_isolated:.3f}")
print(f"Spearman (concatenado vs. nota real): {corr_aggregated:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(comparison["avg_real_rating"], comparison["mean_valence"])
axes[0].axhline(ANEW_MID, color="red", linestyle=":", linewidth=1, label="Neutro (ANEW)")
axes[0].axvline(RATING_MID, color="blue", linestyle=":", linewidth=1, label="Neutro (Rating)")
axes[0].set_xlabel("Nota real média")
axes[0].set_ylabel("Score de valência (isolado)")
axes[0].set_title(f"Isolado vs. Nota Real (ρ={corr_isolated:.2f})")
axes[0].legend()

axes[1].scatter(comparison["avg_rating"], comparison["valence_score_aggregated"])
axes[1].axhline(ANEW_MID, color="red", linestyle=":", linewidth=1, label="Neutro (ANEW)")
axes[1].axvline(RATING_MID, color="blue", linestyle=":", linewidth=1, label="Neutro (Rating)")
axes[1].set_xlabel("Nota real média")
axes[1].set_ylabel("Score de valência (concatenado)")
axes[1].set_title(f"Concatenado vs. Nota Real (ρ={corr_aggregated:.2f})")
axes[1].legend()
plt.tight_layout()
plt.savefig("././output/comparison_with_real_rating.png")
plt.close(fig)

print("Gráficos e relatórios salvos em ./output/")