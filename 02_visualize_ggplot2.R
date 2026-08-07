# Step 2 — R: visualization with ggplot2, reading Python's exported CSVs.
#
# R rebuilds the dendrogram independently via hclust() rather than importing
# scipy's linkage matrix directly -- translating scipy's linkage-matrix
# format into R's hclust "merge" format is not a straightforward 1:1 mapping,
# and re-running the same algorithm (Ward's minimum variance, Euclidean
# distance) on the same standardized data is both simpler and self-verifying:
# if the two independently-computed dendrograms don't agree, that's a sign
# something upstream is wrong.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dendextend)
  library(ggdendro)
})

dat <- read.csv("data/clustering_export.csv")
sil <- read.csv("data/silhouette_export.csv")

z_cols <- grep("^z_", names(dat), value = TRUE)
Z <- as.matrix(dat[, z_cols])
rownames(Z) <- paste0("s", seq_len(nrow(Z)))

# ---------------------------------------------------------------------------
# Plot 1: dendrogram, branches colored by the k = 3 cut.
# IMPORTANT: method = "ward.D2", not "ward.D" -- ward.D2 implements Ward's
# (1963) criterion correctly on Euclidean distances and is what matches
# scipy's linkage(..., method = "ward"). ward.D operates on the distances
# as if they were already squared, which silently changes the merge
# structure.
# ---------------------------------------------------------------------------
hc <- hclust(dist(Z, method = "euclidean"), method = "ward.D2")

# Cross-check: does R's independently-computed dendrogram agree with the
# cluster labels Python assigned? A simple contingency table is enough --
# perfect agreement (mod arbitrary label numbering) shows up as one nonzero
# cell per row/column.
r_clusters_k3 <- cutree(hc, k = 3)
cat("Contingency table, R's own k=3 cut vs. Python's exported cluster_full:\n")
print(table(R_recut = r_clusters_k3, Python_export = dat$cluster_full))

dend <- as.dendrogram(hc)
dend <- color_branches(dend, k = 3)
ggd <- as.ggdend(dend)

p_dendro <- ggplot(ggd) +
  theme_dendro() +
  labs(title = "Ward hierarchical clustering (7 standardized features)",
       subtitle = "Branches colored at the k = 3 cut; computed independently in R via hclust()")

ggsave("dendrogram.png", p_dendro, width = 9, height = 4.5, dpi = 150)

# ---------------------------------------------------------------------------
# Plot 2: PCA scatter, colored by assigned cluster, faceted by ground truth.
# This is the recovery-check plot: if clustering worked well, each facet
# panel (true cluster) should be visually dominated by one color (assigned
# cluster).
# ---------------------------------------------------------------------------
dat$cluster_full_f <- factor(dat$cluster_full, labels = paste("Assigned:", 1:3))
dat$true_cluster_f <- factor(dat$true_cluster, labels = paste("True cluster", 1:3))

p_scatter <- ggplot(dat, aes(x = pc1, y = pc2, color = cluster_full_f)) +
  geom_point(alpha = 0.75, size = 2) +
  facet_wrap(~ true_cluster_f) +
  labs(title = "Cluster recovery in PCA space",
       subtitle = "Each panel = one true subgroup; color = cluster Ward's method actually assigned",
       x = "PC1", y = "PC2", color = "Assigned\ncluster") +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

ggsave("pca_scatter.png", p_scatter, width = 9, height = 3.8, dpi = 150)

# ---------------------------------------------------------------------------
# Plot 3: silhouette score vs. k, both feature scenarios overlaid.
# ---------------------------------------------------------------------------
p_sil <- ggplot(sil, aes(x = k, y = silhouette, color = scenario)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.2) +
  scale_x_continuous(breaks = sil$k) +
  labs(title = "Silhouette score by number of clusters",
       subtitle = "Higher = better-separated clusters; compares full feature set vs. signal-only",
       x = "k (number of clusters)", y = "Mean silhouette width", color = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

ggsave("silhouette_curve.png", p_sil, width = 7, height = 4.5, dpi = 150)

cat("\nSaved: dendrogram.png, pca_scatter.png, silhouette_curve.png\n")
