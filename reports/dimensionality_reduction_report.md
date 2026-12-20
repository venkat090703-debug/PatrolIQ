# PatrolIQ - Dimensionality Reduction Report

## PCA (25 standardised features, all crimes)

- PC1 explains 14.0%, PC1+PC2 24.6%, PC1-PC3 33.2% of the variance.
- 70% of the variance needs **9** components, 80% needs **12**, 90% needs 15 (down from 25 features).
- Why 2-3 components do not reach 70% here: the engineered features describe *independent* aspects of a crime (when, where, what). Time features are almost uncorrelated with location features, so the variance cannot collapse onto 2-3 axes. The only strongly correlated blocks are the location codes (district / ward / community area / latitude) and the crime-type block (severity / violent / domestic) - which is exactly what PC1-PC3 capture.
- **Top 5 features driving crime patterns:** is_night, hour_cos, crime_severity_score, hour, is_violent
- **Importance by feature group:** time 44.9%, location 35.5%, crime type 19.7%

### Reconstruction error (MSE, standardised units)

| components | MSE |
|---:|---:|
| 2 | 0.754 |
| 3 | 0.668 |
| 5 | 0.518 |
| 9 | 0.287 |
| 12 | 0.170 |
| 10 | 0.246 |
| 15 | 0.089 |

### Feature importance (all features)

|                      |   importance % |
|:---------------------|---------------:|
| is_night             |           5.88 |
| hour_cos             |           5.72 |
| crime_severity_score |           5.2  |
| hour                 |           5.17 |
| is_violent           |           5.16 |
| hour_sin             |           4.96 |
| dist_downtown_km     |           4.78 |
| longitude            |           4.72 |
| day_of_week_num      |           4.5  |
| is_weekend           |           4.42 |
| cell_crime_log       |           4.29 |
| district             |           4.27 |
| domestic             |           4.2  |
| community_area       |           4.1  |
| dow_sin              |           4.07 |
| latitude             |           4.03 |
| ward                 |           3.61 |
| month                |           3.1  |
| district_cluster     |           2.98 |
| month_sin            |           2.91 |
| dow_cos              |           2.77 |
| location_group_code  |           2.68 |
| primary_type_freq    |           2.68 |
| arrest               |           2.43 |
| month_cos            |           1.37 |

![scree](figures/30_pca_scree.png)
![importance](figures/31_pca_feature_importance.png)
![loadings](figures/32_pca_loadings.png)
![pca scatter](figures/33_pca_scatter.png)

## t-SNE

|   perplexity |   kl_divergence |   trustworthiness |   silhouette_geo_zones_2d |   fit_seconds |
|-------------:|----------------:|------------------:|--------------------------:|--------------:|
|           30 |           1.798 |             0.979 |                    -0.058 |        43.909 |
|           50 |           1.82  |             0.979 |                    -0.05  |        52.078 |

Selected perplexity: 50 (higher trustworthiness = local neighbourhoods better preserved).

![tsne](figures/34_tsne_embeddings.png)

## UMAP

Trustworthiness 0.971 on 30,000 crimes, fitted in 34s.

![umap](figures/34_umap_embeddings.png)