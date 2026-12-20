# PatrolIQ - Clustering Report

## Geographic hotspot clustering - algorithm comparison

All silhouette scores use the same 20,000-point evaluation sample (DBSCAN: noise points excluded).

| algorithm    | parameters                  |   n_clusters |   coverage |   noise_ratio |   silhouette |   davies_bouldin |   calinski_harabasz | deployable   | selected   |
|:-------------|:----------------------------|-------------:|-----------:|--------------:|-------------:|-----------------:|--------------------:|:-------------|:-----------|
| KMeans       | k=9                         |            9 |      1     |         0     |        0.412 |            0.795 |              278744 | True         | True       |
| DBSCAN       | eps=0.4 km, min_samples=220 |           14 |      0.174 |         0.826 |        0.564 |            0.407 |              691928 | False        | False      |
| Hierarchical | Ward, k=10                  |           10 |      1     |         0     |        0.399 |            0.827 |              274412 | True         | False      |
| GMM          | k=9, full covariance        |            9 |      1     |         0     |        0.227 |            1.261 |              162124 | True         | False      |

**Selected for deployment: KMeans** - the highest silhouette among models that place at least 80% of crimes in a zone (a patrol plan cannot ignore half the city).

Best silhouette achieved: **0.564** (target > 0.5: met).

### K-Means k search

|   n_clusters |   coverage |   noise_ratio |   silhouette |   davies_bouldin |   calinski_harabasz |   k |     inertia |   fit_seconds |
|-------------:|-----------:|--------------:|-------------:|-----------------:|--------------------:|----:|------------:|--------------:|
|            2 |          1 |             0 |        0.544 |            0.66  |              368682 |   2 | 2.40862e+07 |         8.229 |
|            3 |          1 |             0 |        0.417 |            0.908 |              292248 |   3 | 1.74252e+07 |         8.128 |
|            4 |          1 |             0 |        0.363 |            1.04  |              267905 |   4 | 1.36187e+07 |         7.753 |
|            5 |          1 |             0 |        0.378 |            0.932 |              263108 |   5 | 1.08612e+07 |         8.047 |
|            6 |          1 |             0 |        0.395 |            0.861 |              263951 |   6 | 9.01331e+06 |         8.266 |
|            7 |          1 |             0 |        0.408 |            0.829 |              279090 |   7 | 7.29545e+06 |         8.008 |
|            8 |          1 |             0 |        0.408 |            0.825 |              280750 |   8 | 6.32625e+06 |         8.445 |
|            9 |          1 |             0 |        0.412 |            0.795 |              277925 |   9 | 5.64302e+06 |         8.283 |
|           10 |          1 |             0 |        0.409 |            0.785 |              282933 |  10 | 4.96375e+06 |         8.405 |
|           11 |          1 |             0 |        0.401 |            0.8   |              285862 |  11 | 4.46323e+06 |         8.754 |
|           12 |          1 |             0 |        0.403 |            0.789 |              285865 |  12 | 4.0868e+06  |         8.587 |

![elbow](figures/20_kmeans_elbow_silhouette.png)

### DBSCAN parameter grid (60K sample)

|   eps_km |   min_samples |   n_clusters |   noise_ratio |   silhouette |   davies_bouldin |
|---------:|--------------:|-------------:|--------------:|-------------:|-----------------:|
|      0.2 |            40 |          157 |         0.537 |        0.307 |            0.544 |
|      0.2 |            80 |           34 |         0.855 |        0.457 |            0.401 |
|      0.2 |           120 |           12 |         0.925 |        0.591 |            0.289 |
|      0.2 |           160 |            4 |         0.962 |        0.456 |            0.633 |
|      0.2 |           220 |            2 |         0.978 |        0.708 |            0.401 |
|      0.2 |           300 |            1 |         0.989 |      nan     |          nan     |
|      0.3 |            40 |           80 |         0.184 |       -0.415 |            1.096 |
|      0.3 |            80 |           59 |         0.52  |        0.245 |            0.563 |
|      0.3 |           120 |           34 |         0.74  |        0.487 |            0.485 |
|      0.3 |           160 |           14 |         0.867 |        0.502 |            0.381 |
|      0.3 |           220 |            5 |         0.928 |        0.349 |            0.346 |
|      0.3 |           300 |            1 |         0.956 |      nan     |          nan     |
|      0.4 |            40 |           29 |         0.059 |       -0.584 |            0.985 |
|      0.4 |            80 |           36 |         0.244 |       -0.315 |            0.936 |
|      0.4 |           120 |           49 |         0.451 |        0.226 |            0.619 |
|      0.4 |           160 |           28 |         0.625 |        0.427 |            0.532 |
|      0.4 |           220 |           14 |         0.825 |        0.556 |            0.407 |
|      0.4 |           300 |            3 |         0.915 |        0.861 |            0.121 |
|      0.5 |            40 |           15 |         0.027 |       -0.222 |            0.636 |
|      0.5 |            80 |           17 |         0.101 |       -0.485 |            1.077 |
|      0.5 |           120 |           19 |         0.237 |       -0.448 |            1.083 |
|      0.5 |           160 |           22 |         0.385 |       -0.031 |            0.901 |
|      0.5 |           220 |           21 |         0.586 |        0.45  |            0.563 |
|      0.5 |           300 |           14 |         0.775 |        0.506 |            0.567 |

### Hierarchical: nested regions

Rows = the 3 broad regions at the top of the dendrogram, columns = the finer zones they split into (counts from the 10K linkage sample):

| region                            |   Zone 0 |   Zone 1 |   Zone 2 |   Zone 3 |   Zone 4 |   Zone 5 |   Zone 6 |   Zone 7 |   Zone 8 |   Zone 9 |
|:----------------------------------|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|---------:|
| Region 0 (centre 41.754, -87.640) |        0 |        0 |     1274 |        0 |      996 |        0 |     1036 |        0 |      475 |        0 |
| Region 1 (centre 41.863, -87.634) |     1330 |        0 |        0 |        0 |        0 |        0 |        0 |      841 |        0 |        0 |
| Region 2 (centre 41.924, -87.714) |        0 |     1258 |        0 |     1091 |        0 |     1230 |        0 |        0 |        0 |      469 |

![dendrogram](figures/21_dendrogram.png)

## Zone profiles (KMeans)

|   zone | risk_level   |   crimes |   area_km2 |   crimes_per_km2 | top_crime_types                                   |   arrest_rate_pct |   violent_pct | main_districts   |
|-------:|:-------------|---------:|-----------:|-----------------:|:--------------------------------------------------|------------------:|--------------:|:-----------------|
|      0 | High         |   105313 |       47.1 |           2235.9 | Theft (36%), Battery (13%), Criminal Damage (9%)  |              13.2 |          23.9 | 18, 12, 1        |
|      1 | High         |   104429 |       59.2 |           1764.7 | Battery (21%), Theft (16%), Criminal Damage (10%) |              22.1 |          38.3 | 11, 10, 15       |
|      3 | High         |    67276 |       38.5 |           1749.2 | Battery (21%), Theft (15%), Criminal Damage (12%) |              16.4 |          40.7 | 7, 6, 3          |
|      5 | Medium       |    53910 |       41.5 |           1300.4 | Theft (23%), Battery (17%), Criminal Damage (12%) |              12.7 |          32.8 | 2, 9, 1          |
|      4 | Medium       |    57179 |       45.3 |           1261.1 | Battery (21%), Theft (16%), Criminal Damage (13%) |              13   |          39   | 4, 3, 6          |
|      2 | Medium       |    77112 |       64.7 |           1192.4 | Theft (32%), Battery (16%), Criminal Damage (10%) |              12.7 |          27.3 | 19, 24, 20       |
|      6 | Low          |    47527 |       70.4 |            675.1 | Theft (19%), Battery (19%), Criminal Damage (11%) |              14.8 |          34.5 | 8, 9, 7          |
|      8 | Low          |    41450 |       82.7 |            501   | Battery (19%), Theft (18%), Criminal Damage (13%) |              16   |          35.3 | 5, 22, 4         |
|      7 | Low          |    41837 |      124.7 |            335.5 | Theft (23%), Battery (17%), Criminal Damage (10%) |              15.1 |          28.9 | 16, 25, 17       |

![risk](figures/23_risk_zones.png)

![KMeans](figures/22_zones_kmeans.png)
![DBSCAN](figures/22_zones_dbscan.png)
![Hierarchical](figures/22_zones_hierarchical.png)
![GMM](figures/22_zones_gmm.png)

## Temporal pattern clustering

|   k |   inertia |   silhouette |   davies_bouldin |
|----:|----------:|-------------:|-----------------:|
|   3 |    931570 |        0.358 |            1.132 |
|   4 |    700545 |        0.369 |            0.921 |
|   5 |    558727 |        0.402 |            0.991 |
|   6 |    454172 |        0.426 |            0.82  |

|   cluster | pattern                          |   crimes |   share_pct | peak_hours          |   weekend_pct | top_months    | top_crime_types                 |   violent_pct |   arrest_rate_pct |
|----------:|:---------------------------------|---------:|------------:|:--------------------|--------------:|:--------------|:--------------------------------|--------------:|------------------:|
|         0 | Weekday Afternoon / Evening Rush |   157477 |        26.4 | 15:00, 16:00, 17:00 |             0 | Jul, Oct, Sep | Theft, Battery, Assault         |          32.1 |              16.4 |
|         1 | Weekday Morning-Midday           |   133694 |        22.4 | 12:00, 11:00, 10:00 |             0 | Jul, Oct, Sep | Theft, Battery, Criminal Damage |          28.9 |              13.3 |
|         2 | Weekday Evening / Night          |   132926 |        22.3 | 00:00, 20:00, 21:00 |             0 | Jul, Aug, Sep | Battery, Theft, Criminal Damage |          34.2 |              16.1 |
|         3 | Weekend Afternoon / Evening      |    95603 |        16   | 12:00, 17:00, 18:00 |           100 | Aug, Nov, Oct | Theft, Battery, Assault         |          34.4 |              16.6 |
|         4 | Weekend Evening / Night          |    76333 |        12.8 | 00:00, 22:00, 01:00 |           100 | Aug, Jul, Sep | Battery, Theft, Criminal Damage |          38.1 |              14.5 |

![temporal](figures/24_temporal_clusters.png)

### Crime-type temporal profiles (k=5, silhouette 0.428)

|   profile | label                          | crime_types                                                                                                                                      |   n_types |   night_share_pct |   weekend_pct |
|----------:|:-------------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------|----------:|------------------:|--------------:|
|         0 | Late-night crimes (peak 22:00) | Arson, Battery, Burglary, Concealed Carry License Violation, Criminal Damage, Criminal Sexual Assault, Homicide, Motor Vehicle Theft, Robbery    |         9 |              47.8 |          31.8 |
|         1 | Daytime crimes (peak 12:00)    | Assault, Criminal Trespass, Deceptive Practice, Intimidation, Narcotics, Offense Involving Children, Other Offense, Sex Offense, Stalking, Theft |        10 |              24.3 |          25.5 |
|         2 | Late-night crimes (peak 21:00) | Liquor Law Violation                                                                                                                             |         1 |              50.4 |          29.1 |
|         3 | Evening crimes (peak 20:00)    | Prostitution                                                                                                                                     |         1 |              70   |          11.7 |
|         4 | Evening crimes (peak 19:00)    | Interference With Public Officer, Public Peace Violation, Weapons Violation                                                                      |         3 |              42.6 |          31.7 |

### Peak danger times - violent crimes (excluding 00:00 date-only records)

| day       |   hour |   crimes |
|:----------|-------:|---------:|
| Sunday    |      1 |     1869 |
| Saturday  |     23 |     1806 |
| Sunday    |      2 |     1743 |
| Thursday  |     15 |     1703 |
| Friday    |     15 |     1685 |
| Saturday  |     22 |     1660 |
| Friday    |     23 |     1653 |
| Tuesday   |     15 |     1639 |
| Wednesday |     15 |     1629 |
| Saturday  |     21 |     1616 |