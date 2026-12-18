# Benchmark results (test window)

- Data: synthetic retail, seed 42; 170,438 events, 5,000 users, 2,000 items
- Windows: train 102,533 events | val 32,714 (14 d) | test 35,191 (14 d)
- Test users evaluated: 4,767 (repeat purchases counted as relevant)
- Candidate pool: top-100 from HNSW; 87.9% of users have ≥1 relevant item in the pool
- Reranker: catboost (YetiRank), trained on val-window candidates only

## Ranking quality @ 10 (mean over users, 95% bootstrap CI)

| System                                         | NDCG@10                 | MAP@10                  | HitRate@10              |   Recall@10 |   Recall@50 |   Recall@100 |
|:-----------------------------------------------|:------------------------|:------------------------|:------------------------|------------:|------------:|-------------:|
| Popularity baseline                            | 0.1440 [0.1390, 0.1488] | 0.0761 [0.0726, 0.0797] | 0.5467 [0.5324, 0.5603] |      0.1461 |      0.3008 |       0.4128 |
| Two-Tower retrieval (HNSW)                     | 0.2409 [0.2342, 0.2473] | 0.1461 [0.1407, 0.1513] | 0.6736 [0.6593, 0.6874] |      0.2192 |      0.396  |       0.4894 |
| Two-stage + CatBoost reranker, no Semantic IDs | 0.2508 [0.2442, 0.2575] | 0.1535 [0.1480, 0.1584] | 0.6839 [0.6694, 0.6973] |      0.2269 |      0.4061 |       0.4894 |
| Two-stage + reranker with Semantic IDs         | 0.2519 [0.2452, 0.2584] | 0.1547 [0.1491, 0.1598] | 0.6864 [0.6727, 0.6996] |      0.2275 |      0.406  |       0.4894 |

## Paired differences (mean over the same users, 95% bootstrap CI)

| Comparison                          | ΔNDCG@10                 | ΔMAP@10                 | ΔHitRate@10              |
|:------------------------------------|:-------------------------|:------------------------|:-------------------------|
| Two-Tower − Popularity              | 0.0970 [0.0921, 0.1015]  | 0.0700 [0.0662, 0.0741] | 0.1269 [0.1158, 0.1378]  |
| Reranker (+SID) − Two-Tower         | 0.0110 [0.0090, 0.0130]  | 0.0086 [0.0070, 0.0102] | 0.0128 [0.0071, 0.0183]  |
| Reranker (+SID) − Reranker (no SID) | 0.0011 [-0.0001, 0.0025] | 0.0012 [0.0000, 0.0023] | 0.0025 [-0.0008, 0.0061] |

## Stage-1 ANN indices (val window, single-query latency, 1 thread)

| index   |   build_s |   ann_recall@50 |   ann_recall@100 |   recall@50 |   recall@100 |   p50_ms |   p95_ms |   p99_ms |
|:--------|----------:|----------------:|-----------------:|------------:|-------------:|---------:|---------:|---------:|
| flat    |    0.0001 |          1      |           1      |      0.4089 |       0.5088 |   0.0255 |   0.0326 |   0.041  |
| hnsw    |    0.0765 |          0.9848 |           0.97   |      0.4081 |       0.508  |   0.0436 |   0.0511 |   0.0589 |
| ivf     |    0.0009 |          0.8212 |           0.8088 |      0.3651 |       0.4492 |   0.0111 |   0.0138 |   0.0155 |

## RQ-VAE Semantic IDs

|                           |    value |
|:--------------------------|---------:|
| relative_recon_error      |   0.1312 |
| utilization_l1            |   1      |
| perplexity_l1             | 177.767  |
| utilization_l2            |   1      |
| perplexity_l2             | 223.987  |
| utilization_l3            |   1      |
| perplexity_l3             | 232.528  |
| unique_id_fraction        |   0.9995 |
| collision_rate            |   0.001  |
| max_bucket_size           |   2      |
| nmi_level1_vs_category    |   0.7844 |
| purity_level1_vs_category |   0.9845 |

## Reranker top-10 feature importances (with Semantic IDs)

|                 |   importance |
|:----------------|-------------:|
| ret_rank        |       0.2632 |
| u_cat_affinity  |       0.1243 |
| ret_score_gap   |       0.1096 |
| i_pop_7d        |       0.099  |
| i_age_days      |       0.0952 |
| u_sid_1_share   |       0.0564 |
| i_pop_30d       |       0.0245 |
| i_cat_pop_share |       0.024  |
| u_sid_12_share  |       0.0228 |
| i_pop_rank_pct  |       0.0207 |
