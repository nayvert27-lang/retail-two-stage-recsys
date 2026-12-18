# Архитектура

Двухстадийный пайплайн рекомендаций для ритейла: **Candidate Generation (Two-Tower + Faiss HNSW)** →
**Reranking (GBDT)**, где Semantic IDs на основе RQ-VAE дают реранкеру дополнительные категориальные
признаки. Все стадии разделены по времени так, чтобы информация из будущего не попадала ни в обучение,
ни в признаки.

## Общая схема

```mermaid
flowchart LR
    subgraph DATA["Временное разбиение (глобальный таймстемп)"]
        TR["train<br/>ts < val_start"] --> VA["val<br/>val_start ≤ ts < test_start"] --> TE["test<br/>ts ≥ test_start"]
    end

    TR -->|"in-batch InfoNCE + logQ"| TT["Two-Tower<br/>(user tower / item tower)"]
    TT -->|эмбеддинги товаров| RQ["RQ-VAE<br/>3 уровня × 256 кодов"]
    RQ -->|"Semantic IDs [c1,c2,c3]"| SID["sid_1 · sid_12 · sid_123"]
    TT -->|эмбеддинги товаров| IDX["Faiss HNSW индекс"]

    VA -->|"пользователи + история < val_start"| IDX
    IDX -->|"top-100 кандидатов"| FS["Feature store<br/>user · item · cross · SID affinity<br/>(as-of val_start)"]
    SID --> FS
    FS -->|"лейблы = таргеты val-окна"| RR["CatBoost YetiRank<br/>(или LightGBM lambdarank)"]

    TE -->|"пользователи + история < test_start"| IDX
    IDX -->|"top-100 кандидатов"| FS2["Feature store<br/>(as-of test_start)"]
    SID --> FS2
    FS2 --> RR
    RR -->|"top-10"| OUT["NDCG@10 · MAP@10 · HitRate@10"]
```

## Стадии и модули

| Стадия | Модуль | Назначение |
|---|---|---|
| Данные | `data/synthetic.py`, `data/split.py`, `data/features.py` | синтетический ритейл-лог, строгий temporal split, point-in-time признаки |
| Two-Tower | `models/two_tower.py`, `data/datasets.py` | user tower (история, категории, dense) и item tower; in-batch negatives, InfoNCE с температурой |
| ANN | `retrieval/index.py`, `retrieval/candidates.py` | Faiss flat / HNSW / IVF, генерация top-K кандидатов |
| Semantic IDs | `models/rq_vae.py` | RQ-VAE: эмбеддинг товара → кортеж `[c1, c2, c3]` |
| Reranker | `models/reranker.py` | `FeatureStore` и обёртка над CatBoost YetiRank / LightGBM lambdarank |
| Оценка | `pipelines/evaluate.py`, `eval/` | NDCG@K, MAP@K, HitRate@K, Recall@K, bootstrap-ДИ |
| Serving | `serving/` | FastAPI `/health`, `/recommend` |

## Поток обучения

1. **Two-Tower** обучается только на `train` (in-batch negatives, L2-нормализованные эмбеддинги,
   температура, маскирование false negatives, logQ correction).
2. Эмбеддинги товаров строятся один раз и индексируются в Faiss (`IndexHNSWFlat`).
3. **RQ-VAE** квантует эмбеддинги товаров в Semantic IDs (k-means инициализация, commitment loss,
   dead-code resets). Метрики: ошибка реконструкции, utilization и perplexity кодбуков, NMI с категорией.
4. **Reranker** обучается на кандидатах `val`, полученных от retriever, обученного только на `train`;
   признаки считаются `as_of=val_start`, лейблы берутся из val-окна. Для early stopping отложена
   часть val-пользователей.
5. **Оценка** на `test`: retriever заморожен, история и признаки обновляются до `as_of=test_start`.
   Сравниваются Popularity baseline, Two-Tower, reranker без Semantic IDs и reranker с Semantic IDs.

## Принципы против утечек

- Разбиение только по времени; порядок строк не влияет на результат.
- Каждый билдер признаков принимает `as_of` и использует только события с `ts < as_of`.
- История в обучающем примере Two-Tower строго предшествует событию-лейблу.
- Reranker никогда не обучается на кандидатах, сгенерированных на данных, которые видел retriever.

## Serving

```mermaid
flowchart LR
    REQ["GET /recommend?user_id&k"] --> HIST{"есть история?"}
    HIST -- нет --> POP["Popularity (Cold Start)"]
    HIST -- да --> UT["User tower"]
    UT --> ANN["Faiss HNSW → top-100"]
    ANN --> FEAT["FeatureStore.build"]
    FEAT --> GBDT["GBDT reranker"]
    GBDT --> RESP["top-k + Semantic ID"]
    POP --> RESP
```

Сервис работает со снимком данных, зафиксированным при старте (`as_of = последнее событие + 1`);
онлайн-обновления признаков нет.
