# Buying & Planning Agentic AI - Architecture

```mermaid
flowchart TD
    U[User] --> UI[Gradio UI\n`gradio_ui.py`]
    UI -->|query + recent chat history| G[LangGraph Orchestrator\n`supply_planning_graph` in `graph.py`]

    subgraph Graph["Workflow Nodes (`graph.py`)"]
      R[Router Node\n`classify_intent()`]
      C[Context Injection Node\n`inject_context_node()`]
      D[Demand Agent Node]
      S[Size Curve Agent Node]
      P[Price Optimization Agent Node]
      CR[Customer Review Agent Node]
      GA[General Agent Node]
      DBN[Save-to-DB Node]
    end

    G --> R
    R --> C

    C -->|intent: demand_forecast| D
    C -->|intent: size_curve| S
    C -->|intent: price_optimization| P
    C -->|intent: customer_review| CR
    C -->|intent: general| GA

    D --> DBN
    S --> DBN
    P --> DBN
    CR --> DBN
    GA --> DBN

    subgraph LLM["LLM Services (OpenAI)"]
      O1[Intent Classification\nJSON response]
      O2[Specialized Agent Completions]
      O3[General Assistant Completion]
      OE[Embeddings API]
    end

    R --> O1
    D --> O2
    S --> O2
    P --> O2
    CR --> O2
    GA --> O3

    subgraph RAG["RAG Layer (`rag.py`)"]
      RS[RAG System\n`RAGSystem`]
      VS[FAISS Vector Store\n`data/faiss_index`]
      DOCS[Supply Planning Docs / Samples]
    end

    C -->|retrieve context| RS
    RS --> VS
    DOCS --> RS
    RS --> OE

    subgraph Persist["Persistence (`db.py`)"]
      SQL[(SQLite\n`data/adidas_supply.db`)]
      DM[DatabaseManager\nthread-local connection]
    end

    DBN --> DM
    DM --> SQL
    UI -->|View Full History| DM

    subgraph Obs["Observability"]
      LS[LangSmith Tracing\n`@traceable`]
    end

    R --> LS
    C --> LS
    D --> LS
    S --> LS
    P --> LS
    CR --> LS
    GA --> LS
    DBN --> LS
```

## Runtime Flow

1. User sends a question in the Gradio UI.
2. UI builds short conversation context (last ~3 exchanges) and calls the LangGraph workflow.
3. Router classifies intent (`demand_forecast`, `size_curve`, `price_optimization`, `customer_review`, `general`).
4. Context injector queries RAG (FAISS + embeddings) and builds `rag_context`.
5. Workflow routes to the matching specialized agent (or general assistant), all using OpenAI chat completions.
6. Response, intent metadata, and usage are saved to SQLite via `DatabaseManager`.
7. UI returns formatted response and can load full session history from DB.
```
