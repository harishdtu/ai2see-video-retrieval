# Semantic video retrieval with CLIP

How can a text description locate a moment in a video, and what evidence would justify returning that moment?

**Stage 0** covers the [research notes](docs/RESEARCH.md). They explain the training objective, how to turn it into a search score, and where frame similarity can mislead. No installation, model weights or video files are needed to review this checkpoint.

The diagram shows the proposed baseline. Implementation and measurements are pending.

```mermaid
flowchart LR
    V[Local video] --> F[Timestamped frames] --> I[Image encoder] --> X[Unit vectors with source and time]
    Q[Text query] --> T[Text encoder] --> Y[Unit vector]
    X --> S[Cosine ranking]
    Y --> S
    S --> R[Candidate moments]
```

Keep authorized inputs under the ignored `data/` directory and derived files under `artifacts/`. Review staged paths before publishing. Git ignore rules cannot guarantee confidentiality.
