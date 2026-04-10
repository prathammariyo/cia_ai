# GD Evaluator — AI + ML Powered Group Discussion Analyzer

Evaluate candidates in a Group Discussion using real ML models.
Scores every speaker across 7 dimensions, clusters them into roles,
generates AI narratives, and produces segregated results.

---

## Quick Start

### Backend
```bash
cd backend
pip install flask flask-cors scikit-learn numpy scipy
python app.py
```
Server runs at **http://localhost:5000**

### Frontend
Open `frontend/index.html` in your browser. No build step needed.

---

## ML Models Used

| Model | Purpose |
|-------|---------|
| **TF-IDF** (scikit-learn) | Vocabulary uniqueness per speaker |
| **SVD / LSA** (TruncatedSVD) | Topic breadth / diversity |
| **Cosine Similarity** | Semantic alignment to group centroid |
| **K-Means Clustering** | Role assignment (Innovator/Analyst/Collaborator/Follower) |
| **Percentile Scoring** (scipy) | Comparative ranking |
| **Rule-based NLP** | Sentiment, leadership detection, critical thinking |

---

## Scoring Dimensions (Weighted)

| Dimension | Weight | How it's measured |
|-----------|--------|-------------------|
| Communication | 20% | Avg words/utt + vocab richness + filler ratio |
| Content | 20% | TF-IDF score + LSA topic diversity |
| Leadership | 15% | Regex pattern detection (summarizing, steering) |
| Critical Thinking | 15% | Counter-argument and evidence patterns |
| Collaboration | 10% | Reference-to-others patterns |
| Confidence | 10% | Participation + word complexity + low filler |
| Uniqueness | 10% | TF-IDF unique contribution score |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| GET | `/api/evaluate?session=gd-001` | Full ML evaluation |
| GET | `/api/narrative?session=gd-001` | AI narrative report |
| GET | `/api/sessions` | List sessions |
| POST | `/api/sessions` | Create session `{session_id, topic}` |
| GET | `/api/utterances?session=gd-001` | Get all utterances |
| POST | `/api/utterance` | Add utterance `{speaker, text, session}` |
| DELETE | `/api/utterance/<id>` | Delete utterance |
| PUT | `/api/sessions/<id>` | Update topic |
| POST | `/api/sessions/<id>/clear` | Clear session |
| POST | `/api/test/sentiment` | Test sentiment on text |

---

## Optional: Claude AI Narrative

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python app.py
```

Without the key, a rule-based engine generates the narrative automatically.

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Frontend | Vanilla HTML/CSS/JS + Chart.js |
| Backend | Python 3.9+ / Flask |
| ML | scikit-learn, numpy, scipy |
| NLP | Custom rule-based (no heavy models needed) |
| AI (optional) | Anthropic Claude Sonnet |
