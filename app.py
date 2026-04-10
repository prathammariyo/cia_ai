"""
╔══════════════════════════════════════════════════════════════════════╗
║   GD EVALUATOR — ML-Powered Group Discussion Analyzer               ║
║   Backend API  ·  Flask + scikit-learn + NLP                        ║
║                                                                      ║
║   Install:                                                           ║
║     pip install flask flask-cors scikit-learn numpy scipy           ║
║                                                                      ║
║   Optional (Claude AI):                                              ║
║     pip install anthropic                                            ║
║     export ANTHROPIC_API_KEY=sk-ant-...                              ║
║                                                                      ║
║   Run:  python app.py                                                ║
╚══════════════════════════════════════════════════════════════════════╝
"""

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import json, re, os, uuid, math
from datetime import datetime
from collections import defaultdict

# ── scikit-learn ML imports ──────────────────────────────────────────
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import percentileofscore

# ────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
app.config["JSON_SORT_KEYS"] = False

# ════════════════════════════════════════════════════════════════════
# IN-MEMORY STORE  (replace with SQLite/Postgres for production)
# ════════════════════════════════════════════════════════════════════

SESSIONS: dict = {
    "gd-001": {
        "topic": "Should AI replace human jobs in the next decade?",
        "created_at": "2024-01-01T10:00:00Z",
        "speakers": {
            "Arjun":  {"color": "#4f8ef7"},
            "Priya":  {"color": "#3ecf8e"},
            "Rahul":  {"color": "#f5a623"},
            "Sneha":  {"color": "#e879a8"},
            "Vikram": {"color": "#a78bfa"},
        },
        "utterances": [
            {"id": str(uuid.uuid4()), "speaker": "Arjun",  "text": "AI will definitely automate most jobs. We have already seen manufacturing jobs disappear. The next wave will hit white-collar professionals hard.",                 "ts": "2024-01-01T10:01:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Priya",  "text": "I agree automation is coming but the question is whether it creates new jobs. History shows every industrial revolution created more employment than it destroyed.",  "ts": "2024-01-01T10:02:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Rahul",  "text": "That historical analogy is flawed. Previous revolutions replaced physical labor but AI replaces cognitive work which is fundamentally different.",               "ts": "2024-01-01T10:03:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Sneha",  "text": "We must also consider the social safety nets. Countries like Finland have experimented with universal basic income precisely because they anticipate job displacement.",   "ts": "2024-01-01T10:04:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Vikram", "text": "I am not sure the timeline is accurate. AI is impressive but it still struggles with common sense reasoning and emotional intelligence which most jobs require.",       "ts": "2024-01-01T10:05:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Arjun",  "text": "GPT-4 and Claude already perform at expert level in law, medicine, and coding. The disruption is happening right now not in the future.",                             "ts": "2024-01-01T10:06:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Priya",  "text": "But adoption is slow due to regulation, trust, and integration costs. Most companies are augmenting workers with AI rather than replacing them outright.",             "ts": "2024-01-01T10:07:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Rahul",  "text": "Augmentation today means replacement tomorrow once the cost benefit tips. Companies are profit driven and will always choose lower costs.",                              "ts": "2024-01-01T10:08:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Sneha",  "text": "Governments need proactive policy. Reskilling programs, education reform, and strong labour protection laws can mitigate the worst impacts if we act early.",           "ts": "2024-01-01T10:09:00Z"},
            {"id": str(uuid.uuid4()), "speaker": "Vikram", "text": "Agreed on policy but I think we overestimate AI speed. Regulatory hurdles in healthcare and finance alone will slow adoption by decades.",                              "ts": "2024-01-01T10:10:00Z"},
        ]
    }
}

# ════════════════════════════════════════════════════════════════════
# NLP LEXICONS  (no external NLP library needed)
# ════════════════════════════════════════════════════════════════════

POSITIVE_WORDS = {
    "agree","support","yes","good","great","important","excellent","positive","benefit",
    "growth","strong","correct","effective","perfect","amazing","success","clear","ready",
    "confident","promising","opportunity","innovative","approve","endorse","favor","trust",
    "valuable","productive","useful","helpful","ideal","solid","efficient","better","best",
    "improve","gain","advance","progress","solution","advantage","potential","create"
}
NEGATIVE_WORDS = {
    "not","no","unsure","risk","delay","problem","concern","issue","uncertain","bad",
    "wrong","difficult","disagree","against","hurt","fail","unclear","worry","cost",
    "expensive","slow","doubt","fear","obstacle","challenge","lack","weak","oppose",
    "reject","deny","stop","danger","threat","loss","damage","waste","poor","terrible",
    "flawed","misguided","overestimate","replace","displace","destroy"
}
FILLER_WORDS = {
    "um","uh","like","basically","literally","actually","honestly","you know","i mean",
    "sort of","kind of","right","okay","well","so","just","very","really","thing","stuff"
}
LEADER_PHRASES = [
    r"let me (summarize|conclude|wrap up|point out)",
    r"to (summarize|conclude|sum up)",
    r"i would like to (add|highlight|emphasize)",
    r"(building|adding) on (what|that)",
    r"great point",
    r"to bring (everyone|us) back",
    r"i think we (all|should|can)",
    r"in (my|our) (view|opinion|perspective)",
]
LEADERSHIP_RE = [re.compile(p, re.I) for p in LEADER_PHRASES]

CRITICAL_PHRASES = [
    r"(that|this) (analogy|argument|point) is (flawed|wrong|incorrect|misleading)",
    r"i (disagree|challenge|question)",
    r"however|nevertheless|on the (other|contrary)",
    r"but (consider|think about|remember)",
    r"(evidence|data|research) (shows|suggests|indicates)",
    r"(historically|empirically|statistically)",
]
CRITICAL_RE = [re.compile(p, re.I) for p in CRITICAL_PHRASES]

COLLAB_PHRASES = [
    r"(agree|build|adding) (with|on|to) (what|that|your|their)",
    r"(as|like) .{1,30} (mentioned|said|pointed out)",
    r"(i support|that supports|supporting) .{1,20}",
    r"exactly|precisely|absolutely",
    r"(thank|thanks) (you|for)",
]
COLLAB_RE = [re.compile(p, re.I) for p in COLLAB_PHRASES]

INTENSIFIERS = {"very","extremely","highly","absolutely","completely","totally","strongly","firmly"}
DIMINISHERS  = {"slightly","maybe","perhaps","somewhat","barely","hardly","possibly","might"}
NEGATORS     = {"not","never","no","neither","nor","dont","doesn't","isn't","aren't","wasn't","without"}

# ════════════════════════════════════════════════════════════════════
# CORE NLP FUNCTIONS
# ════════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list:
    return re.findall(r"[a-zA-Z']+", text.lower())

def count_sentences(text: str) -> int:
    return max(1, len(re.findall(r'[.!?]+', text)))

def avg_word_length(text: str) -> float:
    words = [w for w in tokenize(text) if w.isalpha()]
    return round(sum(len(w) for w in words) / max(len(words), 1), 2)

def compute_sentiment(text: str) -> float:
    words = tokenize(text)
    score = 0.0
    for i, w in enumerate(words):
        prev = words[max(0, i-2):i]
        negated = any(p in NEGATORS for p in prev)
        if w in POSITIVE_WORDS:
            val = 1.5 if (i > 0 and words[i-1] in INTENSIFIERS) else \
                  0.5 if (i > 0 and words[i-1] in DIMINISHERS)  else 1.0
            score += -val if negated else val
        elif w in NEGATIVE_WORDS and w not in NEGATORS:
            val = -1.5 if (i > 0 and words[i-1] in INTENSIFIERS) else \
                  -0.5 if (i > 0 and words[i-1] in DIMINISHERS)  else -1.0
            score += -val if negated else val
    return round(score, 2)

def sentiment_label(s: float) -> str:
    if s >  0.5: return "positive"
    if s < -0.5: return "negative"
    return "neutral"

def vocabulary_richness(texts: list) -> float:
    """Type-Token Ratio across all utterances of a speaker."""
    all_words = []
    for t in texts:
        all_words.extend([w for w in tokenize(t) if w.isalpha() and w not in FILLER_WORDS])
    if not all_words: return 0.0
    return round(len(set(all_words)) / len(all_words), 3)

def filler_ratio(text: str) -> float:
    words = tokenize(text)
    if not words: return 0.0
    fillers = sum(1 for w in words if w in FILLER_WORDS)
    return round(fillers / len(words), 3)

def leadership_score(texts: list) -> float:
    score = 0
    for t in texts:
        for pat in LEADERSHIP_RE:
            if pat.search(t): score += 1
    return min(score, len(texts) * 2)

def critical_thinking_score(texts: list) -> float:
    score = 0
    for t in texts:
        for pat in CRITICAL_RE:
            if pat.search(t): score += 1
    return min(score, len(texts) * 2)

def collaboration_score(texts: list) -> float:
    score = 0
    for t in texts:
        for pat in COLLAB_RE:
            if pat.search(t): score += 1
    return min(score, len(texts) * 2)

def interruption_risk(speaker: str, utterances: list) -> float:
    """Proxy: very short responses after another speaker suggest interruption."""
    risk = 0
    for i, u in enumerate(utterances):
        if u["speaker"] == speaker and i > 0:
            prev = utterances[i-1]
            if prev["speaker"] != speaker and len(u["text"].split()) < 10:
                risk += 1
    return risk

def consistency_score(sentiments: list) -> float:
    """Low variance in sentiment = consistent viewpoint."""
    if len(sentiments) < 2: return 1.0
    mean = sum(sentiments) / len(sentiments)
    var  = sum((s - mean)**2 for s in sentiments) / len(sentiments)
    return round(max(0.0, 1.0 - var / 4.0), 3)

# ════════════════════════════════════════════════════════════════════
# ML SCORING ENGINE
# ════════════════════════════════════════════════════════════════════

def ml_tfidf_scores(speaker_texts: dict) -> dict:
    """
    Use TF-IDF to measure unique contribution per speaker.
    Speakers with higher unique-term scores contribute more original ideas.
    """
    speakers = list(speaker_texts.keys())
    docs     = [" ".join(speaker_texts[sp]) for sp in speakers]
    if len(docs) < 2:
        return {sp: 0.5 for sp in speakers}

    try:
        vec   = TfidfVectorizer(stop_words="english", max_features=500, min_df=1)
        tfidf = vec.fit_transform(docs)
        # Mean TF-IDF score per speaker doc = measure of unique vocabulary usage
        scores = np.asarray(tfidf.mean(axis=1)).flatten()
        if scores.max() > 0:
            scores = scores / scores.max()
        return {sp: round(float(scores[i]), 3) for i, sp in enumerate(speakers)}
    except Exception:
        return {sp: 0.0 for sp in speakers}

def ml_topic_diversity(speaker_texts: dict) -> dict:
    """
    SVD/LSA on each speaker's text to estimate topic breadth.
    More singular values = broader topic coverage.
    """
    result = {}
    speakers = list(speaker_texts.keys())
    docs     = [" ".join(speaker_texts[sp]) for sp in speakers]
    if len(docs) < 2:
        return {sp: 0.5 for sp in speakers}

    try:
        vec   = TfidfVectorizer(stop_words="english", max_features=300, min_df=1)
        mat   = vec.fit_transform(docs)
        if mat.shape[1] < 2:
            return {sp: 0.3 for sp in speakers}
        n_comp = min(5, mat.shape[0] - 1, mat.shape[1] - 1)
        if n_comp < 1:
            return {sp: 0.3 for sp in speakers}
        svd    = TruncatedSVD(n_components=n_comp, random_state=42)
        scores_mat = svd.fit_transform(mat)
        # Spread of scores across components = topic diversity
        diversity = np.std(scores_mat, axis=1)
        if diversity.max() > 0:
            diversity = diversity / diversity.max()
        return {sp: round(float(diversity[i]), 3) for i, sp in enumerate(speakers)}
    except Exception:
        return {sp: 0.0 for sp in speakers}

def ml_semantic_similarity(speaker_texts: dict) -> dict:
    """
    Cosine similarity between each speaker and the group centroid.
    Low similarity = divergent/unique thinker.
    High similarity = aligned with group consensus.
    """
    speakers = list(speaker_texts.keys())
    docs     = [" ".join(speaker_texts[sp]) for sp in speakers]
    if len(docs) < 2:
        return {sp: 0.5 for sp in speakers}

    try:
        vec   = TfidfVectorizer(stop_words="english", max_features=300, min_df=1)
        mat   = vec.fit_transform(docs).toarray()
        centroid = mat.mean(axis=0, keepdims=True)
        sims = cosine_similarity(mat, centroid).flatten()
        return {sp: round(float(sims[i]), 3) for i, sp in enumerate(speakers)}
    except Exception:
        return {sp: 0.5 for sp in speakers}

def ml_cluster_speakers(speaker_vectors: dict) -> dict:
    """
    K-means clustering of speakers by feature vectors.
    Returns cluster labels: Innovator / Analyst / Collaborator / Follower
    """
    speakers = list(speaker_vectors.keys())
    if len(speakers) < 2:
        return {sp: "Analyst" for sp in speakers}

    X = np.array([speaker_vectors[sp] for sp in speakers])
    n_clusters = min(3, len(speakers))
    try:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km.fit(X)
        labels = km.labels_
        # Sort clusters by centroid sum (proxy for overall performance)
        cluster_means = {c: X[labels == c].mean() for c in set(labels)}
        ranked = sorted(cluster_means, key=cluster_means.get, reverse=True)
        role_names = ["Innovator", "Analyst", "Collaborator", "Follower"]
        role_map   = {c: role_names[min(i, len(role_names)-1)] for i, c in enumerate(ranked)}
        return {sp: role_map[labels[i]] for i, sp in enumerate(speakers)}
    except Exception:
        return {sp: "Analyst" for sp in speakers}

def percentile_rank(value: float, all_values: list) -> int:
    if not all_values: return 50
    return int(percentileofscore(all_values, value, kind="rank"))

# ════════════════════════════════════════════════════════════════════
# MASTER EVALUATION PIPELINE
# ════════════════════════════════════════════════════════════════════

WEIGHTS = {
    "communication":    0.20,
    "content":          0.20,
    "leadership":       0.15,
    "critical_thinking":0.15,
    "collaboration":    0.10,
    "confidence":       0.10,
    "uniqueness":       0.10,
}

def evaluate_session(sid: str) -> dict:
    session    = SESSIONS[sid]
    utterances = session["utterances"]
    topic      = session.get("topic", "General Discussion")

    if not utterances:
        return {"error": "No utterances found."}

    # ── Group by speaker ───────────────────────────────────────────
    sp_utts   = defaultdict(list)
    sp_texts  = defaultdict(list)
    sp_sents  = defaultdict(list)
    sp_times  = defaultdict(list)

    for u in utterances:
        sp = u["speaker"]
        sp_utts[sp].append(u)
        sp_texts[sp].append(u["text"])
        sp_sents[sp].append(compute_sentiment(u["text"]))
        sp_times[sp].append(u["ts"])

    all_speakers = list(sp_utts.keys())
    total_utts   = len(utterances)

    # ── ML Features ────────────────────────────────────────────────
    tfidf_scores   = ml_tfidf_scores(dict(sp_texts))
    diversity_sc   = ml_topic_diversity(dict(sp_texts))
    semantic_sim   = ml_semantic_similarity(dict(sp_texts))

    # ── Per-speaker raw metrics ────────────────────────────────────
    raw_metrics = {}
    for sp in all_speakers:
        texts = sp_texts[sp]
        utts  = sp_utts[sp]
        sents = sp_sents[sp]
        total_words  = sum(len(t.split()) for t in texts)
        avg_words    = total_words / max(len(texts), 1)
        num_utts     = len(utts)
        contribution = num_utts / total_utts

        raw_metrics[sp] = {
            "num_utterances":    num_utts,
            "contribution_pct":  round(contribution * 100, 1),
            "total_words":       total_words,
            "avg_words_per_utt": round(avg_words, 1),
            "vocab_richness":    vocabulary_richness(texts),
            "avg_sent_length":   round(sum(count_sentences(t) for t in texts) / max(len(texts),1), 1),
            "avg_word_length":   avg_word_length(" ".join(texts)),
            "filler_ratio":      filler_ratio(" ".join(texts)),
            "avg_sentiment":     round(sum(sents)/len(sents), 2),
            "sentiment_consistency": consistency_score(sents),
            "leadership_raw":    leadership_score(texts),
            "critical_raw":      critical_thinking_score(texts),
            "collab_raw":        collaboration_score(texts),
            "interruption_risk": interruption_risk(sp, utterances),
            "tfidf_uniqueness":  tfidf_scores.get(sp, 0),
            "topic_diversity":   diversity_sc.get(sp, 0),
            "semantic_alignment": semantic_sim.get(sp, 0),
        }

    # ── Normalise to 0-100 ─────────────────────────────────────────
    def norm_field(field: str, lo: float = None, hi: float = None) -> dict:
        vals = {sp: raw_metrics[sp][field] for sp in all_speakers}
        lo_  = lo if lo is not None else min(vals.values())
        hi_  = hi if hi is not None else max(vals.values())
        rng  = hi_ - lo_ or 1.0
        return {sp: round((vals[sp] - lo_) / rng * 100, 1) for sp in all_speakers}

    comm_words   = norm_field("avg_words_per_utt",  lo=0, hi=200)
    comm_vocab   = norm_field("vocab_richness",     lo=0, hi=1)
    comm_filler  = {sp: round(100 - raw_metrics[sp]["filler_ratio"] * 100, 1) for sp in all_speakers}
    comm_scores  = {sp: round((comm_words[sp]*0.4 + comm_vocab[sp]*0.4 + comm_filler[sp]*0.2), 1) for sp in all_speakers}

    content_sc   = {sp: round((tfidf_scores.get(sp,0)*50 + diversity_sc.get(sp,0)*50), 1) for sp in all_speakers}
    uniq_sc      = {sp: round(tfidf_scores.get(sp,0)*100, 1) for sp in all_speakers}

    lead_n       = norm_field("leadership_raw")
    crit_n       = norm_field("critical_raw")
    collab_n     = norm_field("collab_raw")

    # Confidence = participation + word length + low filler
    conf_sc = {sp: round((
        norm_field("contribution_pct")[sp] * 0.4 +
        norm_field("avg_word_length")[sp]  * 0.3 +
        comm_filler[sp]                    * 0.3
    ), 1) for sp in all_speakers}

    # ── Composite score ────────────────────────────────────────────
    def composite(sp):
        return round(
            comm_scores[sp]  * WEIGHTS["communication"]    +
            content_sc[sp]   * WEIGHTS["content"]           +
            lead_n[sp]       * WEIGHTS["leadership"]         +
            crit_n[sp]       * WEIGHTS["critical_thinking"]  +
            collab_n[sp]     * WEIGHTS["collaboration"]      +
            conf_sc[sp]      * WEIGHTS["confidence"]         +
            uniq_sc[sp]      * WEIGHTS["uniqueness"],
        1)

    composites = {sp: composite(sp) for sp in all_speakers}
    all_comps  = list(composites.values())

    # ── ML Clustering ──────────────────────────────────────────────
    sp_feature_vecs = {
        sp: [
            comm_scores[sp]/100, content_sc[sp]/100,
            lead_n[sp]/100, crit_n[sp]/100, collab_n[sp]/100,
            conf_sc[sp]/100, uniq_sc[sp]/100
        ]
        for sp in all_speakers
    }
    cluster_roles = ml_cluster_speakers(sp_feature_vecs)

    # ── Rank ───────────────────────────────────────────────────────
    ranked = sorted(all_speakers, key=lambda s: composites[s], reverse=True)

    def grade(score):
        if score >= 80: return "A+"
        if score >= 70: return "A"
        if score >= 60: return "B+"
        if score >= 50: return "B"
        if score >= 40: return "C"
        return "D"

    def recommend(sp):
        m = raw_metrics[sp]
        tips = []
        if m["filler_ratio"] > 0.08:   tips.append("Reduce filler words to sound more confident.")
        if m["vocab_richness"] < 0.5:  tips.append("Use more varied vocabulary to strengthen arguments.")
        if m["leadership_raw"] == 0:   tips.append("Take initiative to summarize or steer the discussion.")
        if m["critical_raw"] == 0:     tips.append("Add evidence-based challenges to show critical thinking.")
        if m["collab_raw"] == 0:       tips.append("Acknowledge and build on others' points more often.")
        if m["avg_words_per_utt"] < 20: tips.append("Elaborate more — give detailed, structured responses.")
        if m["contribution_pct"] < 15: tips.append("Participate more actively — increase your contribution.")
        if not tips:
            tips.append("Excellent performance! Maintain this quality and continue leading.")
        return tips

    # ── Build result per speaker ───────────────────────────────────
    speaker_results = []
    for rank, sp in enumerate(ranked, start=1):
        rm = raw_metrics[sp]
        speaker_results.append({
            "rank":              rank,
            "speaker":           sp,
            "color":             session["speakers"].get(sp, {}).get("color", "#4f8ef7"),
            "overall_score":     composites[sp],
            "percentile":        percentile_rank(composites[sp], all_comps),
            "grade":             grade(composites[sp]),
            "role":              cluster_roles.get(sp, "Analyst"),
            "dimensions": {
                "communication":    round(comm_scores[sp], 1),
                "content":          round(content_sc[sp], 1),
                "leadership":       round(lead_n[sp], 1),
                "critical_thinking": round(crit_n[sp], 1),
                "collaboration":    round(collab_n[sp], 1),
                "confidence":       round(conf_sc[sp], 1),
                "uniqueness":       round(uniq_sc[sp], 1),
            },
            "stats": {
                "utterances":        rm["num_utterances"],
                "contribution_pct":  rm["contribution_pct"],
                "total_words":       rm["total_words"],
                "avg_words":         rm["avg_words_per_utt"],
                "vocab_richness":    rm["vocab_richness"],
                "filler_ratio":      rm["filler_ratio"],
                "avg_sentiment":     rm["avg_sentiment"],
                "sentiment_label":   sentiment_label(rm["avg_sentiment"]),
                "consistency":       rm["sentiment_consistency"],
                "tfidf_uniqueness":  rm["tfidf_uniqueness"],
                "topic_diversity":   rm["topic_diversity"],
                "semantic_alignment": rm["semantic_alignment"],
            },
            "utterances":        [{"text": u["text"], "sentiment": compute_sentiment(u["text"]), "sentiment_label": sentiment_label(compute_sentiment(u["text"]))} for u in sp_utts[sp]],
            "recommendations":   recommend(sp),
        })

    # ── Group dynamics ─────────────────────────────────────────────
    all_sents = [compute_sentiment(u["text"]) for u in utterances]
    sent_mean = sum(all_sents) / len(all_sents) if all_sents else 0
    sent_var  = sum((s - sent_mean)**2 for s in all_sents) / max(len(all_sents), 1)
    groupthink_score = round(max(0, min(100, 100 - sent_var * 18)), 1)

    # Participation equity (Gini coefficient proxy)
    contribs = sorted([raw_metrics[sp]["contribution_pct"] for sp in all_speakers])
    n = len(contribs)
    gini = 0.0
    if n > 1:
        gini = sum(abs(contribs[i] - contribs[j]) for i in range(n) for j in range(n)) / (2 * n * n * (sum(contribs) / n or 1))
    equity_score = round((1 - gini) * 100, 1)

    # Semantic timeline
    timeline = []
    for i, u in enumerate(utterances):
        s = compute_sentiment(u["text"])
        window = [compute_sentiment(utterances[j]["text"]) for j in range(max(0,i-2), i+1)]
        timeline.append({
            "index": i+1, "speaker": u["speaker"],
            "raw": s, "rolling": round(sum(window)/len(window), 2),
            "text_preview": u["text"][:55] + "…"
        })

    # Similarity matrix
    sp_list = list(sp_texts.keys())
    docs_for_sim = [" ".join(sp_texts[sp]) for sp in sp_list]
    sim_matrix = []
    try:
        if len(docs_for_sim) >= 2:
            vec2  = TfidfVectorizer(stop_words="english", max_features=200, min_df=1)
            mat2  = vec2.fit_transform(docs_for_sim).toarray()
            csim  = cosine_similarity(mat2)
            for i, sp1 in enumerate(sp_list):
                row = []
                for j, sp2 in enumerate(sp_list):
                    row.append(round(float(csim[i][j]), 2))
                sim_matrix.append({"speaker": sp1, "similarities": row})
    except Exception:
        pass

    # Opinion clusters
    clusters = {"Proponents":[], "Skeptics":[], "Neutral":[]}
    for sp in all_speakers:
        s = raw_metrics[sp]["avg_sentiment"]
        if s > 0.3:   clusters["Proponents"].append(sp)
        elif s < -0.3: clusters["Skeptics"].append(sp)
        else:          clusters["Neutral"].append(sp)

    return {
        "session_id":       sid,
        "topic":            topic,
        "generated_at":     datetime.utcnow().isoformat() + "Z",
        "total_utterances": total_utts,
        "total_speakers":   len(all_speakers),
        "speakers_list":    sp_list,
        "speaker_results":  speaker_results,
        "group_dynamics": {
            "groupthink_score":  groupthink_score,
            "groupthink_level":  "High" if groupthink_score > 70 else "Moderate" if groupthink_score > 40 else "Low",
            "participation_equity": equity_score,
            "overall_sentiment":    round(sent_mean, 2),
            "sentiment_label":      sentiment_label(sent_mean),
            "clusters":             clusters,
        },
        "timeline":         timeline,
        "similarity_matrix": sim_matrix,
        "similarity_speakers": sp_list,
        "weights_used":     WEIGHTS,
    }

# ════════════════════════════════════════════════════════════════════
# AI NARRATIVE (Claude or rule-based)
# ════════════════════════════════════════════════════════════════════

def rule_narrative(result: dict) -> str:
    top  = result["speaker_results"][0]
    gd   = result["group_dynamics"]
    n    = len(result["speaker_results"])
    lines = [
        f"This Group Discussion on '{result['topic']}' involved {n} participants across {result['total_utterances']} utterances. ",
        f"{top['speaker']} emerged as the top performer (score {top['overall_score']}/100, Grade {top['grade']}) demonstrating strong {top['role'].lower()} qualities. ",
    ]
    if gd["groupthink_score"] > 60:
        lines.append("The session showed signs of groupthink — several speakers aligned too closely without sufficient challenge. ")
    elif gd["groupthink_score"] < 40:
        lines.append("The group maintained healthy diversity of opinion with multiple competing viewpoints. ")
    pros = gd["clusters"]["Proponents"]
    skep = gd["clusters"]["Skeptics"]
    if pros: lines.append(f"{', '.join(pros)} consistently advocated for the proposition. ")
    if skep: lines.append(f"{', '.join(skep)} provided critical counterpoints. ")
    eq = gd["participation_equity"]
    if eq < 60:
        lines.append("Participation was unequal — a few voices dominated the discussion. Facilitators should encourage quieter participants. ")
    else:
        lines.append("Participation was reasonably balanced across speakers. ")
    bottom = result["speaker_results"][-1]
    lines.append(f"{bottom['speaker']} had the most room for improvement — key focus areas: {'; '.join(bottom['recommendations'][:2])}")
    return "".join(lines)

def claude_narrative(result: dict) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return rule_narrative(result)
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        summary = {
            "topic": result["topic"],
            "speakers": [
                {"name": s["speaker"], "rank": s["rank"], "score": s["overall_score"],
                 "grade": s["grade"], "role": s["role"], "dims": s["dimensions"]}
                for s in result["speaker_results"]
            ],
            "groupthink": result["group_dynamics"]["groupthink_score"],
            "equity": result["group_dynamics"]["participation_equity"],
            "clusters": result["group_dynamics"]["clusters"]
        }
        prompt = f"""You are a professional GD (Group Discussion) evaluator for competitive examinations and corporate hiring.

Analyze this GD result and write a concise professional narrative (5-6 sentences) covering:
1. Overall GD quality and who stood out
2. Group dynamics: groupthink risk, participation equity, coalition patterns
3. Key strengths observed across the group
4. Two concrete recommendations for the facilitator

GD data: {json.dumps(summary, indent=2)}

Write in third person, professional, direct. Flowing prose only."""

        msg = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=450,
            messages=[{"role": "user", "content": prompt}]
        )
        return msg.content[0].text.strip()
    except Exception as e:
        return rule_narrative(result)

# ════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════

def err(msg, code=400): return jsonify({"error": msg}), code
def get_sid(): return request.args.get("session", "gd-001")

# ════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok", "sessions": list(SESSIONS.keys()),
        "claude": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "time":   datetime.utcnow().isoformat() + "Z"
    })

@app.route("/api/evaluate", methods=["GET"])
def evaluate():
    """Run full ML evaluation on a session."""
    sid = get_sid()
    if sid not in SESSIONS: return err(f"Session '{sid}' not found.", 404)
    return jsonify(evaluate_session(sid))

@app.route("/api/narrative", methods=["GET"])
def narrative():
    """AI-generated narrative summary."""
    sid  = get_sid()
    mode = request.args.get("mode", "auto")
    if sid not in SESSIONS: return err(f"Session '{sid}' not found.", 404)
    result = evaluate_session(sid)
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if mode == "rule" or (mode == "auto" and not has_key):
        text = rule_narrative(result)
        engine = "rule-based"
    else:
        text = claude_narrative(result)
        engine = "claude" if has_key else "rule-based"
    return jsonify({"narrative": text, "engine": engine})

@app.route("/api/sessions", methods=["GET"])
def list_sessions():
    return jsonify({
        "sessions": [
            {"id": sid, "topic": SESSIONS[sid].get("topic",""), "utterances": len(SESSIONS[sid]["utterances"]), "speakers": list(SESSIONS[sid]["speakers"].keys())}
            for sid in SESSIONS
        ]
    })

@app.route("/api/sessions", methods=["POST"])
def create_session():
    body  = request.get_json(force=True) or {}
    sid   = body.get("session_id", f"gd-{uuid.uuid4().hex[:6]}")
    topic = body.get("topic", "Open Discussion")
    if sid in SESSIONS: return err(f"Session '{sid}' already exists.")
    SESSIONS[sid] = {"topic": topic, "created_at": datetime.utcnow().isoformat()+"Z", "speakers": {}, "utterances": []}
    return jsonify({"ok": True, "session_id": sid, "topic": topic}), 201

@app.route("/api/utterance", methods=["POST"])
def add_utterance():
    """Add a single utterance. Auto-registers speaker."""
    body    = request.get_json(force=True) or {}
    sp      = str(body.get("speaker","")).strip()
    text    = str(body.get("text","")).strip()
    sid     = body.get("session", "gd-001")
    color   = body.get("color", "#4f8ef7")

    if not sp:   return err("'speaker' required.")
    if not text: return err("'text' required.")
    if len(text) > 800: return err("text too long (max 800 chars).")
    if not re.match(r"^[\w\s\-\.]{1,40}$", sp): return err("Invalid speaker name.")

    if sid not in SESSIONS:
        SESSIONS[sid] = {"topic":"New Session","created_at":datetime.utcnow().isoformat()+"Z","speakers":{},"utterances":[]}
    if sp not in SESSIONS[sid]["speakers"]:
        SESSIONS[sid]["speakers"][sp] = {"color": color}

    SESSIONS[sid]["utterances"].append({
        "id": str(uuid.uuid4()), "speaker": sp, "text": text,
        "ts": datetime.utcnow().isoformat()+"Z"
    })
    return jsonify({"ok": True, "utterances": len(SESSIONS[sid]["utterances"])}), 201

@app.route("/api/utterance/<uid>", methods=["DELETE"])
def delete_utterance(uid):
    sid = get_sid()
    if sid not in SESSIONS: return err("Session not found.", 404)
    before = len(SESSIONS[sid]["utterances"])
    SESSIONS[sid]["utterances"] = [u for u in SESSIONS[sid]["utterances"] if u["id"] != uid]
    if len(SESSIONS[sid]["utterances"]) == before: return err("Utterance not found.", 404)
    return jsonify({"ok": True})

@app.route("/api/sessions/<sid>/clear", methods=["POST"])
def clear_session(sid):
    if sid not in SESSIONS: return err("Session not found.", 404)
    SESSIONS[sid]["utterances"].clear()
    return jsonify({"ok": True})

@app.route("/api/sessions/<sid>", methods=["PUT"])
def update_topic(sid):
    if sid not in SESSIONS: return err("Session not found.", 404)
    body = request.get_json(force=True) or {}
    SESSIONS[sid]["topic"] = body.get("topic", SESSIONS[sid]["topic"])
    return jsonify({"ok": True, "topic": SESSIONS[sid]["topic"]})

@app.route("/api/utterances", methods=["GET"])
def get_utterances():
    sid = get_sid()
    if sid not in SESSIONS: return err("Session not found.", 404)
    return jsonify({"utterances": SESSIONS[sid]["utterances"], "topic": SESSIONS[sid]["topic"]})

@app.route("/api/test/sentiment", methods=["POST"])
def test_sentiment():
    body = request.get_json(force=True) or {}
    text = str(body.get("text","")).strip()
    if not text: return err("'text' required.")
    s = compute_sentiment(text)
    return jsonify({"score": s, "label": sentiment_label(s), "text": text})

@app.errorhandler(404)
def not_found(e): return jsonify({"error": "Not found."}), 404
@app.errorhandler(500)
def server_error(e): return jsonify({"error": str(e)}), 500

# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    has_claude = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║   GD Evaluator Backend  ·  http://localhost:5000     ║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  GET   /api/health          Health check             ║")
    print("║  GET   /api/evaluate        Full ML evaluation       ║")
    print("║  GET   /api/narrative       AI narrative summary     ║")
    print("║  GET   /api/sessions        List sessions            ║")
    print("║  POST  /api/sessions        Create session           ║")
    print("║  GET   /api/utterances      Get utterances           ║")
    print("║  POST  /api/utterance       Add utterance            ║")
    print("║  DELETE/api/utterance/<id>  Delete utterance         ║")
    print("║  PUT   /api/sessions/<id>   Update topic             ║")
    print("║  POST  /api/test/sentiment  Test sentiment           ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  ML Models: TF-IDF · SVD/LSA · KMeans · Cosine Sim ║")
    print(f"║  Claude AI: {'✓ enabled' if has_claude else '✗ using rule engine          '}            ║")
    print("╚══════════════════════════════════════════════════════╝\n")
    app.run(debug=True, port=5000, host="0.0.0.0")
