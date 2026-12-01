import asyncio
import os
import pickle
import re
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# =========================
# ENV & CONFIG
# =========================
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
if TMDB_API_KEY in {"your_tmdb_api_key_here", "xxxx", "YOUR_API_KEY"}:
    TMDB_API_KEY = ""

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_500 = "https://image.tmdb.org/t/p/w500"
CACHE_TTL_SECONDS = 300

KNOWN_GENRES = [
    "Science Fiction",
    "TV Movie",
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Foreign",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Thriller",
    "War",
    "Western",
]

TMDB_GENRE_IDS = {
    "action": 28,
    "adventure": 12,
    "animation": 16,
    "comedy": 35,
    "crime": 80,
    "documentary": 99,
    "drama": 18,
    "family": 10751,
    "fantasy": 14,
    "history": 36,
    "horror": 27,
    "music": 10402,
    "mystery": 9648,
    "romance": 10749,
    "science fiction": 878,
    "tv movie": 10770,
    "thriller": 53,
    "war": 10752,
    "western": 37,
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")


# =========================
# GLOBAL STATE
# =========================
df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None
TITLE_TO_IDX: Optional[Dict[str, int]] = None
POPULARITY_ARR: Optional[np.ndarray] = None
VOTE_ARR: Optional[np.ndarray] = None
http_client: Optional[httpx.AsyncClient] = None
_tmdb_cache: Dict[str, Tuple[float, Any]] = {}


# =========================
# MODELS
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None
    genres: List[str] = Field(default_factory=list)
    overview: Optional[str] = None
    source: str = "tmdb"


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = Field(default_factory=list)
    vote_average: Optional[float] = None
    tagline: Optional[str] = None
    source: str = "tmdb"


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


class DescribeRecItem(BaseModel):
    score: float
    movie: TMDBMovieCard


# =========================
# TEXT & DATA HELPERS
# =========================
def _norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", str(title).strip().lower())


def parse_genres_text(genres_str: Any) -> List[str]:
    """Parse space-separated genre string while preserving multi-word genres."""
    if not genres_str or (isinstance(genres_str, float) and np.isnan(genres_str)):
        return []
    text = str(genres_str).strip()
    if not text:
        return []
    found: List[str] = []
    remaining = text
    for multi in ("Science Fiction", "TV Movie"):
        if multi in remaining:
            found.append(multi)
            remaining = remaining.replace(multi, " ")
    for token in remaining.split():
        if token and token not in found:
            found.append(token)
    return found


def make_img_url(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return f"{TMDB_IMG_500}{path}"


def local_id_from_idx(idx: int) -> int:
    """Encode a 0-based DataFrame row index as a strictly negative synthetic ID."""
    return -(int(idx) + 1)


def idx_from_local_id(movie_id: int) -> int:
    """Decode a negative synthetic ID back to a 0-based DataFrame row index."""
    return abs(int(movie_id)) - 1


def is_tmdb_configured() -> bool:
    return bool(TMDB_API_KEY)


def build_local_card(idx: int) -> TMDBMovieCard:
    """Create a TMDBMovieCard from a local DataFrame row."""
    row = df.iloc[int(idx)]
    vote_val = row.get("vote_average")
    vote = float(vote_val) if pd.notna(vote_val) else None
    overview_raw = row.get("overview")
    overview = str(overview_raw).strip() if pd.notna(overview_raw) else None
    return TMDBMovieCard(
        tmdb_id=local_id_from_idx(idx),
        title=str(row.get("title") or "Untitled"),
        poster_url=None,
        release_date=None,
        vote_average=vote,
        genres=parse_genres_text(row.get("genres")),
        overview=overview or None,
        source="local",
    )


def build_local_details(idx: int) -> TMDBMovieDetails:
    """Create TMDBMovieDetails from a local DataFrame row."""
    if df is None or idx < 0 or idx >= len(df):
        raise HTTPException(status_code=404, detail="Local movie index out of range")
    row = df.iloc[int(idx)]
    genre_names = parse_genres_text(row.get("genres"))
    genres_list = [{"id": i + 1, "name": name} for i, name in enumerate(genre_names)]
    vote_val = row.get("vote_average")
    tagline_raw = row.get("tagline")
    overview_raw = row.get("overview")
    return TMDBMovieDetails(
        tmdb_id=local_id_from_idx(idx),
        title=str(row.get("title") or "Untitled"),
        overview=str(overview_raw).strip() if pd.notna(overview_raw) else None,
        release_date=None,
        poster_url=None,
        backdrop_url=None,
        genres=genres_list,
        vote_average=float(vote_val) if pd.notna(vote_val) else None,
        tagline=str(tagline_raw).strip() if pd.notna(tagline_raw) and str(tagline_raw).strip() else None,
        source="local",
    )


def build_title_to_idx_map(dataframe: pd.DataFrame, indices: Any) -> Dict[str, int]:
    """
    Build normalized title -> best row index map.
    When duplicate titles exist (remakes, etc.), keep the entry with highest popularity.
    """
    title_to_idx: Dict[str, int] = {}
    pop_series = pd.to_numeric(dataframe["popularity"], errors="coerce").fillna(0.0)

    for idx, raw_title in enumerate(dataframe["title"].tolist()):
        key = _norm_title(raw_title)
        if not key:
            continue
        if key not in title_to_idx:
            title_to_idx[key] = idx
        else:
            prev_idx = title_to_idx[key]
            if float(pop_series.iloc[idx]) > float(pop_series.iloc[prev_idx]):
                title_to_idx[key] = idx

    # Include any extra keys from indices.pkl if not already mapped
    if isinstance(indices, dict) or hasattr(indices, "items"):
        for k, v in indices.items():
            key = _norm_title(k)
            if key and key not in title_to_idx:
                try:
                    idx_val = int(v)
                    if 0 <= idx_val < len(dataframe):
                        title_to_idx[key] = idx_val
                except Exception:
                    continue

    return title_to_idx


# =========================
# TF-IDF ENGINE
# =========================
def _top_k_indices_from_scores(
    scores: np.ndarray, top_n: int, exclude_idx: Optional[int] = None
) -> List[Tuple[int, float]]:
    """Fast O(N) top-k selection using argpartition."""
    n_total = len(scores)
    if n_total == 0:
        return []
    k = min(max(top_n * 3, top_n + 10), n_total)
    candidate_idxs = np.argpartition(-scores, k - 1)[:k]
    sorted_candidates = candidate_idxs[np.argsort(-scores[candidate_idxs])]

    results: List[Tuple[int, float]] = []
    seen_titles = set()
    if exclude_idx is not None and 0 <= exclude_idx < len(df):
        seen_titles.add(_norm_title(df.iloc[exclude_idx]["title"]))

    for i in sorted_candidates:
        idx_int = int(i)
        if exclude_idx is not None and idx_int == exclude_idx:
            continue
        score_val = float(scores[idx_int])
        if score_val <= 0.0:
            continue
        title_str = str(df.iloc[idx_int]["title"])
        norm_t = _norm_title(title_str)
        if norm_t in seen_titles:
            continue
        seen_titles.add(norm_t)
        results.append((idx_int, score_val))
        if len(results) >= top_n:
            break
    return results


def find_local_idx_by_title(title: str) -> Optional[int]:
    """Find best matching local index for a title (exact normalized, then substring fallback)."""
    if TITLE_TO_IDX is None or df is None:
        return None
    key = _norm_title(title)
    if not key:
        return None
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])

    # Fallback: substring match weighted by popularity
    mask = df["title"].astype(str).str.lower().str.contains(re.escape(key), regex=True, na=False)
    matches = df.index[mask].tolist()
    if matches and POPULARITY_ARR is not None:
        best = max(matches, key=lambda i: float(POPULARITY_ARR[i]))
        return int(best)
    return None


def tfidf_recommend_by_idx(idx: int, top_n: int = 12) -> List[Tuple[int, str, float]]:
    """Return (row_idx, title, score) recommendations for a known DataFrame index."""
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")
    if idx < 0 or idx >= len(df):
        raise HTTPException(status_code=404, detail="Movie index out of range")

    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()
    top_hits = _top_k_indices_from_scores(scores, top_n=top_n, exclude_idx=idx)
    return [(i, str(df.iloc[i]["title"]), sc) for i, sc in top_hits]


def tfidf_recommend_by_text(text: str, top_n: int = 12, exclude_title: Optional[str] = None) -> List[Tuple[int, str, float]]:
    """Transform arbitrary text (e.g., TMDB overview or mood prompt) via tfidf_obj and rank matches."""
    if df is None or tfidf_matrix is None or tfidf_obj is None:
        return []
    clean = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower()).strip()
    if not clean:
        return []
    qv = tfidf_obj.transform([clean])
    scores = (tfidf_matrix @ qv.T).toarray().ravel()
    exclude_idx = find_local_idx_by_title(exclude_title) if exclude_title else None
    top_hits = _top_k_indices_from_scores(scores, top_n=top_n, exclude_idx=exclude_idx)
    return [(i, str(df.iloc[i]["title"]), sc) for i, sc in top_hits]


def tfidf_recommend_titles(query_title: str, top_n: int = 10) -> List[Tuple[str, float]]:
    """Backward-compatible wrapper returning (title, score) pairs."""
    idx = find_local_idx_by_title(query_title)
    if idx is None:
        raise HTTPException(
            status_code=404, detail=f"Title not found in local dataset: '{query_title}'"
        )
    return [(t, s) for _, t, s in tfidf_recommend_by_idx(idx, top_n=top_n)]


# =========================
# LOCAL FALLBACK QUERIES
# =========================
def local_home_cards(
    category: str = "popular", limit: int = 24, genre: Optional[str] = None
) -> List[TMDBMovieCard]:
    """Generate local home feed cards sorted by popularity or rating."""
    if df is None or POPULARITY_ARR is None or VOTE_ARR is None:
        return []

    mask = np.ones(len(df), dtype=bool)
    if genre and genre.lower() != "all":
        genre_mask = df["genres"].astype(str).str.contains(re.escape(genre), case=False, na=False).to_numpy()
        mask &= genre_mask

    candidate_idxs = np.where(mask)[0]
    if len(candidate_idxs) == 0:
        return []

    if category == "top_rated":
        # Prefer well-known top-rated movies (popularity >= 5) when available
        pop_ok = POPULARITY_ARR[candidate_idxs] >= 5.0
        if np.any(pop_ok):
            candidate_idxs = candidate_idxs[pop_ok]
        order = np.argsort(-VOTE_ARR[candidate_idxs] - 0.01 * POPULARITY_ARR[candidate_idxs])
    elif category == "upcoming":
        # Blend rating and popularity with a slice offset so tabs show distinct movies
        order = np.argsort(-(VOTE_ARR[candidate_idxs] * 2.0 + POPULARITY_ARR[candidate_idxs]))
        start = min(limit, max(0, len(order) - limit))
        order = np.concatenate([order[start:start + limit], order[:limit]])
    elif category == "now_playing":
        order = np.argsort(-POPULARITY_ARR[candidate_idxs])
        offset = min(limit // 2, max(0, len(order) - limit))
        order = order[offset:]
    else:
        # trending / popular
        order = np.argsort(-POPULARITY_ARR[candidate_idxs])

    selected = candidate_idxs[order[:limit]]
    return [build_local_card(int(i)) for i in selected]


def local_search_movies(query: str, limit: int = 24) -> List[Dict[str, Any]]:
    """Search local dataset by title (exact/prefix priority, then substring) sorted by popularity."""
    if df is None or POPULARITY_ARR is None:
        return []
    q = _norm_title(query)
    if not q:
        return []

    titles_lower = df["title"].astype(str).str.lower()
    contains_mask = titles_lower.str.contains(re.escape(q), regex=True, na=False).to_numpy()
    idxs = np.where(contains_mask)[0]
    if len(idxs) == 0:
        return []

    def rank_key(i: int) -> Tuple[int, float]:
        t = str(df.iloc[i]["title"]).lower()
        exact = 2 if t == q else (1 if t.startswith(q) else 0)
        return (exact, float(POPULARITY_ARR[i]))

    ranked = sorted(idxs.tolist(), key=rank_key, reverse=True)[:limit]
    results = []
    for i in ranked:
        card = build_local_card(i)
        results.append(
            {
                "id": card.tmdb_id,
                "tmdb_id": card.tmdb_id,
                "title": card.title,
                "poster_url": None,
                "vote_average": card.vote_average,
                "genres": card.genres,
                "overview": card.overview,
                "source": "local",
            }
        )
    return results


def local_genre_recommendations(
    target_genres: List[str], limit: int = 18, exclude_idx: Optional[int] = None, exclude_title: Optional[str] = None
) -> List[TMDBMovieCard]:
    """Recommend local movies with highest genre overlap + popularity/rating."""
    if df is None or POPULARITY_ARR is None or VOTE_ARR is None or not target_genres:
        return []

    target_set = {g.lower() for g in target_genres}
    # Filter via regex on any target genre for speed
    pattern = "|".join(re.escape(g) for g in target_genres)
    mask = df["genres"].astype(str).str.contains(pattern, case=False, regex=True, na=False).to_numpy()
    cand_idxs = np.where(mask)[0]
    if len(cand_idxs) == 0:
        return []

    # Score top 300 most popular matching candidates by overlap + rating
    top_pop_order = np.argsort(-POPULARITY_ARR[cand_idxs])[:300]
    scored: List[Tuple[float, int]] = []
    norm_ex = _norm_title(exclude_title) if exclude_title else None

    for pos in top_pop_order:
        i = int(cand_idxs[pos])
        if exclude_idx is not None and i == exclude_idx:
            continue
        if norm_ex and _norm_title(df.iloc[i]["title"]) == norm_ex:
            continue
        row_genres = {g.lower() for g in parse_genres_text(df.iloc[i]["genres"])}
        overlap = len(target_set & row_genres)
        score = overlap * 10.0 + float(VOTE_ARR[i]) + min(float(POPULARITY_ARR[i]) * 0.1, 5.0)
        scored.append((score, i))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [build_local_card(i) for _, i in scored[:limit]]


# =========================
# TMDB API HELPERS (with pooling + TTL cache + graceful fallback)
# =========================
def _cache_get(key: str) -> Optional[Any]:
    item = _tmdb_cache.get(key)
    if not item:
        return None
    ts, value = item
    if time.monotonic() - ts > CACHE_TTL_SECONDS:
        _tmdb_cache.pop(key, None)
        return None
    return value


def _cache_set(key: str, value: Any) -> None:
    if len(_tmdb_cache) > 500:
        _tmdb_cache.clear()
    _tmdb_cache[key] = (time.monotonic(), value)


async def tmdb_get(path: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Safe cached TMDB GET with retries on transient network/protocol errors."""
    if not is_tmdb_configured():
        raise HTTPException(status_code=503, detail="TMDB_API_KEY is not configured")

    cache_key = f"{path}|{sorted(params.items())}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    q = dict(params)
    q["api_key"] = TMDB_API_KEY

    last_err: Optional[Exception] = None
    for attempt in range(3):
        client = http_client if (attempt == 0 and http_client is not None) else None
        owns_client = client is None
        if client is None:
            client = httpx.AsyncClient(timeout=20)
        try:
            r = await client.get(f"{TMDB_BASE}{path}", params=q)
            if r.status_code == 200:
                data = r.json()
                _cache_set(cache_key, data)
                return data
            if r.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                await asyncio.sleep(0.4 * (attempt + 1))
                continue
            raise HTTPException(
                status_code=502, detail=f"TMDB error {r.status_code}: {r.text[:250]}"
            )
        except httpx.RequestError as e:
            last_err = e
            if attempt < 2:
                await asyncio.sleep(0.4 * (attempt + 1))
                continue
        finally:
            if owns_client:
                await client.aclose()

    raise HTTPException(
        status_code=502,
        detail=f"TMDB request error: {type(last_err).__name__} | {repr(last_err)}",
    )


async def tmdb_cards_from_results(
    results: List[dict], limit: int = 20
) -> List[TMDBMovieCard]:
    out: List[TMDBMovieCard] = []
    for m in (results or [])[:limit]:
        out.append(
            TMDBMovieCard(
                tmdb_id=int(m["id"]),
                title=m.get("title") or m.get("name") or "",
                poster_url=make_img_url(m.get("poster_path")),
                release_date=m.get("release_date"),
                vote_average=m.get("vote_average"),
                overview=m.get("overview"),
                source="tmdb",
            )
        )
    return out


async def tmdb_movie_details(movie_id: int) -> TMDBMovieDetails:
    if movie_id < 0:
        return build_local_details(idx_from_local_id(movie_id))

    data = await tmdb_get(f"/movie/{movie_id}", {"language": "en-US"})
    return TMDBMovieDetails(
        tmdb_id=int(data["id"]),
        title=data.get("title") or "",
        overview=data.get("overview"),
        release_date=data.get("release_date"),
        poster_url=make_img_url(data.get("poster_path")),
        backdrop_url=make_img_url(data.get("backdrop_path")),
        genres=data.get("genres", []) or [],
        vote_average=data.get("vote_average"),
        tagline=data.get("tagline") or None,
        source="tmdb",
    )


async def tmdb_search_movies(query: str, page: int = 1) -> Dict[str, Any]:
    return await tmdb_get(
        "/search/movie",
        {
            "query": query,
            "include_adult": "false",
            "language": "en-US",
            "page": page,
        },
    )


async def tmdb_search_first(query: str) -> Optional[dict]:
    data = await tmdb_search_movies(query=query, page=1)
    results = data.get("results", [])
    return results[0] if results else None


async def attach_card_for_rec(rec_idx: int, title: str) -> TMDBMovieCard:
    """Attach TMDB card if available, otherwise return rich local dataset card."""
    local_card = build_local_card(rec_idx)
    if not is_tmdb_configured():
        return local_card

    try:
        m = await tmdb_search_first(title)
        if not m:
            return local_card
        return TMDBMovieCard(
            tmdb_id=int(m["id"]),
            title=m.get("title") or title,
            poster_url=make_img_url(m.get("poster_path")),
            release_date=m.get("release_date"),
            vote_average=m.get("vote_average") if m.get("vote_average") is not None else local_card.vote_average,
            genres=local_card.genres,
            overview=m.get("overview") or local_card.overview,
            source="tmdb",
        )
    except Exception:
        return local_card


# =========================
# LIFESPAN (STARTUP / SHUTDOWN)
# =========================
def load_ml_resources() -> None:
    """Load pickled DataFrame, index map, TF-IDF matrix, and vectorizer."""
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX, POPULARITY_ARR, VOTE_ARR

    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)
    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)
    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)
    with open(TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")

    POPULARITY_ARR = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    VOTE_ARR = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    TITLE_TO_IDX = build_title_to_idx_map(df, indices_obj)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global http_client
    load_ml_resources()
    http_client = httpx.AsyncClient(timeout=15)
    try:
        yield
    finally:
        if http_client is not None:
            await http_client.aclose()
            http_client = None


# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="4.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# ROUTES
# =========================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "tmdb_enabled": is_tmdb_configured(),
        "local_movies_count": int(len(df)) if df is not None else 0,
        "tfidf_shape": list(tfidf_matrix.shape) if tfidf_matrix is not None else None,
    }


@app.get("/genres")
def list_genres():
    return {"genres": KNOWN_GENRES}


@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
    genre: Optional[str] = Query(None),
):
    if category not in {"trending", "popular", "top_rated", "upcoming", "now_playing"}:
        raise HTTPException(status_code=400, detail="Invalid category")

    if is_tmdb_configured():
        try:
            if genre and genre.lower() != "all":
                genre_id = TMDB_GENRE_IDS.get(genre.strip().lower())
                if genre_id is not None:
                    sort_by = "vote_average.desc" if category == "top_rated" else "popularity.desc"
                    discover_params: Dict[str, Any] = {
                        "with_genres": genre_id,
                        "language": "en-US",
                        "sort_by": sort_by,
                        "page": 1,
                    }
                    if category == "top_rated":
                        discover_params["vote_count.gte"] = 200
                    data = await tmdb_get("/discover/movie", discover_params)
                    return await tmdb_cards_from_results(data.get("results", []), limit=limit)

            if category == "trending":
                data = await tmdb_get("/trending/movie/day", {"language": "en-US"})
            else:
                data = await tmdb_get(f"/movie/{category}", {"language": "en-US", "page": 1})
            return await tmdb_cards_from_results(data.get("results", []), limit=limit)
        except HTTPException as exc:
            print(f"[WARN] TMDB /home fallback ({category}, genre={genre}): {exc.detail}")

    return local_home_cards(category=category, limit=limit, genre=genre)


@app.get("/tmdb/search")
async def tmdb_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    if is_tmdb_configured():
        try:
            return await tmdb_search_movies(query=query, page=page)
        except HTTPException:
            pass

    return {"results": local_search_movies(query=query, limit=24), "source": "local"}


@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await tmdb_movie_details(tmdb_id)


@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    details = await tmdb_movie_details(tmdb_id)
    if not details.genres:
        return []

    if tmdb_id > 0 and is_tmdb_configured():
        try:
            genre_id = details.genres[0]["id"]
            discover = await tmdb_get(
                "/discover/movie",
                {
                    "with_genres": genre_id,
                    "language": "en-US",
                    "sort_by": "popularity.desc",
                    "page": 1,
                },
            )
            cards = await tmdb_cards_from_results(discover.get("results", []), limit=limit)
            return [c for c in cards if c.tmdb_id != tmdb_id]
        except HTTPException:
            pass

    genre_names = [g.get("name", "") for g in details.genres if g.get("name")]
    exclude_idx = idx_from_local_id(tmdb_id) if tmdb_id < 0 else None
    return local_genre_recommendations(
        target_genres=genre_names,
        limit=limit,
        exclude_idx=exclude_idx,
        exclude_title=details.title,
    )


@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    idx = find_local_idx_by_title(title)
    if idx is None:
        raise HTTPException(
            status_code=404, detail=f"Title not found in local dataset: '{title}'"
        )
    hits = tfidf_recommend_by_idx(idx, top_n=top_n)
    out = []
    for rec_idx, rec_title, score in hits:
        card = build_local_card(rec_idx)
        out.append(
            {
                "title": rec_title,
                "score": round(score, 4),
                "tmdb_id": card.tmdb_id,
                "vote_average": card.vote_average,
                "genres": card.genres,
            }
        )
    return out


@app.get("/recommend/describe", response_model=List[DescribeRecItem])
async def recommend_describe(
    query: str = Query(..., min_length=2),
    top_n: int = Query(18, ge=1, le=40),
):
    """Natural language / plot / mood movie finder powered by TfidfVectorizer."""
    hits = tfidf_recommend_by_text(query, top_n=top_n)
    if not hits:
        return []

    cards = await asyncio.gather(
        *(attach_card_for_rec(rec_idx, rec_title) for rec_idx, rec_title, _ in hits)
    )
    return [
        DescribeRecItem(score=round(score, 4), movie=card)
        for (_, _, score), card in zip(hits, cards)
    ]


async def _build_bundle_for_details(
    query_label: str,
    details: TMDBMovieDetails,
    tfidf_top_n: int,
    genre_limit: int,
) -> SearchBundleResponse:
    # 1) TF-IDF recommendations (exact index -> fuzzy title -> text transform fallback)
    hits: List[Tuple[int, str, float]] = []
    if details.tmdb_id < 0:
        hits = tfidf_recommend_by_idx(idx_from_local_id(details.tmdb_id), top_n=tfidf_top_n)
    else:
        local_idx = find_local_idx_by_title(details.title) or find_local_idx_by_title(query_label)
        if local_idx is not None:
            hits = tfidf_recommend_by_idx(local_idx, top_n=tfidf_top_n)
        else:
            genre_str = " ".join(g.get("name", "") for g in details.genres)
            fallback_text = f"{details.title} {details.overview or ''} {genre_str}"
            hits = tfidf_recommend_by_text(
                fallback_text, top_n=tfidf_top_n, exclude_title=details.title
            )

    cards = await asyncio.gather(
        *(attach_card_for_rec(rec_idx, rec_title) for rec_idx, rec_title, _ in hits)
    )
    tfidf_items = [
        TFIDFRecItem(title=rec_title, score=round(score, 4), tmdb=card)
        for (_, rec_title, score), card in zip(hits, cards)
    ]

    # 2) Genre recommendations
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        if details.tmdb_id > 0 and is_tmdb_configured():
            try:
                genre_id = details.genres[0]["id"]
                discover = await tmdb_get(
                    "/discover/movie",
                    {
                        "with_genres": genre_id,
                        "language": "en-US",
                        "sort_by": "popularity.desc",
                        "page": 1,
                    },
                )
                discovered = await tmdb_cards_from_results(
                    discover.get("results", []), limit=genre_limit
                )
                genre_recs = [c for c in discovered if c.tmdb_id != details.tmdb_id]
            except HTTPException:
                genre_recs = []

        if not genre_recs:
            genre_names = [g.get("name", "") for g in details.genres if g.get("name")]
            exclude_idx = idx_from_local_id(details.tmdb_id) if details.tmdb_id < 0 else None
            genre_recs = local_genre_recommendations(
                target_genres=genre_names,
                limit=genre_limit,
                exclude_idx=exclude_idx,
                exclude_title=details.title,
            )

    return SearchBundleResponse(
        query=query_label,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )


@app.get("/movie/bundle/{tmdb_id}", response_model=SearchBundleResponse)
async def movie_bundle_by_id(
    tmdb_id: int,
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """Return movie details + concurrent TF-IDF & genre recommendations for an exact movie ID."""
    details = await tmdb_movie_details(tmdb_id)
    return await _build_bundle_for_details(
        query_label=details.title,
        details=details,
        tfidf_top_n=tfidf_top_n,
        genre_limit=genre_limit,
    )


@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """Backward-compatible search bundle by query string."""
    details: Optional[TMDBMovieDetails] = None

    if is_tmdb_configured():
        try:
            best = await tmdb_search_first(query)
            if best:
                details = await tmdb_movie_details(int(best["id"]))
        except HTTPException:
            details = None

    if details is None:
        local_idx = find_local_idx_by_title(query)
        if local_idx is None:
            raise HTTPException(
                status_code=404, detail=f"No movie found for query: {query}"
            )
        details = build_local_details(local_idx)

    return await _build_bundle_for_details(
        query_label=query,
        details=details,
        tfidf_top_n=tfidf_top_n,
        genre_limit=genre_limit,
    )



@app.get("/movie/bundle/{tmdb_id}", response_model=SearchBundleResponse)
async def movie_bundle_by_id(
    tmdb_id: int,
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """Return movie details + concurrent TF-IDF & genre recommendations for an exact movie ID."""
    details = await tmdb_movie_details(tmdb_id)
    return await _build_bundle_for_details(
        query_label=details.title,
        details=details,
        tfidf_top_n=tfidf_top_n,
        genre_limit=genre_limit,
    )


@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """Backward-compatible search bundle by query string."""
    details: Optional[TMDBMovieDetails] = None

    if is_tmdb_configured():
        try:
            best = await tmdb_search_first(query)
            if best:
                details = await tmdb_movie_details(int(best["id"]))
        except HTTPException:
            details = None

    if details is None:
        local_idx = find_local_idx_by_title(query)
        if local_idx is None:
            raise HTTPException(
                status_code=404, detail=f"No movie found for query: {query}"
            )
        details = build_local_details(local_idx)

    return await _build_bundle_for_details(
        query_label=query,
        details=details,
        tfidf_top_n=tfidf_top_n,
        genre_limit=genre_limit,
    )