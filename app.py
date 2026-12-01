import html
import os
import requests
import streamlit as st

# =============================
# CONFIG
# =============================
DEFAULT_API_BASE = os.getenv("API_BASE", "http://127.0.0.1:8000")
TMDB_IMG = "https://image.tmdb.org/t/p/w500"

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# =============================
# STYLES (modern cinema cards)
# =============================
st.markdown(
    """
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1400px; }
.small-muted { color: #9ca3af; font-size: 0.92rem; }
.movie-title {
    font-size: 0.92rem;
    font-weight: 600;
    line-height: 1.2rem;
    min-height: 2.4rem;
    margin-top: 0.35rem;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
}
.movie-meta {
    font-size: 0.78rem;
    color: #9ca3af;
    margin-bottom: 0.35rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.poster-fallback {
    aspect-ratio: 2 / 3;
    border-radius: 12px;
    padding: 14px;
    background: linear-gradient(155deg, #1e293b 0%, #0f172a 60%, #1e1b4b 100%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    color: #f8fafc;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
}
.poster-fallback-title {
    font-size: 0.98rem;
    font-weight: 700;
    line-height: 1.25rem;
    overflow: hidden;
    display: -webkit-box;
    -webkit-line-clamp: 4;
    -webkit-box-orient: vertical;
}
.poster-fallback-genres {
    font-size: 0.74rem;
    color: #cbd5e1;
    line-height: 1.05rem;
}
.badge-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 10px 0; }
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(99, 102, 241, 0.35);
    color: #c7d2fe;
}
.score-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #6ee7b7;
    margin-bottom: 4px;
}
.card {
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 16px;
    padding: 16px;
    background: rgba(15, 23, 42, 0.35);
}
.tagline-text {
    font-style: italic;
    color: #cbd5e1;
    margin: 4px 0 10px 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================
# STATE + ROUTING
# =============================
if "view" not in st.session_state:
    st.session_state.view = "home"
if "selected_tmdb_id" not in st.session_state:
    st.session_state.selected_tmdb_id = None
if "api_base" not in st.session_state:
    st.session_state.api_base = DEFAULT_API_BASE

qp_view = st.query_params.get("view")
qp_id = st.query_params.get("id")
if qp_view in ("home", "details"):
    st.session_state.view = qp_view
if qp_id:
    try:
        st.session_state.selected_tmdb_id = int(qp_id)
        st.session_state.view = "details"
    except Exception:
        pass


def goto_home():
    st.session_state.view = "home"
    st.query_params["view"] = "home"
    if "id" in st.query_params:
        del st.query_params["id"]
    st.rerun()


def goto_details(tmdb_id: int):
    st.session_state.view = "details"
    st.session_state.selected_tmdb_id = int(tmdb_id)
    st.query_params["view"] = "details"
    st.query_params["id"] = str(int(tmdb_id))
    st.rerun()


# =============================
# API HELPERS
# =============================
@st.cache_data(ttl=60)
def _cached_get_json(api_base: str, path: str, params_key: tuple):
    params = dict(params_key) if params_key else None
    r = requests.get(f"{api_base.rstrip('/')}{path}", params=params, timeout=30)
    if r.status_code >= 400:
        return None, f"HTTP {r.status_code}: {r.text[:300]}"
    return r.json(), None


def api_get_json(api_base: str, path: str, params: dict | None = None, bypass_cache: bool = False):
    try:
        if bypass_cache or path == "/health":
            r = requests.get(f"{api_base.rstrip('/')}{path}", params=params, timeout=30)
            if r.status_code >= 400:
                return None, f"HTTP {r.status_code}: {r.text[:300]}"
            return r.json(), None
        params_key = tuple(sorted((params or {}).items()))
        data, err = _cached_get_json(api_base, path, params_key)
        if err:
            _cached_get_json.clear()
        return data, err
    except Exception as e:
        return None, f"Request failed: {e}"


def render_fallback_poster(title: str, vote_average=None, genres=None):
    safe_title = html.escape(title or "Untitled")
    rating_txt = f"⭐ {float(vote_average):.1f}" if vote_average is not None else "🎬 Movie"
    genre_list = genres or []
    safe_genres = html.escape(" • ".join(genre_list[:3])) if genre_list else "Local Catalog"
    st.markdown(
        f"""
        <div class='poster-fallback'>
            <div style='font-size:0.8rem; opacity:0.85;'>{rating_txt}</div>
            <div class='poster-fallback-title'>{safe_title}</div>
            <div class='poster-fallback-genres'>{safe_genres}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def poster_grid(cards, cols=6, key_prefix="grid"):
    if not cards:
        st.info("No movies to show.")
        return

    rows = (len(cards) + cols - 1) // cols
    idx = 0
    for r in range(rows):
        colset = st.columns(cols)
        for c in range(cols):
            if idx >= len(cards):
                break
            m = cards[idx]
            idx += 1

            tmdb_id = m.get("tmdb_id")
            title = m.get("title", "Untitled")
            poster = m.get("poster_url")
            vote = m.get("vote_average")
            year = (m.get("release_date") or "")[:4]
            genres = m.get("genres") or []
            score = m.get("score")

            with colset[c]:
                if poster:
                    st.image(poster, use_container_width=True)
                else:
                    render_fallback_poster(title, vote_average=vote, genres=genres)

                if score is not None:
                    pct = max(1, min(100, round(float(score) * 100)))
                    st.markdown(
                        f"<div class='score-pill'>Match {pct}%</div>",
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"<div class='movie-title'>{html.escape(title)}</div>",
                    unsafe_allow_html=True,
                )

                meta_parts = []
                if vote is not None:
                    meta_parts.append(f"⭐ {float(vote):.1f}")
                if year:
                    meta_parts.append(year)
                elif genres:
                    meta_parts.append(genres[0])
                meta_text = " · ".join(meta_parts) if meta_parts else "View details"
                st.markdown(
                    f"<div class='movie-meta'>{html.escape(meta_text)}</div>",
                    unsafe_allow_html=True,
                )

                if st.button(
                    "Open",
                    key=f"{key_prefix}_{r}_{c}_{idx}_{tmdb_id}",
                    use_container_width=True,
                ):
                    if tmdb_id is not None:
                        goto_details(tmdb_id)


def to_cards_from_tfidf_items(tfidf_items):
    cards = []
    for x in tfidf_items or []:
        tmdb = x.get("tmdb") or {}
        if tmdb.get("tmdb_id") is not None:
            cards.append(
                {
                    "tmdb_id": tmdb["tmdb_id"],
                    "title": tmdb.get("title") or x.get("title") or "Untitled",
                    "poster_url": tmdb.get("poster_url"),
                    "release_date": tmdb.get("release_date"),
                    "vote_average": tmdb.get("vote_average"),
                    "genres": tmdb.get("genres") or [],
                    "score": x.get("score"),
                }
            )
    return cards


def to_cards_from_describe_items(describe_items):
    cards = []
    for x in describe_items or []:
        m = x.get("movie") or {}
        if m.get("tmdb_id") is not None:
            cards.append(
                {
                    "tmdb_id": m["tmdb_id"],
                    "title": m.get("title") or "Untitled",
                    "poster_url": m.get("poster_url"),
                    "release_date": m.get("release_date"),
                    "vote_average": m.get("vote_average"),
                    "genres": m.get("genres") or [],
                    "score": x.get("score"),
                }
            )
    return cards


# =============================
# ROBUST SEARCH PARSING
# =============================
def parse_tmdb_search_to_cards(data, keyword: str, limit: int = 24):
    keyword_l = keyword.strip().lower()

    if isinstance(data, dict) and "results" in data:
        raw = data.get("results") or []
        raw_items = []
        for m in raw:
            title = (m.get("title") or "").strip()
            tmdb_id = m.get("tmdb_id") if m.get("tmdb_id") is not None else m.get("id")
            poster_path = m.get("poster_path")
            poster_url = m.get("poster_url") or (f"{TMDB_IMG}{poster_path}" if poster_path else None)
            if not title or tmdb_id is None:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": poster_url,
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "genres": m.get("genres") or [],
                }
            )
    elif isinstance(data, list):
        raw_items = []
        for m in data:
            tmdb_id = m.get("tmdb_id") if m.get("tmdb_id") is not None else m.get("id")
            title = (m.get("title") or "").strip()
            if not title or tmdb_id is None:
                continue
            raw_items.append(
                {
                    "tmdb_id": int(tmdb_id),
                    "title": title,
                    "poster_url": m.get("poster_url"),
                    "release_date": m.get("release_date", ""),
                    "vote_average": m.get("vote_average"),
                    "genres": m.get("genres") or [],
                }
            )
    else:
        return [], []

    matched = [x for x in raw_items if keyword_l in x["title"].lower()]
    final_list = matched if matched else raw_items

    suggestions = []
    seen_labels = set()
    for x in final_list[:12]:
        year = (x.get("release_date") or "")[:4]
        rating = f" ★ {float(x['vote_average']):.1f}" if x.get("vote_average") is not None else ""
        label = f"{x['title']} ({year}){rating}" if year else f"{x['title']}{rating}"
        if label not in seen_labels:
            seen_labels.add(label)
            suggestions.append((label, x["tmdb_id"]))

    return suggestions, final_list[:limit]


# =============================
# SIDEBAR
# =============================
with st.sidebar:
    st.markdown("## 🎬 Menu")
    if st.button("🏠 Home", use_container_width=True):
        goto_home()

    st.markdown("---")
    st.markdown("### 🏠 Home Feed")
    home_category = st.selectbox(
        "Category",
        ["popular", "trending", "top_rated", "now_playing", "upcoming"],
        index=0,
    )

    genres_data, _ = api_get_json(st.session_state.api_base, "/genres")
    available_genres = ["All"] + (genres_data.get("genres", []) if isinstance(genres_data, dict) else [])
    selected_genre = st.selectbox("Filter by Genre", available_genres, index=0)

    grid_cols = st.slider("Grid columns", 3, 6, 5)

    st.markdown("---")
    st.markdown("### ⚙️ Backend Status")
    custom_api = st.text_input("API Base URL", value=st.session_state.api_base)
    if custom_api.strip() != st.session_state.api_base:
        st.session_state.api_base = custom_api.strip()

    health_data, health_err = api_get_json(st.session_state.api_base, "/health")
    if health_err or not health_data:
        st.error("🔴 Backend offline")
        st.caption(f"Start FastAPI on `{st.session_state.api_base}`")
    else:
        tmdb_on = health_data.get("tmdb_enabled", False)
        n_movies = health_data.get("local_movies_count", 0)
        if tmdb_on:
            st.success("🟢 Online · TMDB + ML Mode")
        else:
            st.info(f"🟢 Online · Local ML Mode ({n_movies:,} movies)")
            st.caption("Tip: Add `TMDB_API_KEY` in `.env` for live posters.")

    if st.button("🔄 Refresh / Clear Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# =============================
# HEADER
# =============================
st.title("🎬 Movie Recommender")
st.markdown(
    "<div class='small-muted'>TF-IDF Content Similarity • Genre Discovery • AI Plot & Mood Finder</div>",
    unsafe_allow_html=True,
)
st.divider()


# ==========================================================
# VIEW: HOME
# ==========================================================
if st.session_state.view == "home":
    col_search, col_mood = st.columns(2, gap="large")
    with col_search:
        typed = st.text_input(
            "🔎 Search by movie title",
            placeholder="Type: Toy Story, Avatar, Batman, Inception...",
        )
    with col_mood:
        mood_query = st.text_input(
            "✨ Describe a plot, theme, or mood (AI TF-IDF Finder)",
            placeholder="e.g. space travel black hole, animated toys friendship, heist dreams...",
        )

    st.divider()

    # AI PLOT / MOOD FINDER MODE
    if mood_query.strip():
        st.markdown(f"### ✨ AI Matches for: *{html.escape(mood_query.strip())}*")
        desc_data, err = api_get_json(
            st.session_state.api_base,
            "/recommend/describe",
            params={"query": mood_query.strip(), "top_n": 18},
        )
        if err or desc_data is None:
            st.error(f"Plot search failed: {err}")
        else:
            poster_grid(
                to_cards_from_describe_items(desc_data),
                cols=grid_cols,
                key_prefix="mood_results",
            )
        st.stop()

    # TITLE SEARCH MODE
    if typed.strip():
        if len(typed.strip()) < 2:
            st.caption("Type at least 2 characters for suggestions.")
        else:
            data, err = api_get_json(
                st.session_state.api_base,
                "/tmdb/search",
                params={"query": typed.strip()},
            )

            if err or data is None:
                st.error(f"Search failed: {err}")
            else:
                suggestions, cards = parse_tmdb_search_to_cards(
                    data, typed.strip(), limit=24
                )

                if suggestions:
                    labels = ["-- Quick jump to movie --"] + [s[0] for s in suggestions]
                    selected = st.selectbox("Suggestions", labels, index=0)
                    if selected != "-- Quick jump to movie --":
                        label_to_id = {s[0]: s[1] for s in suggestions}
                        goto_details(label_to_id[selected])
                else:
                    st.info("No suggestions found. Try another keyword.")

                st.markdown("### 🔎 Search Results")
                poster_grid(cards, cols=grid_cols, key_prefix="search_results")
        st.stop()

    # HOME FEED MODE
    genre_label = f" · {selected_genre}" if selected_genre != "All" else ""
    st.markdown(
        f"### 🏠 {home_category.replace('_', ' ').title()}{genre_label}"
    )

    feed_params = {"category": home_category, "limit": 24}
    if selected_genre != "All":
        feed_params["genre"] = selected_genre

    home_cards, err = api_get_json(
        st.session_state.api_base, "/home", params=feed_params
    )
    if err or home_cards is None:
        st.error(f"Home feed failed: {err or 'Unknown error'}")
        st.stop()

    poster_grid(home_cards, cols=grid_cols, key_prefix="home_feed")


# ==========================================================
# VIEW: DETAILS
# ==========================================================
elif st.session_state.view == "details":
    tmdb_id = st.session_state.selected_tmdb_id
    if tmdb_id is None:
        st.warning("No movie selected.")
        if st.button("← Back to Home"):
            goto_home()
        st.stop()

    a, b = st.columns([4, 1])
    with a:
        st.markdown("### 📄 Movie Details & Recommendations")
    with b:
        if st.button("← Back to Home", use_container_width=True):
            goto_home()

    bundle, err = api_get_json(
        st.session_state.api_base,
        f"/movie/bundle/{tmdb_id}",
        params={"tfidf_top_n": 12, "genre_limit": 12},
    )
    if err or not bundle:
        st.error(f"Could not load movie bundle: {err or 'Unknown error'}")
        st.stop()

    data = bundle.get("movie_details") or {}
    genre_names = [g.get("name", "") for g in data.get("genres", []) if g.get("name")]

    left, right = st.columns([1, 2.5], gap="large")
    with left:
        if data.get("poster_url"):
            st.image(data["poster_url"], use_container_width=True)
        else:
            render_fallback_poster(
                data.get("title", "Untitled"),
                vote_average=data.get("vote_average"),
                genres=genre_names,
            )

    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"## {html.escape(data.get('title', 'Untitled'))}")

        if data.get("tagline"):
            st.markdown(
                f"<div class='tagline-text'>“{html.escape(data['tagline'])}”</div>",
                unsafe_allow_html=True,
            )

        meta_badges = []
        if data.get("vote_average") is not None:
            meta_badges.append(f"⭐ {float(data['vote_average']):.1f} / 10")
        if data.get("release_date"):
            meta_badges.append(f"📅 {data['release_date']}")
        for g_name in genre_names:
            meta_badges.append(g_name)

        if meta_badges:
            badges_html = "".join(
                f"<span class='badge'>{html.escape(b_txt)}</span>" for b_txt in meta_badges
            )
            st.markdown(f"<div class='badge-row'>{badges_html}</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Overview")
        st.write(data.get("overview") or "No overview available.")
        st.markdown("</div>", unsafe_allow_html=True)

    if data.get("backdrop_url"):
        st.markdown("#### Backdrop")
        st.image(data["backdrop_url"], use_container_width=True)

    st.divider()
    st.markdown("### 🎯 Similar Movies (TF-IDF Content Similarity)")
    poster_grid(
        to_cards_from_tfidf_items(bundle.get("tfidf_recommendations")),
        cols=grid_cols,
        key_prefix="details_tfidf",
    )

    st.markdown("### 🎭 More Like This (Genre Match)")
    poster_grid(
        bundle.get("genre_recommendations", []),
        cols=grid_cols,
        key_prefix="details_genre",
    )
