# 🎬 Movie Recommender System

A full-stack content-based **Movie Recommendation Web Application** built with **FastAPI**, **Streamlit**, and **Scikit-Learn**, powered by a **45,447-movie** TF-IDF NLP model and **TMDB API v3** integration.

## ✨ Key Features
- **TF-IDF Content Similarity**: Recommends movies using a pre-trained `TfidfVectorizer` (`50,000` unigram/bigram features) and fast `O(N)` `np.argpartition` cosine similarity ranking.
- **AI Plot / Mood Finder (`/recommend/describe`)**: Enter a natural-language theme or plot description (e.g., *"space travel black hole"* or *"animated toys adventure"*) to discover matching movies.
- **Live TMDB Integration + Local ML Fallback**: Fetches live posters, backdrops, trending/popular/top-rated/upcoming feeds when `TMDB_API_KEY` is configured in `.env`, and gracefully falls back to the 45,447-movie local dataset if offline.
- **Genre Filtering & Recommendations**: Filter feeds by genre or explore genre-matched recommendations on the movie details view.

## 🧱 Tech Stack
- **Backend**: FastAPI, Uvicorn, Pydantic, HTTPX, Python-Dotenv
- **Frontend**: Streamlit, Requests
- **ML / Data**: Pandas, NumPy, SciPy, Scikit-Learn, NLTK

## 🚀 Run Locally

1. **Install dependencies**
   ```bash
   pip install -r requirement.txt
   ```

2. **Configure environment (optional for live TMDB posters)**
   Copy `.env.example` to `.env` and add your TMDB API key:
   ```env
   TMDB_API_KEY=your_tmdb_api_key_here
   ```

3. **Start the FastAPI backend**
   ```bash
   python -m uvicorn main:app --host 127.0.0.1 --port 8000
   ```

4. **Start the Streamlit frontend**
   ```bash
   python -m streamlit run app.py --server.port 8501
   ```
   Open **http://127.0.0.1:8501** in your browser.
