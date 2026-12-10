"use strict";

/*
 * CineLens web UI — plain JavaScript, no frameworks.
 *
 * Data contract (produced by `python -m src.cinelens.export`):
 *   data/movies.json    { version, bayesian: {m, global_mean}, movies: [...] }
 *   data/neighbors.json { version, top_k, field_order: [...], weights,
 *                         neighbors: { "<tmdbId>": [[tmdbId, score, summary, contributions], ...] } }
 *
 * `contributions` aligns to field_order: [genres, keywords, cast, director, overview].
 * The page fetches movies.json for search, then lazily fetches neighbors.json
 * (the big file) the first time a film is selected. Both sliders re-rank the
 * exported top-20 pool in the browser — no server round-trips.
 */

const FIELD_LABELS = {
  genres: "genres",
  keywords: "keywords",
  cast: "cast",
  director: "director",
  overview: "plot",
};

const state = {
  movies: [],
  byId: new Map(),
  neighbors: null,
  neighborsPromise: null,
  current: null,
  suggestions: [],
  activeSuggestion: -1,
  simCache: new Map(),
};

const els = {
  input: document.getElementById("movieSearch"),
  suggestions: document.getElementById("suggestions"),
  status: document.getElementById("status"),
  results: document.getElementById("results"),
  emptyState: document.getElementById("emptyState"),
  resultsHeading: document.getElementById("resultsHeading"),
  queryPanel: document.getElementById("queryPanel"),
  quality: document.getElementById("qualitySlider"),
  diversity: document.getElementById("diversitySlider"),
  qualityValue: document.getElementById("qualityValue"),
  diversityValue: document.getElementById("diversityValue"),
  themeToggle: document.getElementById("themeToggle"),
};

/* ------------------------------------------------------------------ utils */

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function normalizeText(text) {
  return (text || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

function movieLabel(movie) {
  return movie.year ? `${movie.title} (${movie.year})` : movie.title;
}

function setStatus(html, isError = false) {
  els.status.innerHTML = html;
  els.status.classList.toggle("error", isError);
}

function setLoading(text) {
  setStatus(`<span class="spinner" aria-hidden="true"></span>${escapeHtml(text)}`);
}

function fileProtocolHint() {
  if (window.location.protocol === "file:") {
    return " Tip: browsers block fetch() from file:// pages — serve the folder instead, e.g. " +
      "<code>python -m http.server 8000 --directory web</code> then open http://localhost:8000.";
  }
  return "";
}

/* ------------------------------------------------------------ data loading */

async function loadMovies() {
  setLoading("Loading catalogue…");
  const response = await fetch("data/movies.json");
  if (!response.ok) throw new Error(`movies.json: HTTP ${response.status}`);
  const payload = await response.json();
  state.movies = payload.movies;
  state.byId = new Map(payload.movies.map((movie) => [movie.id, movie]));
  setStatus(
    `${state.movies.length.toLocaleString()} films loaded. Pick one above — ` +
    `its neighbours load on demand.`
  );
}

function loadNeighbors() {
  if (state.neighbors) return Promise.resolve(state.neighbors);
  if (!state.neighborsPromise) {
    setLoading("Loading neighbours (10.95 MB, one time only)…");
    state.neighborsPromise = fetch("data/neighbors.json")
      .then((response) => {
        if (!response.ok) throw new Error(`neighbors.json: HTTP ${response.status}`);
        return response.json();
      })
      .then((payload) => {
        state.fieldOrder = payload.field_order;
        state.neighbors = payload.neighbors;
        return state.neighbors;
      });
  }
  return state.neighborsPromise;
}

/* ------------------------------------------------------------------ search */

function searchScore(queryNorm, titleNorm) {
  if (!queryNorm) return 0;
  if (titleNorm === queryNorm) return 100;
  if (titleNorm.startsWith(queryNorm)) return 90;
  if (titleNorm.includes(queryNorm)) return 75;
  const titleTokens = titleNorm.split(" ");
  const queryTokens = queryNorm.split(" ");
  if (queryTokens.every((qt) => titleTokens.some((tt) => tt.startsWith(qt)))) return 65;
  if (queryTokens.some((qt) => titleTokens.some((tt) => tt.startsWith(qt)))) return 40;
  return 0;
}

function findSuggestions(query, limit = 8) {
  const queryNorm = normalizeText(query);
  if (!queryNorm) return [];
  return state.movies
    .map((movie) => ({ movie, score: searchScore(queryNorm, normalizeText(movie.title)) }))
    .filter((hit) => hit.score > 0)
    .sort((a, b) => b.score - a.score || b.movie.weighted_rating - a.movie.weighted_rating)
    .slice(0, limit)
    .map((hit) => hit.movie);
}

function renderSuggestions() {
  const items = state.suggestions;
  els.suggestions.innerHTML = items
    .map((movie, i) => {
      const active = i === state.activeSuggestion ? " active" : "";
      return `<li role="option" data-index="${i}" class="${active}" aria-selected="${i === state.activeSuggestion}">` +
        `<span>${escapeHtml(movie.title)}</span><span class="yr">${movie.year ?? ""}</span></li>`;
    })
    .join("");
  const open = items.length > 0 && document.activeElement === els.input;
  els.suggestions.hidden = !open;
  els.input.setAttribute("aria-expanded", String(open));
  if (open) {
    els.suggestions.querySelectorAll("li").forEach((li) => {
      li.addEventListener("mousedown", (event) => {
        event.preventDefault();
        selectMovie(items[Number(li.dataset.index)]);
      });
    });
  }
}

function refreshSuggestions() {
  state.suggestions = findSuggestions(els.input.value);
  state.activeSuggestion = state.suggestions.length ? 0 : -1;
  renderSuggestions();
}

function closeSuggestions() {
  state.suggestions = [];
  state.activeSuggestion = -1;
  els.suggestions.hidden = true;
  els.input.setAttribute("aria-expanded", "false");
}

/* --------------------------------------------------------------- re-ranking */

function normalized(value, min, max) {
  if (max === min) return 0.5;
  return (value - min) / (max - min);
}

function pairSimilarity(idA, idB) {
  const key = idA < idB ? `${idA}_${idB}` : `${idB}_${idA}`;
  if (state.simCache.has(key)) return state.simCache.get(key);
  const find = (from, to) => {
    const entries = state.neighbors?.[String(from)] || [];
    const hit = entries.find((entry) => entry[0] === to);
    return hit ? hit[1] : 0;
  };
  const value = Math.max(find(idA, idB), find(idB, idA));
  state.simCache.set(key, value);
  return value;
}

function rankedCandidates(movie) {
  const entries = state.neighbors?.[String(movie.id)] || [];
  const pool = entries
    .map(([candId, score, summary, contributions]) => ({
      movie: state.byId.get(candId),
      score,
      summary,
      contributions,
    }))
    .filter((item) => item.movie);

  if (!pool.length) return [];

  const sims = pool.map((item) => item.score);
  const quals = pool.map((item) => item.movie.weighted_rating);
  const simMin = Math.min(...sims), simMax = Math.max(...sims);
  const qMin = Math.min(...quals), qMax = Math.max(...quals);
  const qualityT = Number(els.quality.value) / 100;
  const diversityT = Number(els.diversity.value) / 100;

  pool.forEach((item) => {
    const simNorm = normalized(item.score, simMin, simMax);
    const qualNorm = normalized(item.movie.weighted_rating, qMin, qMax);
    item.blended = (1 - qualityT) * simNorm + qualityT * qualNorm;
  });

  if (diversityT === 0) {
    return pool.sort((a, b) => b.blended - a.blended).slice(0, 10);
  }

  // Greedy MMR: balance blended relevance against similarity to films already
  // chosen, so near-duplicate sequels don't fill the whole list.
  const selected = [];
  const remaining = [...pool];
  while (selected.length < 10 && remaining.length) {
    let bestIndex = 0;
    let bestValue = -Infinity;
    remaining.forEach((item, idx) => {
      const redundancy = selected.length
        ? Math.max(...selected.map((chosen) => pairSimilarity(item.movie.id, chosen.movie.id)))
        : 0;
      const value = (1 - diversityT) * item.blended - diversityT * redundancy;
      if (value > bestValue) {
        bestValue = value;
        bestIndex = idx;
      }
    });
    selected.push(remaining.splice(bestIndex, 1)[0]);
  }
  return selected;
}

/* ---------------------------------------------------------------- rendering */

function barsHtml(item) {
  const score = item.score || 1;
  const rows = (state.fieldOrder || [])
    .map((field, i) => {
      const value = item.contributions?.[i] ?? 0;
      const pct = Math.min(100, Math.round((100 * value) / score));
      return `<div class="barrow"><span>${escapeHtml(FIELD_LABELS[field] || field)}</span>` +
        `<span class="track"><span class="fill" style="display:block;width:${pct}%"></span></span>` +
        `<span class="pct">${value > 0 ? pct + "%" : ""}</span></div>`;
    })
    .join("");
  return `<div class="bars" aria-label="Score contribution by field">${rows}</div>`;
}

function cardHtml(item) {
  const movie = item.movie;
  const genres = (movie.genres || []).slice(0, 4)
    .map((genre) => `<li>${escapeHtml(genre)}</li>`).join("");
  const snippet = (movie.overview || "").slice(0, 150);
  return `<article class="card" tabindex="0" role="button" data-movie-id="${movie.id}" aria-label="Explore ${escapeHtml(movieLabel(movie))}">` +
    `<div class="topline"><h3>${escapeHtml(movieLabel(movie))}</h3>` +
    `<span class="score" title="Cosine similarity to the selected film">${item.score.toFixed(2)}</span></div>` +
    `<div class="rating">★ ${movie.weighted_rating.toFixed(2)} weighted · ${escapeHtml(movie.vote_average)} from ${Number(movie.vote_count).toLocaleString()} votes</div>` +
    (genres ? `<ul class="chips">${genres}</ul>` : "") +
    `<div class="reason"><strong>Why this:</strong> ${escapeHtml(item.summary)}</div>` +
    barsHtml(item) +
    (snippet ? `<p class="snippet">${escapeHtml(snippet)}${movie.overview.length > 150 ? "…" : ""}</p>` : "") +
    `</article>`;
}

function renderQueryPanel(movie) {
  const genres = (movie.genres || []).map((g) => `<li>${escapeHtml(g)}</li>`).join("");
  const people = [
    movie.director?.length ? `Directed by ${movie.director.map(escapeHtml).join(", ")}` : "",
    movie.cast?.length ? `Starring ${movie.cast.slice(0, 3).map(escapeHtml).join(", ")}` : "",
  ].filter(Boolean).join(" · ");
  els.queryPanel.hidden = false;
  els.queryPanel.innerHTML =
    `<h2>Because you watched <em>${escapeHtml(movie.title)}</em>${movie.year ? ` (${movie.year})` : ""}</h2>` +
    (people ? `<p class="meta">${people}</p>` : "") +
    (genres ? `<ul class="chips">${genres}</ul>` : "") +
    (movie.overview ? `<p class="overview">${escapeHtml(movie.overview)}</p>` : "") +
    `<p class="meta">★ ${movie.weighted_rating.toFixed(2)} weighted rating (${escapeHtml(movie.vote_average)} average, ${Number(movie.vote_count).toLocaleString()} votes)</p>`;
}

function renderResults() {
  if (!state.current || !state.neighbors) return;
  const ranked = rankedCandidates(state.current);
  els.resultsHeading.hidden = false;
  els.emptyState.hidden = ranked.length > 0;
  els.results.innerHTML = ranked.map(cardHtml).join("");
  setStatus(
    `Top ${ranked.length} of the exported top-20 for <strong>${escapeHtml(movieLabel(state.current))}</strong> — ` +
    `re-ranked live by the sliders. Click any card to explore from there.`
  );
}

function showSkeletons(count = 10) {
  els.resultsHeading.hidden = false;
  els.emptyState.hidden = true;
  els.results.innerHTML = Array.from({ length: count }, () => `<div class="skeleton"></div>`).join("");
}

function updateUrl(movie) {
  try {
    const url = new URL(window.location.href);
    url.searchParams.set("movie", movie.title);
    url.searchParams.delete("id");
    window.history.replaceState({}, "", url);
  } catch {
    /* file:// histories can refuse replaceState — the UI still works without it */
  }
}

async function selectMovie(movie) {
  if (!movie) return;
  state.current = movie;
  state.simCache.clear();
  els.input.value = movieLabel(movie);
  closeSuggestions();
  updateUrl(movie);
  renderQueryPanel(movie);
  showSkeletons();
  try {
    await loadNeighbors();
    renderResults();
  } catch (error) {
    els.results.innerHTML = "";
    els.emptyState.hidden = false;
    els.emptyState.textContent = "Could not load neighbours.json." + fileProtocolHint();
    setStatus(`Failed to load neighbours: ${escapeHtml(error.message)}.${fileProtocolHint()}`, true);
  }
}

/* ------------------------------------------------------------------- theme */

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  els.themeToggle.textContent = theme === "dark" ? "☀️ Light" : "🌙 Dark";
  try { localStorage.setItem("cinelens-theme", theme); } catch { /* private mode */ }
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("cinelens-theme"); } catch { /* ignore */ }
  applyTheme(saved === "light" ? "light" : "dark");
  els.themeToggle.addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  });
}

/* -------------------------------------------------------------------- init */

function syncSliderLabels() {
  els.qualityValue.textContent = `quality ${els.quality.value}%`;
  els.diversityValue.textContent = `diversity ${els.diversity.value}%`;
}

function bindEvents() {
  els.input.addEventListener("input", refreshSuggestions);
  els.input.addEventListener("focus", () => {
    if (els.input.value.trim()) refreshSuggestions();
  });
  els.input.addEventListener("blur", () => setTimeout(closeSuggestions, 130));
  els.input.addEventListener("keydown", (event) => {
    if (event.key === "ArrowDown" && state.suggestions.length) {
      event.preventDefault();
      state.activeSuggestion = (state.activeSuggestion + 1) % state.suggestions.length;
      renderSuggestions();
    } else if (event.key === "ArrowUp" && state.suggestions.length) {
      event.preventDefault();
      state.activeSuggestion =
        (state.activeSuggestion - 1 + state.suggestions.length) % state.suggestions.length;
      renderSuggestions();
    } else if (event.key === "Enter") {
      const pick = state.suggestions[state.activeSuggestion] || state.suggestions[0];
      if (pick) selectMovie(pick);
    } else if (event.key === "Escape") {
      closeSuggestions();
    }
  });

  const onSlider = () => {
    syncSliderLabels();
    if (state.current && state.neighbors) renderResults();
  };
  els.quality.addEventListener("input", onSlider);
  els.diversity.addEventListener("input", onSlider);

  els.results.addEventListener("click", (event) => {
    const card = event.target.closest("[data-movie-id]");
    if (card) selectMovie(state.byId.get(Number(card.dataset.movieId)));
  });
  els.results.addEventListener("keydown", (event) => {
    const card = event.target.closest("[data-movie-id]");
    if (card && (event.key === "Enter" || event.key === " ")) {
      event.preventDefault();
      selectMovie(state.byId.get(Number(card.dataset.movieId)));
    }
  });
}

async function restoreFromUrl() {
  const params = new URLSearchParams(window.location.search);
  const byIdParam = params.get("id");
  const byTitle = params.get("movie");
  let movie = null;
  if (byIdParam) movie = state.byId.get(Number(byIdParam));
  if (!movie && byTitle) {
    const wanted = normalizeText(byTitle);
    movie = state.movies.find((candidate) => normalizeText(candidate.title) === wanted) || null;
  }
  if (movie) await selectMovie(movie);
}

async function init() {
  initTheme();
  bindEvents();
  syncSliderLabels();
  try {
    await loadMovies();
    await restoreFromUrl();
  } catch (error) {
    setStatus(`Failed to load catalogue: ${escapeHtml(error.message)}.${fileProtocolHint()}`, true);
  }
}

init();
