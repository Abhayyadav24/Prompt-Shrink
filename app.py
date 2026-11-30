import os
import re
import json
import time
import statistics

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import tiktoken
import nltk
from nltk.corpus import stopwords
from google import genai
from google.genai import types
import matplotlib.pyplot as plt

MODEL = "gemini-3.6-flash"

# ------------------------------------------------------------------
# Page configuration + CSS
# ------------------------------------------------------------------
st.set_page_config(page_title="AI Token Optimizer & Benchmark", layout="wide", page_icon="🚀")

st.markdown("""
    <style>
        .main { background-color: #0f111a; }
        h1, h2, h3 { color: #ffffff !important; font-family: 'Segoe UI', sans-serif; font-weight: 700; }
        div[data-testid="stMetricSimpleValue"] { font-size: 2rem !important; font-weight: 700 !important; color: #00ffcc !important; }
        .dashboard-banner {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            padding: 25px; border-radius: 12px; box-shadow: 0 4px 15px rgba(0,0,0,0.3); margin-bottom: 25px; text-align: center;
        }
        .dashboard-banner h1 { margin: 0; font-size: 2.5rem; text-shadow: 2px 2px 4px rgba(0,0,0,0.4); }
        .dashboard-banner p { color: #d1d5db; margin: 5px 0 0 0; font-size: 1.1rem; }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Resources
# ------------------------------------------------------------------
FALLBACK_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with", "about",
    "to", "from", "in", "on", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "this", "that",
    "these", "those", "as", "so", "than", "too", "very", "can", "will", "just", "no", "nor", "not",
}


@st.cache_resource
def load_stopwords():
    """Returns (stopword_set, loaded_from_nltk)."""
    try:
        try:
            return set(stopwords.words("english")), True
        except LookupError:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english")), True
    except Exception:
        return FALLBACK_STOPWORDS, False


@st.cache_resource
def get_encoding():
    return tiktoken.get_encoding("cl100k_base")


def get_default_key():
    """API key from st.secrets or env variable. Never hardcode it in code."""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GEMINI_API_KEY", "")


# ------------------------------------------------------------------
# Token counting
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def count_tokens(text, api_key="", exact=False):
    """Returns (token_count, method). Gemini exact count if requested, else tiktoken estimate."""
    if not text.strip():
        return 0, "none"
    if exact and api_key:
        try:
            client = genai.Client(api_key=api_key)
            res = client.models.count_tokens(model=MODEL, contents=text)
            return int(res.total_tokens), "Gemini (exact)"
        except Exception:
            pass  # fall back to tiktoken below
    return len(get_encoding().encode(text)), "tiktoken (estimate)"


# ------------------------------------------------------------------
# Optimization logic
# ------------------------------------------------------------------
# Only remove real citation markers like [1], [12], [1,2], [3-5], [citation needed], [edit]
CITATION_RE = re.compile(
    r"\[\s*(?:\d+(?:\s*[,\-–]\s*\d+)*|citation needed|clarification needed|edit|note\s*\d+)\s*\]",
    re.IGNORECASE,
)

# Words that change meaning if removed. These are NEVER dropped.
NEGATIONS = {
    "no", "not", "nor", "never", "none", "neither", "cannot", "without",
    "against", "hardly", "barely", "nothing", "nobody", "nowhere",
}

# Extra words kept in Balanced mode (logic / comparison / limiting words)
KEEP_BALANCED = {
    "if", "then", "than", "before", "after", "only", "all", "any", "both", "each",
    "more", "most", "few", "less", "same", "other", "above", "below", "between",
    "until", "while", "because", "off", "over", "under", "up", "down", "out",
}

EDGE_PUNCT = ".,;:!?()[]{}\"'“”‘’-–—"


def clean_citations_and_whitespace(text):
    text = CITATION_RE.sub("", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    return text.strip()


def is_protected(core, lower, sentence_start, mode):
    if lower in NEGATIONS or lower.endswith("n't") or lower.endswith("n’t"):
        return True
    if any(ch.isdigit() for ch in core):
        return True
    if mode == "Balanced (Smart Savings)":
        if lower in KEEP_BALANCED:
            return True
        # Proper nouns / names: capitalised word in the middle of a sentence
        if core[0].isupper() and not sentence_start and lower != "i":
            return True
    return False


def remove_stopwords(text, mode):
    stop_words, _ = load_stopwords()
    out = []
    sentence_start = True

    for raw in text.split():
        core = raw.strip(EDGE_PUNCT)
        if not core:
            out.append(raw)
            continue

        lower = core.lower()
        drop = lower in stop_words and not is_protected(core, lower, sentence_start, mode)

        if drop:
            # Keep trailing sentence punctuation by attaching it to the previous word
            trailing = re.search(r"[.,;:!?]+$", raw)
            if trailing and out and not re.search(r"[.,;:!?]$", out[-1]):
                out[-1] += trailing.group(0)
        else:
            out.append(raw)

        sentence_start = bool(re.search(r"[.!?][\"'”’)]*$", raw))

    result = " ".join(out)
    result = re.sub(r"\s+([.,!?;:])", r"\1", result)
    return result.strip()


def advanced_optimize(text, mode):
    if not text.strip():
        return ""
    cleaned = clean_citations_and_whitespace(text)
    if mode == "Lossless (Safe & Clean)":
        return cleaned
    return remove_stopwords(cleaned, mode)


# ------------------------------------------------------------------
# Gemini call (REAL only, no fake/simulated results)
# ------------------------------------------------------------------
# Temporary server-side errors worth retrying (503 = high demand, 429 = rate limit, etc.)
RETRY_MAX_TRIES = 5
RETRY_CODES = ("503", "429", "500", "504", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED")


def call_with_retry(fn, tries=RETRY_MAX_TRIES):
    """Retries fn() on temporary errors with exponential backoff (1s, 2s, 4s, 8s...)."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            retryable = any(code in str(e) for code in RETRY_CODES)
            if retryable and attempt < tries - 1:
                wait = 2 ** attempt
                st.toast(f"Gemini busy, retrying in {wait}s (attempt {attempt + 2}/{tries})...", icon="⏳")
                time.sleep(wait)
                continue
            raise


def call_gemini(api_key, prompt, max_output_tokens):
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=45000),  # 45 sec, so a call can never hang forever
    )
    config = types.GenerateContentConfig(
        max_output_tokens=max_output_tokens,
        thinking_config=types.ThinkingConfig(thinking_level="low"),  # removes thinking-time noise
    )

    def _single_call():
        # Timer is INSIDE the attempt, so failed attempts and retry waiting
        # time are NOT counted. Only the successful call's latency is measured.
        start = time.perf_counter()
        response = client.models.generate_content(model=MODEL, contents=prompt, config=config)
        return response, time.perf_counter() - start

    response, latency = call_with_retry(_single_call)

    usage = getattr(response, "usage_metadata", None)
    return {
        "text": response.text or "",
        "latency": latency,
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
    }


# ------------------------------------------------------------------
# Copy button (works with one click, has a fallback for blocked clipboard)
# ------------------------------------------------------------------
def copy_button(text, label="📋 Copy Optimized Text"):
    payload = json.dumps(text).replace("</", "<\\/")
    label_js = json.dumps(label)
    html = """
    <button id="copybtn" style="
        width:100%; padding:10px 14px; font-size:15px; font-weight:600; cursor:pointer;
        color:#0f111a; background:#00ffcc; border:none; border-radius:8px;"></button>
    <script>
        const text = __PAYLOAD__;
        const label = __LABEL__;
        const btn = document.getElementById('copybtn');
        btn.textContent = label;

        function fallbackCopy() {
            const t = document.createElement('textarea');
            t.value = text;
            document.body.appendChild(t);
            t.select();
            let ok = false;
            try { ok = document.execCommand('copy'); } catch (e) {}
            document.body.removeChild(t);
            return ok;
        }

        btn.onclick = async () => {
            let ok = false;
            try { await navigator.clipboard.writeText(text); ok = true; }
            catch (e) { ok = fallbackCopy(); }
            btn.textContent = ok ? '✅ Copied!' : '❌ Copy failed, use Download button';
            setTimeout(() => { btn.textContent = label; }, 2000);
        };
    </script>
    """.replace("__PAYLOAD__", payload).replace("__LABEL__", label_js)
    components.html(html, height=55)


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown("""
    <div class="dashboard-banner">
        <h1>PROMPT-SHRINK: ENTERPRISE TOKEN OPTIMIZER</h1>
        <p>B.Tech Major Project • Live LLM Integration & Benchmarking</p>
    </div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
st.sidebar.markdown("### 🎛️ CONTROL PANEL")
st.sidebar.markdown("---")

api_key = st.sidebar.text_input(
    "🔑 Gemini API Key:",
    value=get_default_key(),
    type="password",
    help="Better: put GEMINI_API_KEY in .streamlit/secrets.toml or as an environment variable.",
)

mode = st.sidebar.radio(
    "Select Optimization Strategy:",
    ["Lossless (Safe & Clean)", "Balanced (Smart Savings)", "Aggressive (Max Savings)"],
)

use_exact = st.sidebar.checkbox(
    "Use exact Gemini token count", value=False,
    help="Needs API key. If off, tiktoken (OpenAI tokenizer) is used as an estimate.",
)

price_per_million = st.sidebar.number_input(
    "Input price ($ per 1M tokens)", min_value=0.0, value=0.30, step=0.05,
    help="Check the current Gemini pricing page and update this value.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚡ Benchmark Settings")
runs = st.sidebar.slider("Runs per prompt (average)", 1, 5, 3)
max_out = st.sidebar.number_input(
    "Max output tokens", min_value=16, max_value=2048, value=1024, step=16,
    help="Same limit for both prompts so latency comparison is fair.",
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**💡 System Architecture:**
- **Model:** {MODEL}
- **Mode:** {mode}
""")

_, nltk_ok = load_stopwords()
if not nltk_ok:
    st.sidebar.warning("NLTK stopwords not available, using built-in fallback list.")

# ------------------------------------------------------------------
# Main layout
# ------------------------------------------------------------------
col1, col2 = st.columns(2, gap="large")
optimized_text = ""
user_input = ""

with col1:
    with st.container(border=True):
        st.markdown("### 📥 Input Prompt Workspace")
        user_input = st.text_area(
            "Paste raw prompt or Wikipedia text here:",
            placeholder="Waiting for input string...", height=250, key="raw_input",
        )

        if user_input:
            orig_tokens, orig_method = count_tokens(user_input, api_key, use_exact)
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Raw Token Count", f"{orig_tokens:,}", help=f"Method: {orig_method}")
            with m2:
                st.metric("Est. Base Cost", f"${orig_tokens * price_per_million / 1_000_000:.6f}")

with col2:
    with st.container(border=True):
        st.markdown("### 📤 Optimized Engine Output")

        if user_input:
            # No fixed key here, so the box refreshes correctly when text/mode changes.
            optimized_text = st.text_area(
                "Optimized Data Matrix:", value=advanced_optimize(user_input, mode), height=250
            )

            opt_tokens, opt_method = count_tokens(optimized_text, api_key, use_exact)
            saved_tokens = orig_tokens - opt_tokens
            efficiency = (saved_tokens / orig_tokens) * 100 if orig_tokens > 0 else 0

            m3, m4 = st.columns(2)
            with m3:
                st.metric(
                    "Optimized Tokens", f"{opt_tokens:,}",
                    delta=f"{-saved_tokens:,} ({efficiency:.1f}% saved)", delta_color="inverse",
                    help=f"Method: {opt_method}",
                )
            with m4:
                st.metric("Optimized Cost", f"${opt_tokens * price_per_million / 1_000_000:.6f}")

            # ---- COPY + DOWNLOAD ----
            if optimized_text.strip():
                copy_button(optimized_text)
                st.download_button(
                    "⬇️ Download as .txt", data=optimized_text,
                    file_name="optimized_prompt.txt", mime="text/plain", use_container_width=True,
                )
        else:
            st.info("Waiting for pipeline trigger...")

# ------------------------------------------------------------------
# Live benchmarking
# ------------------------------------------------------------------
st.markdown("---")
st.markdown("## ⚡ Live LLM Benchmarking & Latency Analysis")

if user_input and optimized_text.strip():
    if st.button("🔥 Run Live Benchmark Test", type="primary"):
        if not api_key:
            st.error("Please enter your Gemini API key in the sidebar to run the benchmark.")
        else:
            raw_runs, opt_runs = [], []
            try:
                with st.spinner(f"Running {runs} call(s) each for raw and optimized prompt..."):
                    for _ in range(runs):
                        raw_runs.append(call_gemini(api_key, user_input, max_out))
                        opt_runs.append(call_gemini(api_key, optimized_text, max_out))

                raw_lat = statistics.mean(r["latency"] for r in raw_runs)
                opt_lat = statistics.mean(r["latency"] for r in opt_runs)

                st.session_state["bench"] = {
                    "raw_lat": raw_lat,
                    "opt_lat": opt_lat,
                    "raw_resp": raw_runs[-1]["text"],
                    "opt_resp": opt_runs[-1]["text"],
                    "raw_api_tokens": raw_runs[-1]["prompt_tokens"],
                    "opt_api_tokens": opt_runs[-1]["prompt_tokens"],
                    "runs": runs,
                    "mode": mode,
                }
                st.session_state.setdefault("history", []).append({
                    "Time": time.strftime("%H:%M:%S"),
                    "Mode": mode,
                    "Runs": runs,
                    "Max Output Tokens": max_out,
                    "Raw Tokens": orig_tokens,
                    "Optimized Tokens": opt_tokens,
                    "Tokens Saved %": round(efficiency, 1),
                    "Raw Latency (s)": round(raw_lat, 2),
                    "Optimized Latency (s)": round(opt_lat, 2),
                })
            except Exception as e:
                st.error(f"Gemini API call failed: {e}")
                st.info("No fake/simulated data is shown. Check your API key, quota and internet, then try again.")

bench = st.session_state.get("bench")
if bench:
    raw_lat, opt_lat = bench["raw_lat"], bench["opt_lat"]
    diff = raw_lat - opt_lat
    speedup = (diff / raw_lat) * 100 if raw_lat > 0 else 0.0

    st.caption(f"Average of {bench['runs']} run(s) per prompt • Mode used: {bench['mode']}")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.metric("Raw Prompt Latency", f"{raw_lat:.2f} s")
    with b2:
        st.metric("Optimized Latency", f"{opt_lat:.2f} s", delta=f"{-diff:.2f} s", delta_color="inverse")
    with b3:
        label = "Faster" if speedup >= 0 else "Slower"
        st.metric("Inference Speedup", f"{abs(speedup):.1f}% {label}")

    if bench["raw_api_tokens"] is not None and bench["opt_api_tokens"] is not None:
        st.caption(
            f"Tokens billed by Gemini API → Raw: {bench['raw_api_tokens']:,} | "
            f"Optimized: {bench['opt_api_tokens']:,}"
        )

    if abs(speedup) < 10:
        st.info("Latency difference is small. Network and output length add noise, "
                "so token savings (cost) are the more reliable result than speed.")

    st.markdown("### 📊 Speed Comparison Graph")
    fig, ax = plt.subplots(figsize=(6, 2.2))
    fig.patch.set_facecolor("#1a1c24")
    ax.set_facecolor("#1a1c24")

    bars = ax.barh(["Raw Prompt", "Optimized Prompt"], [raw_lat, opt_lat],
                   color=["#ff4b4b", "#00ffcc"], height=0.45)
    ax.set_xlabel("Latency (Seconds)", color="white")
    ax.tick_params(colors="white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2d313f")
    ax.spines["bottom"].set_color("#2d313f")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.2f}s",
                va="center", ha="left", color="white", fontweight="bold")
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("🔍 View Engine Output Track Responses"):
        r1, r2 = st.columns(2)
        with r1:
            st.text_area("Response (Raw Prompt)", bench["raw_resp"], height=150, disabled=True)
        with r2:
            st.text_area("Response (Optimized Prompt)", bench["opt_resp"], height=150, disabled=True)

history = st.session_state.get("history")
if history:
    st.markdown("### 🗂️ Benchmark History")
    df = pd.DataFrame(history)
    st.dataframe(df, use_container_width=True)
    st.download_button("⬇️ Download history (CSV)", df.to_csv(index=False),
                       file_name="benchmark_history.csv", mime="text/csv")
