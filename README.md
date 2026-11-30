# 🚀 Prompt-Shrink: Enterprise Token Optimizer

B.Tech Final Year Major Project: a Streamlit web app that **reduces the token count of LLM prompts** and **benchmarks the result live** against the Google Gemini API.

## ✨ Features

- **3 optimization strategies**
  - **Lossless**: removes citation markers (`[1]`, `[citation needed]`) and extra whitespace only
  - **Balanced**: also removes stopwords but keeps negations, numbers, logic words and proper nouns
  - **Aggressive**: maximum stopword removal (negations and numbers are still protected)
- **Token counting**: exact count via Gemini API, or estimate via `tiktoken`
- **Cost estimation** based on price per 1M tokens
- **Live benchmark**: runs raw vs optimized prompt on Gemini, averages latency over multiple runs
- **Retry with exponential backoff** for 503 / 429 errors
- **Copy / Download** optimized text, **history table** with CSV export
- Only real API results are shown, no simulated data

## 🛠️ Tech Stack

Python • Streamlit • Google Gemini API (`google-genai`) • tiktoken • NLTK • Pandas • Matplotlib

## 📁 Project Structure

```
prompt-shrink/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── .streamlit/
    └── secrets.toml.example
```

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/prompt-shrink.git
cd prompt-shrink

# 2. (Optional) virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

## 🔑 API Key Setup

Get a free key from [Google AI Studio](https://aistudio.google.com/apikey), then use **any one** method:

1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste your key, **or**
2. Set environment variable `GEMINI_API_KEY`, **or**
3. Paste the key directly in the app sidebar.

> ⚠️ Never commit your real API key to GitHub.

## ▶️ Run

```bash
streamlit run app.py
```

## 📌 Notes

- Token savings (cost) are a more reliable result than latency, because network and output length add noise.
- The model name is set in the `MODEL` variable at the top of `app.py`. Change it if your API key supports a different Gemini model.

## 👤 Author

**YOUR NAME** • B.Tech (Your Branch), Your College • [LinkedIn](https://linkedin.com/in/your-profile)

## 📄 License

MIT License
