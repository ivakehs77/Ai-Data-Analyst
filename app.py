import html
import io
import os
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover - handled in UI
    genai = None


load_dotenv()

st.set_page_config(page_title="AI Data Analyzer", page_icon="📊", layout="wide")

DEFAULT_MODEL = "gemini-2.5-flash"
FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-flash-latest")
MAX_INLINE_ROWS = 200
MAX_INLINE_COLUMNS = 30
IGNORED_COLUMN_TOKENS = {"mg", "g", "oz", "dv"}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

    :root {
        --bg-top: #fff2d7;
        --bg-mid: #ffb56b;
        --bg-deep: #16324f;
        --ink: #fffaf0;
        --muted: #d8e7ff;
        --card: rgba(7, 17, 30, 0.74);
        --card-strong: rgba(9, 13, 22, 0.82);
        --line: rgba(255, 255, 255, 0.12);
        --accent: #ffd166;
        --accent-2: #8df0cc;
    }

    .stApp {
        font-family: "Space Grotesk", sans-serif;
        background:
            radial-gradient(circle at 12% 10%, rgba(255, 242, 215, 0.95), transparent 20%),
            radial-gradient(circle at 88% 12%, rgba(255, 209, 102, 0.38), transparent 18%),
            radial-gradient(circle at 82% 78%, rgba(141, 240, 204, 0.18), transparent 16%),
            linear-gradient(145deg, var(--bg-top) 0%, var(--bg-mid) 34%, #597fd0 62%, var(--bg-deep) 100%);
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    h1, h2, h3, label, p, li, span, div {
        font-family: "Space Grotesk", sans-serif !important;
    }

    .hero-card,
    .panel-card,
    .answer-card,
    .metric-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 28px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 24px 60px rgba(8, 15, 35, 0.22);
        backdrop-filter: blur(14px);
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }

    .hero-card:hover,
    .panel-card:hover,
    .answer-card:hover,
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 28px 70px rgba(8, 15, 35, 0.28);
        border-color: rgba(255, 255, 255, 0.2);
    }

    .hero-card {
        position: relative;
        overflow: hidden;
        text-align: center;
        padding: 2.5rem 1.5rem 2rem 1.5rem;
        margin-bottom: 1.1rem;
    }

    .hero-card::before {
        content: "";
        position: absolute;
        inset: auto -6% -30% auto;
        width: 260px;
        height: 260px;
        background: radial-gradient(circle, rgba(255, 209, 102, 0.32), transparent 70%);
        pointer-events: none;
    }

    .hero-eyebrow {
        letter-spacing: 0.18em;
        text-transform: uppercase;
        font-size: 0.8rem;
        color: var(--accent);
        opacity: 0.9;
    }

    .hero-title {
        font-size: 3.6rem;
        line-height: 0.98;
        font-weight: 800;
        color: #ffffff;
        margin: 0.65rem 0 0.45rem 0;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: var(--muted);
        max-width: 720px;
        margin: 0 auto;
    }

    .info-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.95rem;
        margin-top: 1.4rem;
    }

    .info-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 20px;
        padding: 1rem 1.05rem;
        color: #f5f8ff;
        text-align: left;
    }

    .info-pill strong {
        display: block;
        font-size: 1rem;
        margin-bottom: 0.2rem;
    }

    .upload-note {
        color: rgba(255, 250, 240, 0.86);
        margin: 0.4rem 0 0.85rem 0;
    }

    .section-title {
        color: #ffffff;
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }

    .section-copy {
        color: var(--muted);
        margin-bottom: 0.2rem;
    }

    .metric-card {
        padding: 1rem 1.05rem;
        margin-bottom: 0.9rem;
    }

    .metric-label {
        color: var(--muted);
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-bottom: 0.28rem;
    }

    .metric-value {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        line-height: 1;
    }

    .metric-subtle {
        color: rgba(255, 250, 240, 0.72);
        font-size: 0.92rem;
        margin-top: 0.35rem;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin: 0.9rem 0 0.2rem 0;
    }

    .chip {
        background: rgba(255, 255, 255, 0.08);
        color: #fff7e8;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 999px;
        padding: 0.48rem 0.82rem;
        font-size: 0.9rem;
    }

    .answer-card {
        margin-top: 1rem;
        background: linear-gradient(145deg, rgba(9, 13, 22, 0.9), rgba(18, 36, 59, 0.78));
    }

    .answer-label {
        color: var(--accent-2);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.8rem;
        margin-bottom: 0.45rem;
    }

    .answer-body {
        color: #f7fbff;
        line-height: 1.7;
        font-size: 1rem;
    }

    div[data-testid="stFileUploader"] {
        background: var(--card-strong);
        border: 1px dashed rgba(255, 255, 255, 0.2);
        border-radius: 24px;
        padding: 1rem;
        transition: border-color 180ms ease, transform 180ms ease;
    }

    div[data-testid="stFileUploader"]:hover {
        border-color: rgba(255, 209, 102, 0.7);
        transform: translateY(-2px);
    }

    div[data-testid="stFileUploader"] section {
        padding: 1.1rem 0.7rem;
    }

    div[data-testid="stTextArea"] > div > div {
        border: none;
    }

    div[data-testid="stTextArea"] textarea {
        background: rgba(8, 17, 30, 0.82);
        border-radius: 22px;
        color: #ffffff;
        padding: 1rem 1rem 1.1rem 1rem;
        min-height: 150px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: inset 0 0 0 1px transparent;
    }

    div[data-testid="stTextArea"] textarea:focus {
        border-color: rgba(255, 209, 102, 0.75);
        box-shadow: 0 0 0 1px rgba(255, 209, 102, 0.2);
    }

    div.stButton > button {
        width: 100%;
        border-radius: 999px;
        padding: 0.85rem 1.15rem;
        font-weight: 700;
        border: none;
        background: linear-gradient(135deg, #ffe39b 0%, #ffd166 45%, #ffb84d 100%);
        color: #31210a;
        box-shadow: 0 12px 30px rgba(255, 184, 77, 0.25);
        transition: transform 160ms ease, box-shadow 160ms ease, filter 160ms ease;
    }

    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 18px 34px rgba(255, 184, 77, 0.35);
        filter: saturate(1.05);
    }

    div[data-testid="stDataFrame"] {
        border-radius: 20px;
        overflow: hidden;
    }

    div[data-testid="column"] {
        gap: 0.9rem;
    }

    [data-testid="stNotification"] {
        border-radius: 18px;
    }

    @media (max-width: 900px) {
        .hero-title {
            font-size: 2.6rem;
        }

        .info-grid {
            grid-template-columns: 1fr;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_csv(uploaded_file) -> pd.DataFrame:
    file_bytes = uploaded_file.getvalue()
    return pd.read_csv(io.BytesIO(file_bytes))


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def to_numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    cleaned = (
        df[column]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def matched_numeric_columns(question: str, df: pd.DataFrame) -> list[str]:
    question_text = normalize_text(question)
    question_tokens = set(question_text.split())
    matches = []
    for column in df.columns:
        numeric_series = to_numeric_series(df, column)
        if numeric_series.notna().sum() == 0:
            continue

        column_tokens = {
            token for token in normalize_text(column).split() if token not in IGNORED_COLUMN_TOKENS
        }
        if not column_tokens:
            continue

        if column_tokens.issubset(question_tokens) or all(token in question_text for token in column_tokens):
            matches.append(column)

    return matches


def ranking_context(df: pd.DataFrame, question: str) -> str:
    matched_columns = matched_numeric_columns(question, df)
    if not matched_columns:
        return ""

    work_df = df.copy()
    for column in matched_columns:
        work_df[column] = to_numeric_series(work_df, column)

    identifier_columns = [col for col in ["Beverage", "Beverage_prep", "name", "id"] if col in work_df.columns]
    if not identifier_columns:
        identifier_columns = list(work_df.columns[:2])

    sections = []
    for column in matched_columns[:3]:
        top_rows = (
            work_df.dropna(subset=[column])
            .sort_values(by=column, ascending=False)
            [identifier_columns + [column]]
            .head(5)
            .to_string(index=False)
        )
        sections.append(f"Top rows by {column}:\n{top_rows}")

    if len(matched_columns) >= 2:
        score_columns = matched_columns[:3]
        score_df = work_df.dropna(subset=score_columns).copy()
        if not score_df.empty:
            normalized_scores = []
            for column in score_columns:
                series = score_df[column]
                min_val = series.min()
                max_val = series.max()
                if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
                    normalized_scores.append(pd.Series(0.0, index=score_df.index))
                else:
                    normalized_scores.append((series - min_val) / (max_val - min_val))

            score_df["combined_score"] = sum(normalized_scores) / len(normalized_scores)
            combined_rows = (
                score_df.sort_values(by="combined_score", ascending=False)
                [identifier_columns + score_columns + ["combined_score"]]
                .head(5)
                .to_string(index=False)
            )
            sections.append(
                "Best balanced rows across "
                + ", ".join(score_columns)
                + " (higher combined_score means stronger across all matched metrics):\n"
                + combined_rows
            )

    return "\n\nStructured ranking hints:\n" + "\n\n".join(sections)


def dataframe_context(df: pd.DataFrame) -> str:
    numeric_summary = df.describe(include="all").fillna("").to_string()
    missing = df.isna().sum().to_string()
    if len(df) <= MAX_INLINE_ROWS and len(df.columns) <= MAX_INLINE_COLUMNS:
        row_context = df.to_csv(index=False)
        row_context_label = "Full dataset rows (CSV):"
    else:
        preview_rows = min(len(df), 25)
        row_context = df.head(preview_rows).to_csv(index=False)
        row_context_label = f"Sample rows (first {preview_rows}, CSV):"

    return f"""
Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns

Columns and dtypes:
{df.dtypes.to_string()}

Missing values by column:
{missing}

Summary statistics:
{numeric_summary}

{row_context_label}
{row_context}
""".strip()


def build_prompt(question: str, df: pd.DataFrame) -> str:
    context = dataframe_context(df)
    rankings = ranking_context(df, question)
    return f"""
You are an expert data analyst. Answer using only the dataset context below.
Use the actual column names and rows provided.

When a user asks a comparative question such as "who did well with less study hours and attendance",
do not require a perfect exact match unless the user explicitly asks for one.
Instead:
1. Infer the likely meaning from the available columns.
2. Compare the relevant rows.
3. Name the best-fit record or top 2 candidates.
4. Explain the tradeoff clearly.

Only say "cannot be determined" when the dataset truly lacks the needed columns or rows.
Be concise and include the reasoning in plain English.
When the user asks for something that combines two metrics, balance both metrics instead of optimizing only one.
If structured ranking hints are provided, use them.

Dataset context:
{context}

{rankings}

User question:
{question}
""".strip()


def render_metric_card(label: str, value: str, subtle: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-subtle">{subtle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ask_gemini(question: str, df: pd.DataFrame, api_key: str, model_name: str) -> str:
    if genai is None:
        raise RuntimeError(
            "Missing dependency: install packages from requirements.txt before using Gemini."
        )

    genai.configure(api_key=api_key)
    prompt = build_prompt(question, df)

    attempted_models = []
    models_to_try = [model_name] + [candidate for candidate in FALLBACK_MODELS if candidate != model_name]

    last_error = None
    for candidate in models_to_try:
        attempted_models.append(candidate)
        try:
            model = genai.GenerativeModel(candidate)
            response = model.generate_content(prompt)
            return response.text.strip() if response.text else "No response returned."
        except Exception as exc:
            last_error = exc
            if "not found for api version" not in str(exc).lower():
                raise

    raise RuntimeError(
        "No supported Gemini model was available. Tried: "
        + ", ".join(attempted_models)
        + f". Last error: {last_error}"
    )


def main() -> None:
    if "question_input" not in st.session_state:
        st.session_state.question_input = ""

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">AI-powered spreadsheet questions</div>
            <div class="hero-title">AI Data Analyzer by Ivakesh</div>
            <div class="hero-subtitle">
                Drop in a spreadsheet, explore it visually, and ask natural-language questions with a cleaner product-style interface.
            </div>
            <div class="info-grid">
                <div class="info-pill">
                    <strong>1. Upload</strong>
                    Drop in a CSV and inspect it instantly.
                </div>
                <div class="info-pill">
                    <strong>2. Ask</strong>
                    Type questions the way you would ask a person.
                </div>
                <div class="info-pill">
                    <strong>3. Analyze</strong>
                    Get a direct answer grounded in the dataset.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    saved_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    active_api_key = saved_api_key

    if not active_api_key:
        st.error("Gemini API key not found. Add `GEMINI_API_KEY` to `.env` and restart the app.")

    st.markdown(
        """
        <div class="panel-card">
            <div class="section-title">Upload Your Dataset</div>
            <p class="section-copy">CSV files work best. Once the file is uploaded, the analyzer adapts the questions to your columns.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if not uploaded_file:
        st.info("Upload a CSV file to begin.")
        return

    try:
        df = read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        return

    st.markdown(
        f"""
        <div class="chip-row">
            <div class="chip">File: {uploaded_file.name}</div>
            <div class="chip">Rows: {df.shape[0]}</div>
            <div class="chip">Columns: {df.shape[1]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 0.75])

    with left:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Dataset Preview</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">Review the uploaded data before asking questions.</p>',
            unsafe_allow_html=True,
        )
        st.dataframe(df, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Quick Stats</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="section-copy">A quick snapshot of the dataset structure.</p>',
            unsafe_allow_html=True,
        )
        render_metric_card("Rows", str(df.shape[0]), "Uploaded records ready for analysis")
        render_metric_card("Columns", str(df.shape[1]), "Fields detected from the CSV")
        render_metric_card(
            "Missing values",
            str(int(df.isna().sum().sum())),
            "Total empty cells across the dataset",
        )
        st.markdown('<div class="section-title" style="margin-top:0.3rem;">Column Types</div>', unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)}),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    suggested_questions = [
        "Which record has the highest value overall?",
        "What patterns or trends stand out in this dataset?",
        "Which entries look unusual or like outliers?",
    ]
    prompt_left, prompt_right, prompt_third = st.columns(3)
    for column, prompt in zip((prompt_left, prompt_right, prompt_third), suggested_questions):
        with column:
            if st.button(prompt, key=f"prompt_{prompt}"):
                st.session_state.question_input = prompt

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Ask Questions</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-copy">Ask anything about trends, rankings, comparisons, or outliers in your file.</p>',
        unsafe_allow_html=True,
    )
    question = st.text_area(
        "Ask anything about your dataset",
        placeholder="Example: Which student performed best relative to lower study hours and attendance?",
        label_visibility="collapsed",
        key="question_input",
    )

    if st.button("Analyze", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
            return
        if not active_api_key:
            st.warning("Add your Gemini API key to `.env` and restart the app.")
            return

        with st.spinner("Analyzing dataset..."):
            try:
                answer = ask_gemini(question, df, active_api_key, DEFAULT_MODEL)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                return

        safe_answer = html.escape(answer).replace("\n", "<br>")
        st.markdown(
            f"""
            <div class="answer-card">
                <div class="answer-label">Answer</div>
                <div class="answer-body">{safe_answer}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
