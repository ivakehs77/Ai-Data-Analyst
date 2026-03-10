# AI Data Analyzer by Ivakesh

An interactive Streamlit app for exploring CSV files with AI.

Users can upload a dataset, preview the table, inspect quick stats, and ask natural-language questions about the data. The app uses Pandas for dataset handling and Gemini for answer generation.

## Features

- Upload and preview CSV datasets
- Ask plain-English questions about the uploaded data
- AI answers grounded in the dataset context
- Quick stats for rows, columns, and missing values
- Styled Streamlit UI with hero section, cards, and polished answer panel
- Local `.env` support for storing the Gemini API key once

## Tech Stack

- Python
- Streamlit
- Pandas
- Gemini API

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Local Setup

1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Create a local environment file

```bash
cp .env.example .env
```

4. Add your Gemini API key to `.env`

```env
GEMINI_API_KEY=your_actual_api_key_here
```

## Run The App

```bash
streamlit run app.py
```

## Example Questions

- Which record has the highest value overall?
- What patterns or trends stand out in this dataset?
- Which entries look unusual or like outliers?
- Which beverage contains a high amount of caffeine alongside more calories?
- Which student performed best relative to lower study hours and attendance?

## Screenshots

Save your screenshots in an `assets/` folder using the filenames below.

### Home Screen

![Home Screen](assets/hero-ui.png)

### Dataset Preview

![Dataset Preview](assets/upload-preview.png)

### Question Input

![Question Input](assets/question-panel.png)

### AI Answer

![AI Answer](assets/answer-result.png)

## Notes

- The app uses your Gemini API key, so any public deployment would use your quota.
- For showcase purposes, GitHub is safer than a fully public deployment.
- `.env` is ignored by git and should never be committed.
- The current app sends dataset context to Gemini. A stronger next step would be deterministic Pandas-based calculations for ranking questions.

## Showcase Tips

- Add screenshots of the home screen and answer flow after pushing the repo.
- Record a short demo GIF showing CSV upload and one successful query.
- In the GitHub repo description, use: `Interactive AI-powered CSV analyzer built with Streamlit, Pandas, and Gemini`.
