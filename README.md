# Resume Machine

A local Streamlit tool that tailors a modular LaTeX resume to a specific job description, runs multi-pass ATS checks, compiles a 1-page PDF locally with Tectonic, and saves everything neatly per role and company.

I built this because tailoring resumes by hand—copying JD details, rewording bullets, fixing LaTeX syntax in Overleaf, and keeping track of which version went where—was eating up way too much time during active job applications.

## Screenshots

### Main Interface & Base Profile Loader
![Main Interface](screenshots/dashboard.png)

### Multi-Iteration ATS Scoreboard, Remarks & Live PDF Preview
![ATS Results and PDF Preview](screenshots/ats_results.png)

## How It Works

1. **Pick a starting profile & JD:** Load your base resume profiles from `profiles/*.json` and provide the job description (text, image, or PDF, depending on the model/provider).
2. **Iterative ATS optimization:** Runs multiple refinement and scoring passes so you can see how the resume improves across iterations, inspect matched/missing keywords, and read tailored remarks and interview prep notes.
3. **Preview & export:** Edit the winning JSON if needed, compile the modular LaTeX templates into a PDF locally via Tectonic, preview it in the browser, and save it under `generated_resumes/<role_company>/vikram_hankare.pdf` (alongside `remarks.txt`).
4. **Save new base profiles:** Optionally save any newly tailored resume back into `profiles/` with one checkbox so future applications can build on it.

## Project Structure

```text
resume-machine/
├── app.py                  # Streamlit UI, LLM optimization loop, Jinja2 renderer & compiler
├── requirements.txt        # Python dependencies
├── .env                    # API keys (gitignored)
├── .gitignore
├── tectonic.exe            # Local LaTeX compiler binary (gitignored)
├── profiles/               # Base resume profiles in JSON
├── latex_template/         # Modular Overleaf project + .j2 section templates
│   ├── main.tex
│   ├── config.tex
│   └── sections/
│       ├── education.tex
│       ├── header.tex.j2
│       ├── experience.tex.j2
│       ├── projects.tex.j2
│       ├── skills.tex.j2
│       └── achievements.tex.j2
└── generated_resumes/      # Output folders per application (gitignored)
```

## Setup

1. **Clone the repo and create a virtual environment:**
   ```bash
   git clone https://github.com/vikramhankare/resume-machine.git
   cd resume-machine
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add Tectonic:**
   Place `tectonic.exe` in the root `resume-machine/` folder (or install `tectonic` so it is available on your system PATH).

4. **Configure environment variables:**
   Create a `.env` file in the project root with your API keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   ```

5. **Add base profiles and templates:**
   - Put one or more `.json` base resumes inside `profiles/`.
   - Keep static LaTeX files (`main.tex`, `config.tex`, `sections/education.tex`) in `latex_template/` and use `.tex.j2` templates for sections populated dynamically.

## Running the App

```bash
python -m streamlit run app.py
```

## Notes & Caveats

- **Keep it honest:** The prompt is tuned to highlight relevant skills and bridge phrasing gaps without inventing fake roles, degrees, or fabricated history—always double-check every bullet before submitting.
- **Page fit:** LaTeX spacing and font scaling affect whether content stays on one page; adjust `config.tex` or trim excess bullets if a long profile spills over.
- **API & local limits:** Free-tier cloud APIs can hit rate limits or temporary high-demand slowdowns, and smaller local models via Ollama can be slower or less consistent with strict JSON formatting.