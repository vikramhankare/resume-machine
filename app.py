import base64
import glob
import json
import os
import re
import shutil
import subprocess
import time
import jinja2
import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)

PROFILES_DIR = "profiles"
TEMPLATE_DIR = "latex_template"
BUILD_DIR = "build"
OUTPUT_ROOT = "generated_resumes"
PDF_FILENAME = "vikram_hankare.pdf"

st.set_page_config(page_title="Resume Machine", layout="wide")


def escape_latex(text: str) -> str:
    if not isinstance(text, str):
        return text
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def sanitize_name(name: str) -> str:
    name = name.strip().lower().replace(" ", "_")
    name = re.sub(r"[^a-z0-9_\-]", "", name)
    return name or "tailored_resume"

def get_unique_folder_path(root_dir: str, folder_name: str) -> str:
    """Returns root_dir/folder_name, or appends _1, _2, _3 if it already exists."""
    base_name = sanitize_name(folder_name).replace("-", "_")
    candidate = os.path.join(root_dir, base_name)
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(root_dir, f"{base_name}_{counter}")
        counter += 1
    return candidate

def load_profiles() -> dict:
    profiles = {}
    for path in glob.glob(os.path.join(PROFILES_DIR, "*.json")):
        with open(path, "r", encoding="utf-8") as f:
            profiles[os.path.basename(path)] = json.load(f)
    return profiles


def get_local_ollama_models() -> list[str]:
    """Auto-detects models installed in local Ollama; falls back to lightweight defaults."""
    fallback = ["qwen2.5:7b", "llama3.2:3b", "qwen2.5:3b"]
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=2)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            return models if models else fallback
    except Exception:
        pass
    return fallback


def clean_json_text(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL)
    return json.loads(raw)


def call_llm(provider: str, model_name: str, prompt_text: str, jd_file=None) -> dict:
    if provider.startswith("Gemini"):
        api_key = os.getenv("GEMINI_API_KEY", "")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env file.")
        client = genai.Client(api_key=api_key, http_options={"timeout": 45000})
        contents = [prompt_text]
        if jd_file is not None:
            contents.append(types.Part.from_bytes(data=jd_file.getvalue(), mime_type=jd_file.type))
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        return clean_json_text(response.text)

    elif provider.startswith("Groq"):
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")
        groq_url = "https://api.groq.com/openai/v1/chat/completions"
        resp = requests.post(
            groq_url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_name,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You output strictly valid JSON."},
                    {"role": "user", "content": prompt_text},
                ],
            },
            timeout=45,
        )
        resp.raise_for_status()
        return clean_json_text(resp.json()["choices"][0]["message"]["content"])

    else:
        ollama_url = "http://localhost:11434/api/chat"
        resp = requests.post(
            ollama_url,
            json={
                "model": model_name,
                "format": "json",
                "stream": False,
                "think": False,  # Disables slow thinking mode on Qwen3 models
                "messages": [{"role": "user", "content": prompt_text}],
            },
            timeout=300,
        )
        resp.raise_for_status()
        return clean_json_text(resp.json()["message"]["content"])


def build_draft_prompt(profiles: dict, jd_text: str, prev_draft=None, prev_audit=None) -> str:
    base_schema = """
    {
      "selected_profile": "name of chosen base profile",
      "suggested_folder": "exact_job_role_from_jd_company_name (all lowercase, underscores only, no invented titles, e.g. intern_bachelors_software_eng_honeywell)",
      "resume_data": {
        "headline": "...",
        "skills": [{"category": "...", "items": "..."}],
        "experience": [{"company": "...", "role": "...", "dates": "...", "location": "...", "bullets": ["..."]}],
        "projects": [{"name": "...", "tech": "...", "bullets": ["..."]}],
        "achievements": ["..."]
      },
      "remarks": {
        "changes_made": ["Section: exact change made and why"],
        "newly_added_skills": ["Skill/keyword added that was NOT in the base resumes"],
        "interview_prep_advice": ["What to read up on or a weekend mini-project to build before the interview"]
      }
    }
    """

    depth_rule = """
    CRITICAL DEPTH & HUMAN-READABILITY RULES:
    - DO NOT make the resume thin or strip out strong engineering experience just because a detail isn't explicitly in the JD.
    - Preserve the full substance and richness of the chosen base resume: keep 4-5 strong, metric-driven bullets for Work Experience, 3-4 substantial bullets per Project, and 3-4 Achievements.
    - Instead of deleting non-JD achievements, REFRAME them to highlight engineering rigor, scalability, testing, and problem-solving while weaving in JD keywords.
    - Aim to fill 90-95% of a single page cleanly—impressive to both ATS scanners and human interviewers.
    """

    if prev_draft is None:
        return f"""
        You are an expert ATS Resume Optimizer and Career Coach.
        Base resume profiles (JSON):
        {json.dumps(profiles, indent=2)}

        Job Description Text (if provided, otherwise read the attached image/PDF):
        {jd_text}

        TASK:
        1. Pick the single closest base profile.
        2. Tailor the headline, skills, experience bullets, project bullets, and achievements to maximize ATS match for this JD.
        3. GAP FILLING: Intelligently weave in adjacent skills, tools, or reframings required by the JD even if not in the base profiles—without fabricating fake companies or degrees.
        {depth_rule}

        Return ONLY valid JSON matching this exact schema:
        {base_schema}
        """
    else:
        return f"""
        You are an expert ATS Resume Optimizer performing a targeted refinement pass.
        Previous Resume Draft (JSON):
        {json.dumps(prev_draft, indent=2)}

        ATS Audit Feedback on Previous Draft:
        {json.dumps(prev_audit, indent=2)}

        Job Description Text (if provided, otherwise read the attached image/PDF):
        {jd_text}

        TASK:
        Improve the previous draft specifically to fix the missing keywords and weaknesses identified in the ATS Audit.
        {depth_rule}
        - Do NOT fabricate companies or degrees.
        - Update the "remarks" section to reflect all cumulative changes, newly added skills, and interview prep advice.

        Return ONLY valid JSON matching this exact schema:
        {base_schema}
        """


def build_audit_prompt(resume_data: dict, jd_text: str) -> str:
    return f"""
    You are a strict, realistic Automated ATS Scanner and Senior Technical Recruiter.
    Evaluate the candidate's tailored resume below against the Job Description (text and/or attached file).

    Candidate Resume (JSON):
    {json.dumps(resume_data, indent=2)}

    Job Description Text (if provided, otherwise read the attached image/PDF):
    {jd_text}

    GRADING CRITERIA (be strict and honest, do not inflate scores):
    - 45% Hard Skills & Exact Keyword Match (languages, frameworks, tools, protocols from JD)
    - 30% Experience & Project Depth (strong, quantifiable bullets—penalize thin/sparse resumes!)
    - 15% Headline & Role Alignment
    - 10% 1-Page Balance & Clarity

    Return ONLY valid JSON with this exact schema:
    {{
      "ats_score": 0,
      "matched_keywords": ["keyword1", "keyword2"],
      "missing_keywords": ["missing1", "missing2"],
      "improvement_tips": ["Concrete tip 1 to raise ATS score", "Concrete tip 2"]
    }}
    """


def run_iterative_optimization(provider: str, model_name: str, profiles: dict, jd_text: str, jd_file, num_iters: int):
    if not provider.startswith("Gemini") and not jd_text.strip():
        raise ValueError(f"{provider} requires pasted JD text (use Gemini for image/PDF uploads).")

    history = []
    progress_bar = st.progress(0)
    status_box = st.empty()

    prev_draft = None
    prev_audit = None

    for i in range(1, num_iters + 1):
        try:
            status_box.info(f"Iteration {i}/{num_iters}: Tailoring resume (preserving depth)...")
            draft_prompt = build_draft_prompt(profiles, jd_text, prev_draft, prev_audit)
            draft_res = call_llm(provider, model_name, draft_prompt, jd_file)
            progress_bar.progress((2 * i - 1) / (2 * num_iters))

            time.sleep(1)

            status_box.info(f"Iteration {i}/{num_iters}: Running strict ATS & depth audit...")
            audit_prompt = build_audit_prompt(draft_res.get("resume_data", {}), jd_text)
            audit_res = call_llm(provider, model_name, audit_prompt, jd_file)
            progress_bar.progress((2 * i) / (2 * num_iters))

            score = int(audit_res.get("ats_score", 0))
            history.append({
                "iteration": i,
                "score": score,
                "result": draft_res,
                "audit": audit_res,
            })

            prev_draft = draft_res
            prev_audit = audit_res
            time.sleep(1)

        except Exception as e:
            if history:
                st.warning(f"Stopped at Iteration {i} due to API error ({e}). Keeping best completed result.")
                break
            else:
                raise e

    progress_bar.empty()
    status_box.empty()

    best_run = max(history, key=lambda x: x["score"])
    return history, best_run


def compile_and_save_pdf(resume_data: dict, folder_name: str, remarks: dict, audit: dict) -> tuple[bool, str]:
    if os.path.exists(BUILD_DIR):
        shutil.rmtree(BUILD_DIR)
    os.makedirs(BUILD_DIR)

    env = jinja2.Environment(
        block_start_string="<%",
        block_end_string="%>",
        variable_start_string="<<",
        variable_end_string=">>",
        comment_start_string="<#",
        comment_end_string="#>",
        loader=jinja2.FileSystemLoader(TEMPLATE_DIR),
    )
    env.filters["tex"] = escape_latex

    for root, _, files in os.walk(TEMPLATE_DIR):
        rel_root = os.path.relpath(root, TEMPLATE_DIR)
        dest_root = os.path.join(BUILD_DIR, rel_root)
        os.makedirs(dest_root, exist_ok=True)

        for file in files:
            src_path = os.path.join(root, file)
            if file.endswith(".j2"):
                rel_template = os.path.relpath(src_path, TEMPLATE_DIR).replace("\\", "/")
                rendered = env.get_template(rel_template).render(**resume_data)
                out_name = file[:-3]
                with open(os.path.join(dest_root, out_name), "w", encoding="utf-8") as f:
                    f.write(rendered)
            else:
                shutil.copy2(src_path, os.path.join(dest_root, file))

    local_tectonic = os.path.abspath("tectonic.exe")
    tectonic_cmd = local_tectonic if os.path.exists(local_tectonic) else "tectonic"

    result = subprocess.run([tectonic_cmd, "main.tex"], cwd=BUILD_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        return False, result.stderr

    final_dir = get_unique_folder_path(OUTPUT_ROOT, folder_name)
    os.makedirs(final_dir, exist_ok=True)

    final_pdf_path = os.path.join(final_dir, PDF_FILENAME)
    shutil.copy2(os.path.join(BUILD_DIR, "main.pdf"), final_pdf_path)

    with open(os.path.join(final_dir, "remarks.txt"), "w", encoding="utf-8") as f:
        if audit:
            f.write(f"=== ATS SCORE: {audit.get('ats_score', 'N/A')}/100 ===\n")
            f.write(f"Matched Keywords: {', '.join(audit.get('matched_keywords', []))}\n")
            f.write(f"Missing Keywords: {', '.join(audit.get('missing_keywords', []))}\n\n")
        f.write("=== CHANGES MADE ===\n")
        for item in remarks.get("changes_made", []):
            f.write(f"- {item}\n")
        f.write("\n=== NEWLY ADDED SKILLS ===\n")
        for item in remarks.get("newly_added_skills", []):
            f.write(f"- {item}\n")
        f.write("\n=== INTERVIEW PREP ADVICE ===\n")
        for item in remarks.get("interview_prep_advice", []):
            f.write(f"- {item}\n")

    return True, final_pdf_path


# --- Streamlit UI ---
st.title("Resume Machine (Multi-Iteration ATS Optimizer)")

with st.sidebar:
    st.subheader("AI Provider")
    provider = st.radio(
        "Choose AI Engine:",
        ["Gemini (Text + Image/PDF)", "Groq (Fastest, Text JD)", "Ollama (Local Offline)"],
    )

    if provider.startswith("Gemini"):
        model_name = st.selectbox(
            "Gemini Model",
            ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"],
        )
    elif provider.startswith("Groq"):
        model_name = st.selectbox(
            "Groq Model (Active Free Tier)",
            ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        )
    else:
        local_models = get_local_ollama_models()
        model_name = st.selectbox("Local Ollama Model (Auto-Detected)", local_models)

    num_iters = st.slider("Optimization Iterations", min_value=1, max_value=4, value=3)

    st.divider()
    profiles = load_profiles()
    st.caption(f"Loaded {len(profiles)} base profile(s): {', '.join(profiles.keys())}")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Input Job Description")
    jd_file = st.file_uploader("Upload JD (Image/PDF — Gemini only)", type=["png", "jpg", "jpeg", "pdf"])
    jd_text = st.text_area("Or Paste JD Text (Works with all 3)", height=170)

    if st.button(f"Step 1: Optimize Resume ({num_iters} Iterations)", type="primary"):
        if not profiles:
            st.error("Add at least one JSON file to 'profiles/'.")
        elif not jd_text.strip() and not jd_file:
            st.error("Upload a JD image/PDF or paste the JD text.")
        else:
            try:
                history, best_run = run_iterative_optimization(
                    provider, model_name, profiles, jd_text, jd_file, num_iters
                )
                st.session_state["history"] = history
                st.session_state["best_run"] = best_run
                st.session_state["folder_name"] = best_run["result"].get("suggested_folder", "tailored-company")
                st.session_state.pop("pdf_path", None)
                st.success(f"Done! Best ATS Score: {best_run['score']}/100 (Iteration {best_run['iteration']})")
            except Exception as e:
                st.error(f"AI Error: {e}")

    if "best_run" in st.session_state:
        history = st.session_state["history"]
        best = st.session_state["best_run"]
        res = best["result"]
        audit = best["audit"]
        remarks = res.get("remarks", {})

        st.divider()
        st.subheader("ATS Scoreboard & Audit")

        score_cols = st.columns(len(history))
        for idx, run in enumerate(history):
            is_winner = run["iteration"] == best["iteration"]
            label = f"Iter {run['iteration']} {'(Best)' if is_winner else ''}"
            score_cols[idx].metric(label=label, value=f"{run['score']}/100")

        st.info(f"**Base Profile Chosen:** {res.get('selected_profile', 'N/A')}")

        with st.expander("Matched vs. Missing JD Keywords", expanded=True):
            st.markdown(f"**Matched:** {', '.join(audit.get('matched_keywords', [])) or 'None'}")
            st.markdown(f"**Still Missing:** {', '.join(audit.get('missing_keywords', [])) or 'None'}")

        with st.expander("What Was Changed & Where", expanded=True):
            for item in remarks.get("changes_made", []):
                st.markdown(f"- {item}")
        with st.expander("New Skills/Keywords Added (Not in Base Resumes)", expanded=True):
            for item in remarks.get("newly_added_skills", []):
                st.markdown(f"- {item}")
        with st.expander("Interview Prep & Weekend Action Plan", expanded=True):
            for item in remarks.get("interview_prep_advice", []):
                st.markdown(f"- {item}")

with col2:
    st.subheader("2. Review Winning Resume, Preview & Download")
    if "best_run" in st.session_state:
        best = st.session_state["best_run"]
        default_data = best["result"].get("resume_data", {})
        remarks = best["result"].get("remarks", {})
        audit = best["audit"]
    else:
        default_data = next(iter(profiles.values()), {})
        remarks = {}
        audit = {}

    folder_name = st.text_input(
        "Save Folder Name (inside generated_resumes/):",
        value=st.session_state.get("folder_name", "test-compile"),
    )

    edited_json = st.text_area(
        "Winning Tailored JSON (editable before compiling):",
        value=json.dumps(default_data, indent=2),
        height=230,
    )

    # New: Save as Base Profile Checkbox
    save_as_base = st.checkbox("Save this tailored resume as a new base profile in profiles/")
    new_profile_name = ""
    if save_as_base:
        new_profile_name = st.text_input(
            "New Base Profile Filename (without .json):",
            value=sanitize_name(folder_name.split("-")[0]),
        )

    if st.button("Step 2: Compile & Preview PDF", type="primary"):
        try:
            parsed = json.loads(edited_json)

            # Save to profiles/ if checkbox is ticked
            if save_as_base and new_profile_name.strip():
                safe_prof = sanitize_name(new_profile_name)
                prof_data = dict(parsed)
                prof_data["profile_name"] = new_profile_name.strip()
                prof_path = os.path.join(PROFILES_DIR, f"{safe_prof}.json")
                with open(prof_path, "w", encoding="utf-8") as f:
                    json.dump(prof_data, f, indent=2)
                st.success(f"Saved new base profile to `{prof_path}`!")

            with st.spinner("Compiling LaTeX with Tectonic..."):
                ok, out = compile_and_save_pdf(parsed, folder_name, remarks, audit)
            if ok:
                st.session_state["pdf_path"] = out
                st.success(f"Saved to `{out}` (and `remarks.txt` with ATS score)")
            else:
                st.error(f"LaTeX Error:\n{out}")
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON: {e}")

    if "pdf_path" in st.session_state and os.path.exists(st.session_state["pdf_path"]):
        with open(st.session_state["pdf_path"], "rb") as f:
            pdf_bytes = f.read()

        st.download_button(
            label=f"Download {PDF_FILENAME}",
            data=pdf_bytes,
            file_name=PDF_FILENAME,
            mime="application/pdf",
        )

        b64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64_pdf}" width="100%" height="600" type="application/pdf"></iframe>',
            unsafe_allow_html=True,
        )