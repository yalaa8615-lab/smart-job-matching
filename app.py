import streamlit as st
import pandas as pd
import re
from urllib.parse import quote_plus
from html import escape
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from ats_checker import run_ats_check, render_ats_report
from interview_monitoring import show_interview_page


st.set_page_config(
    page_title="Hire Path",
    page_icon="💼",
    layout="wide"
)

st.markdown("""
<style>
.stApp { background-color: #f5f7fb; }
[data-testid="stSidebar"] { background-color: #172554; }
[data-testid="stSidebar"] * { color: white !important; }
h1, h2, h3 { color: #172554; }
footer { visibility: hidden; }
.block-container { padding-top: 2rem; max-width: 1200px; }

/* page header */
.page-header {
    background: linear-gradient(135deg, #172554 0%, #1d4ed8 100%);
    border-radius: 16px; padding: 1.8rem 2.2rem; margin-bottom: 1.4rem;
}
.page-header h1 { color: #ffffff; margin: 0 0 .35rem 0; font-size: 2rem; }
.page-header p  { color: #dbeafe; margin: 0; font-size: 1rem; line-height: 1.6; }

/* bordered containers become cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff; border-radius: 14px; border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(15, 23, 42, .06);
}

/* buttons */
.stButton > button[kind="primary"] {
    background: #1d4ed8; border: none; border-radius: 10px; font-weight: 600;
}
.stButton > button[kind="primary"]:hover { background: #1e40af; }
.stButton > button { border-radius: 10px; }

/* tabs */
button[data-baseweb="tab"] { font-weight: 600; }

/* metric cards */
.mcard {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 1.1rem 1.3rem; box-shadow: 0 1px 3px rgba(15, 23, 42, .06);
}
.mlabel { color: #64748b; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }
.mvalue { color: #172554; font-size: 2.1rem; font-weight: 700; line-height: 1.2; margin: .2rem 0 .6rem 0; }
.mbar { background: #e2e8f0; border-radius: 999px; height: 8px; overflow: hidden; }
.mbar > div { height: 100%; border-radius: 999px; }

/* skill chips */
.chip {
    display: inline-block; padding: .3rem .8rem; border-radius: 999px;
    font-size: .88rem; font-weight: 600; margin: 0 .4rem .5rem 0;
}
.chip.ok   { background: #dcfce7; color: #166534; }
.chip.miss { background: #fee2e2; color: #991b1b; }
.muted { color: #94a3b8; }
.section-label { color: #172554; font-weight: 700; font-size: 1.05rem; margin-bottom: .6rem; }
.result-title { color: #475569; margin: 1.4rem 0 .8rem 0; font-size: 1.05rem; }
/* sidebar branding */
.brand { padding: .4rem .2rem 1.2rem .2rem; border-bottom: 1px solid rgba(255,255,255,.15); margin-bottom: 1rem; }
.brand-name { font-size: 1.45rem; font-weight: 800; letter-spacing: .03em; }
.brand-sub  { font-size: .85rem; opacity: .75; margin-top: .15rem; }
.side-foot  { position: fixed; bottom: 1.2rem; font-size: .78rem; opacity: .6; line-height: 1.5; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: .55rem .8rem; border-radius: 10px; width: 100%;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.1); }

/* home page */
.hp-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
    padding: 1.4rem 1.5rem; height: 100%; box-shadow: 0 1px 3px rgba(15, 23, 42, .06);
}
.hp-card h3 { margin: 0 0 .5rem 0; font-size: 1.15rem; }
.hp-card p  { color: #475569; margin: 0; line-height: 1.6; font-size: .95rem; }
.step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 2rem; height: 2rem; border-radius: 50%; background: #1d4ed8;
    color: #ffffff; font-weight: 700; margin-bottom: .6rem;
}
.hp-footer { text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 3rem; }
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Navigation
# -----------------------------

st.sidebar.markdown("""
<div class="brand">
    <div class="brand-name">💼 HIRE PATH</div>
    <div class="brand-sub">Smart Job Matching</div>
</div>
""", unsafe_allow_html=True)

NAV_LABELS = {
    "Home": "🏠  Home",
    "CV Analysis": "📄  CV Analysis",
    "AI Mock Interview": "🎤  AI Mock Interview",
}

page = st.sidebar.radio(
    "Navigation",
    list(NAV_LABELS.keys()),
    format_func=lambda key: NAV_LABELS[key],
    label_visibility="collapsed"
)

st.sidebar.markdown(
    '<div class="side-foot">Graduation Project<br>El Shorouk Academy</div>',
    unsafe_allow_html=True
)


# -----------------------------
# Job Data
# -----------------------------

jobs = {
    "Front-End Developer": [
        "HTML", "CSS", "JavaScript", "React",
        "Responsive Design", "Git", "Bootstrap"
    ],
    "Python Back-End Developer": [
        "Python", "Django", "Flask", "SQL",
        "REST APIs", "Git"
    ],
    "Data Analyst": [
        "Python", "Pandas", "SQL", "Excel",
        "Power BI", "Data Visualization"
    ],
    "Mobile App Developer": [
        "Flutter", "Dart", "Firebase",
        "REST APIs", "Git"
    ],
    "DevOps Engineer": [
        "Linux", "Docker", "Kubernetes",
        "AWS", "CI/CD", "Git"
    ],
    "Machine Learning Engineer": [
        "Python", "Machine Learning",
        "TensorFlow", "Deep Learning",
        "Pandas", "NumPy"
    ],
    "UI/UX Designer": [
        "Figma", "User Research",
        "Wireframing", "Prototyping"
    ],
    "Cybersecurity Analyst": [
        "Networking", "Linux",
        "Security", "Python"
    ],
    "QA Engineer": [
        "Testing", "Selenium",
        "Python", "Automation"
    ],
    "Database Administrator": [
        "SQL", "Database Management",
        "MySQL", "PostgreSQL"
    ],
    "Full-Stack Developer": [
        "HTML", "CSS", "JavaScript",
        "React", "Python", "SQL",
        "REST APIs"
    ]
}


skill_priority = {
    "Python": "High",
    "SQL": "High",
    "JavaScript": "High",
    "React": "High",
    "HTML": "Medium",
    "CSS": "Medium",
    "Pandas": "High",
    "Excel": "Medium",
    "Power BI": "High",
    "Machine Learning": "High",
    "Git": "Medium",
    "Django": "High",
    "Flask": "Medium",
    "Docker": "High",
    "AWS": "High",
    "Figma": "Medium"
}


# -----------------------------
# Helper Functions
# -----------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def analyze_gaps(cv_text, selected_job):
    required_skills = jobs[selected_job]

    cv_lower = cv_text.lower()

    matched_skills = []
    missing_skills = []

    for skill in required_skills:
        if skill.lower() in cv_lower:
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    return matched_skills, missing_skills


def make_roadmap(missing_skills):
    roadmap = []

    for skill in missing_skills:
        priority = skill_priority.get(skill, "Medium")

        roadmap.append({
            "Skill": skill,
            "Priority": priority,
            "Recommendation": f"Learn {skill} through courses and practical projects."
        })

    return roadmap



# -----------------------------
# Learning Resources
# -----------------------------

# project idea + estimated weeks (for a beginner studying part-time)
SKILL_GUIDE = {
    "HTML": ("Build a personal portfolio page with 3 sections.", 1),
    "CSS": ("Style your portfolio page and make it look professional.", 2),
    "JavaScript": ("Build a to-do list app with add, delete and filter.", 4),
    "React": ("Rebuild your to-do app as a React app with components.", 4),
    "Responsive Design": ("Make your portfolio fully responsive on mobile.", 1),
    "Git": ("Put all your projects on GitHub with clear commits.", 1),
    "Bootstrap": ("Redesign a landing page using Bootstrap components.", 1),
    "Python": ("Write a small script that cleans and summarizes a CSV file.", 4),
    "Django": ("Build a blog with login and CRUD using Django.", 5),
    "Flask": ("Build a small REST API for notes using Flask.", 3),
    "SQL": ("Analyze a sales database using joins, CTEs and window functions.", 3),
    "REST APIs": ("Build and test a simple API with Postman.", 2),
    "Pandas": ("Clean and analyze a Kaggle dataset using Pandas.", 3),
    "Excel": ("Build a sales dashboard with PivotTables and charts.", 2),
    "Power BI": ("Create an interactive Power BI dashboard from a public dataset.", 3),
    "Data Visualization": ("Tell a data story with 5 clear charts on one dataset.", 2),
    "Flutter": ("Build a simple notes app with Flutter.", 6),
    "Dart": ("Solve 20 small problems in Dart to learn the basics.", 2),
    "Firebase": ("Add login and a database to a small app with Firebase.", 2),
    "Linux": ("Set up an Ubuntu VM and automate tasks with shell scripts.", 2),
    "Docker": ("Containerize one of your projects with a Dockerfile.", 2),
    "Kubernetes": ("Deploy a small app on a local cluster (minikube).", 4),
    "AWS": ("Host a static website on S3 and launch an EC2 instance.", 4),
    "CI/CD": ("Add a GitHub Actions pipeline that tests your project.", 2),
    "Machine Learning": ("Train and evaluate a classification model on a Kaggle dataset.", 6),
    "TensorFlow": ("Build an image classifier with TensorFlow.", 4),
    "Deep Learning": ("Train a small neural network and compare it with a baseline.", 6),
    "NumPy": ("Re-implement basic statistics functions using NumPy arrays.", 1),
    "Figma": ("Design a mobile app screen set in Figma.", 2),
    "User Research": ("Interview 5 users and write a short findings report.", 2),
    "Wireframing": ("Create wireframes for a full app flow.", 1),
    "Prototyping": ("Make a clickable prototype of your wireframes.", 2),
    "Networking": ("Build a small network lab and explain each layer.", 4),
    "Security": ("Complete beginner rooms on TryHackMe.", 4),
    "Testing": ("Write a test plan and test cases for a real website.", 2),
    "Selenium": ("Automate a login flow test with Selenium.", 3),
    "Automation": ("Automate a repetitive task with Python scripts.", 3),
    "Database Management": ("Design a normalized database with backup and restore.", 4),
    "MySQL": ("Create a MySQL database for a small store with queries.", 3),
    "PostgreSQL": ("Set up PostgreSQL and optimize 3 slow queries.", 3),
}

# free official / well-known courses (only links that are stable)
FREE_COURSES = {
    "Python": ("Kaggle Learn: Python", "https://www.kaggle.com/learn/python"),
    "Pandas": ("Kaggle Learn: Pandas", "https://www.kaggle.com/learn/pandas"),
    "SQL": ("Kaggle Learn: Intro to SQL", "https://www.kaggle.com/learn/intro-to-sql"),
    "Machine Learning": ("Kaggle Learn: Intro to ML", "https://www.kaggle.com/learn/intro-to-machine-learning"),
    "Data Visualization": ("Kaggle Learn: Data Visualization", "https://www.kaggle.com/learn/data-visualization"),
    "HTML": ("freeCodeCamp", "https://www.freecodecamp.org/learn"),
    "CSS": ("freeCodeCamp", "https://www.freecodecamp.org/learn"),
    "JavaScript": ("freeCodeCamp", "https://www.freecodecamp.org/learn"),
    "React": ("freeCodeCamp", "https://www.freecodecamp.org/learn"),
}


def resource_links(skill):
    q = quote_plus(skill)
    links = [
        ("▶️ YouTube (English)", f"https://www.youtube.com/results?search_query={quote_plus(skill + ' full course for beginners')}"),
        ("▶️ YouTube (عربي)", f"https://www.youtube.com/results?search_query={quote_plus('شرح ' + skill + ' كامل')}"),
        ("🎓 Coursera", f"https://www.coursera.org/search?query={q}"),
        ("📘 Udemy", f"https://www.udemy.com/courses/search/?q={q}"),
    ]
    if skill in FREE_COURSES:
        label, url = FREE_COURSES[skill]
        links.insert(0, (f"🆓 {label}", url))
    return links


def show_learning_plan(missing, selected_job):

    if not missing:
        st.success("No missing skills. Great job!")
        return

    order = {"High": 0, "Medium": 1, "Low": 2}
    ranked = sorted(
        missing,
        key=lambda skill: order.get(skill_priority.get(skill, "Medium"), 1)
    )

    total_weeks = sum(SKILL_GUIDE.get(skill, ("", 2))[1] for skill in ranked)

    col1, col2 = st.columns(2)
    col1.metric("Skills to learn", len(ranked))
    col2.metric("Estimated time", f"~{total_weeks} weeks")
    st.caption(
        "Estimates assume a beginner studying part-time. "
        "Start with the High priority skills first."
    )

    plan_lines = [f"Learning plan for: {selected_job}", ""]

    for number, skill in enumerate(ranked, start=1):
        priority = skill_priority.get(skill, "Medium")
        project, weeks = SKILL_GUIDE.get(
            skill,
            (f"Build a small project that uses {skill}.", 2)
        )
        icon = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(priority, "🟡")

        with st.expander(
            f"{number}. {skill}  ·  {icon} {priority}  ·  ~{weeks} wk"
        ):
            st.markdown(f"**💡 Project to add to your CV:** {project}")
            st.markdown("**Where to learn:**")

            links = resource_links(skill)
            cols = st.columns(len(links))
            for col, (label, url) in zip(cols, links):
                col.link_button(label, url, use_container_width=True)

        plan_lines.append(f"{number}. {skill} ({priority}, ~{weeks} weeks)")
        plan_lines.append(f"   Project: {project}")
        plan_lines.append("")

    st.download_button(
        "⬇️ Download my learning plan",
        data="\n".join(plan_lines),
        file_name="HirePath_Learning_Plan.txt",
        mime="text/plain"
    )



# -----------------------------
# CV Results Renderer
# -----------------------------

def score_color(value):
    if value >= 70:
        return "#16a34a"
    if value >= 40:
        return "#d97706"
    return "#dc2626"


def metric_card(label, value_text, pct=None):
    bar = ""
    if pct is not None:
        pct = max(0, min(100, pct))
        bar = (
            f'<div class="mbar"><div style="width:{pct:.0f}%;'
            f'background:{score_color(pct)}"></div></div>'
        )
    return (
        f'<div class="mcard"><div class="mlabel">{label}</div>'
        f'<div class="mvalue">{value_text}</div>{bar}</div>'
    )


def chips(items, kind):
    if not items:
        return '<span class="muted">None</span>'
    return "".join(
        f'<span class="chip {kind}">{escape(item)}</span>' for item in items
    )


def render_cv_results(r):

    st.markdown(
        f'<div class="result-title">Results for <b>{escape(r["job"])}</b></div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3, gap="medium")
    col1.markdown(
        metric_card("Job Similarity", f'{r["similarity"]:.1f}%', r["similarity"]),
        unsafe_allow_html=True
    )
    col2.markdown(
        metric_card("Skills Match", f'{r["match_pct"]:.1f}%', r["match_pct"]),
        unsafe_allow_html=True
    )
    col3.markdown(
        metric_card(
            "Matched Skills",
            f'{len(r["matched"])}/{r["total"]}',
            r["match_pct"]
        ),
        unsafe_allow_html=True
    )

    st.write("")

    tab_overview, tab_plan, tab_ats = st.tabs(
        ["📊 Overview", "📚 Learning Plan", "🤖 ATS Report"]
    )

    with tab_overview:
        left, right = st.columns(2, gap="medium")

        with left:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-label">✅ Matched Skills</div>',
                    unsafe_allow_html=True
                )
                st.markdown(chips(r["matched"], "ok"), unsafe_allow_html=True)

        with right:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-label">❌ Missing Skills</div>',
                    unsafe_allow_html=True
                )
                if r["missing"]:
                    st.markdown(chips(r["missing"], "miss"), unsafe_allow_html=True)
                else:
                    st.success("You have all the required skills!")

        with st.expander("View detailed skills table"):
            st.dataframe(
                pd.DataFrame({
                    "Skill": jobs[r["job"]],
                    "Status": [
                        "Matched" if skill in r["matched"] else "Missing"
                        for skill in jobs[r["job"]]
                    ]
                }),
                use_container_width=True,
                hide_index=True
            )

    with tab_plan:
        show_learning_plan(r["missing"], r["job"])

    with tab_ats:
        render_ats_report(r["ats"])


# -----------------------------
# Home Page
# -----------------------------

if page == "Home":

    st.markdown("""
    <div class="page-header" style="padding: 2.6rem 2.6rem;">
        <h1 style="font-size: 2.6rem;">💼 HIRE PATH</h1>
        <p style="font-size: 1.15rem;">AI-powered CV analysis, skill-gap detection and
        mock interviews, built to help students and fresh graduates
        get job-ready.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### What you can do")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown("""
        <div class="hp-card">
            <h3>📄 CV Analysis</h3>
            <p>Check how well your CV matches your target role, see your
            matched and missing skills, and get an ATS review.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="hp-card">
            <h3>📚 Learning Plan</h3>
            <p>Get a prioritized plan for every missing skill, with
            courses, project ideas and time estimates.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="hp-card">
            <h3>🎤 AI Mock Interview</h3>
            <p>Answer role-specific questions by voice, get scored
            feedback and download your interview report.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### How it works")

    s1, s2, s3 = st.columns(3, gap="medium")

    with s1:
        st.markdown("""
        <div class="hp-card">
            <div class="step-num">1</div>
            <h3>Upload your CV</h3>
            <p>Upload your CV as a PDF and choose the job you want.</p>
        </div>
        """, unsafe_allow_html=True)

    with s2:
        st.markdown("""
        <div class="hp-card">
            <div class="step-num">2</div>
            <h3>Review your results</h3>
            <p>See your match score, skill gaps and ATS recommendations.</p>
        </div>
        """, unsafe_allow_html=True)

    with s3:
        st.markdown("""
        <div class="hp-card">
            <div class="step-num">3</div>
            <h3>Learn and practice</h3>
            <p>Follow your learning plan, then practice in a mock interview.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.info("Choose a page from the sidebar to get started.")


# -----------------------------
# CV Analysis Page
# -----------------------------

elif page == "CV Analysis":

    st.markdown("""
    <div class="page-header">
        <h1>📄 CV Analysis</h1>
        <p>Upload your CV, choose your target role, and get a match score,
        skill gaps, a learning plan and an ATS review.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container(border=True):
        col_upload, col_job = st.columns([1.4, 1], gap="large")

        with col_upload:
            uploaded = st.file_uploader(
                "Upload your CV (PDF)",
                type=["pdf"]
            )

        with col_job:
            selected_job = st.selectbox(
                "Target job",
                list(jobs.keys())
            )
            st.write("")
            analyze_clicked = st.button(
                "Analyze CV",
                type="primary",
                use_container_width=True
            )

    if analyze_clicked:

        if uploaded is None:
            st.warning("Please upload your CV first.")

        else:
            with st.spinner("Analyzing your CV..."):

                try:
                    cv_text = extract_text_from_pdf(uploaded)

                    if not cv_text.strip():
                        st.error("Could not extract text from this PDF.")

                    else:
                        model = load_model()

                        job_description = (
                            selected_job + " " +
                            " ".join(jobs[selected_job])
                        )

                        embeddings = model.encode([
                            cv_text,
                            job_description
                        ])

                        similarity = float(cosine_similarity(
                            [embeddings[0]],
                            [embeddings[1]]
                        )[0][0]) * 100

                        matched, missing = analyze_gaps(
                            cv_text,
                            selected_job
                        )

                        total_skills = len(jobs[selected_job])

                        st.session_state["cv_result"] = {
                            "job": selected_job,
                            "similarity": similarity,
                            "matched": matched,
                            "missing": missing,
                            "total": total_skills,
                            "match_pct": len(matched) / total_skills * 100,
                            "ats": run_ats_check(uploaded.getvalue()),
                        }

                except Exception as e:
                    st.error(
                        f"An error occurred during analysis: {e}"
                    )

    cv_result = st.session_state.get("cv_result")

    if cv_result:
        render_cv_results(cv_result)
    else:
        st.info(
            "Upload your CV and press Analyze CV to see your results."
        )


# -----------------------------
# AI Mock Interview Page
# -----------------------------

elif page == "AI Mock Interview":

    show_interview_page()


# -----------------------------
# Footer
# -----------------------------

st.markdown(
    '<div class="hp-footer">HIRE PATH · Graduation Project · '
    'El Shorouk Academy</div>',
    unsafe_allow_html=True
)
