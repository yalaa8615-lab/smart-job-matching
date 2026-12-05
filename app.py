import streamlit as st
import pandas as pd
import re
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
.stApp {
    background-color: #f5f7fb;
}
[data-testid="stSidebar"] {
    background-color: #172554;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
h1, h2, h3 {
    color: #172554;
}
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Navigation
# -----------------------------

st.sidebar.title("💼 HIRE PATH")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "CV Analysis", "AI Mock Interview"]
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
# Home Page
# -----------------------------

if page == "Home":

    st.title("💼 Welcome to HIRE PATH")

    st.subheader(
        "AI-Powered Smart Job Matching & Skill Gap Analysis"
    )

    st.write("""
    HIRE PATH is an intelligent platform designed to help
    students and fresh graduates connect with the job market.

    The platform analyzes CVs, identifies missing skills,
    recommends suitable career paths, and provides an
    AI-powered mock interview experience.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📄 CV Analysis")
        st.write(
            "Analyze your CV and discover your strengths."
        )

    with col2:
        st.subheader("🎯 Job Matching")
        st.write(
            "Find suitable jobs based on your skills."
        )

    with col3:
        st.subheader("🎤 AI Mock Interview")
        st.write(
            "Practice interviews and improve your performance."
        )

    st.info(
        "Choose a page from the sidebar to get started."
    )


# -----------------------------
# CV Analysis Page
# -----------------------------

elif page == "CV Analysis":

    st.title("📄 CV Analysis & Smart Job Matching")

    st.write(
        "Upload your CV and select your target job to analyze your skills."
    )

    uploaded = st.file_uploader(
        "Upload your CV (PDF)",
        type=["pdf"]
    )

    selected_job = st.selectbox(
        "Select Target Job",
        list(jobs.keys())
    )

    if st.button("Analyze CV", type="primary"):

        if uploaded is None:
            st.warning("Please upload your CV first.")

        else:
            with st.spinner("Analyzing your CV..."):

                try:
                    cv_text = extract_text_from_pdf(uploaded)

                    if not cv_text.strip():
                        st.error(
                            "Could not extract text from this PDF."
                        )
                        st.stop()

                    model = load_model()

                    job_description = (
                        selected_job + " " +
                        " ".join(jobs[selected_job])
                    )

                    embeddings = model.encode([
                        cv_text,
                        job_description
                    ])

                    similarity = cosine_similarity(
                        [embeddings[0]],
                        [embeddings[1]]
                    )[0][0]

                    matched, missing = analyze_gaps(
                        cv_text,
                        selected_job
                    )

                    total_skills = len(jobs[selected_job])

                    match_percentage = (
                        len(matched) / total_skills
                    ) * 100

                    st.success("CV Analysis Completed!")

                    st.divider()

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "Job Similarity",
                            f"{similarity * 100:.1f}%"
                        )

                    with col2:
                        st.metric(
                            "Skills Match",
                            f"{match_percentage:.1f}%"
                        )

                    with col3:
                        st.metric(
                            "Matched Skills",
                            f"{len(matched)}/{total_skills}"
                        )

                    st.subheader("✅ Matched Skills")

                    if matched:
                        st.write(", ".join(matched))
                    else:
                        st.write("No matching skills found.")

                    st.subheader("❌ Missing Skills")

                    if missing:
                        st.write(", ".join(missing))
                    else:
                        st.success(
                            "You have all the required skills!"
                        )

                    st.subheader("📊 Skills Analysis")

                    skills_data = pd.DataFrame({
                        "Skill": jobs[selected_job],
                        "Status": [
                            "Matched" if skill in matched
                            else "Missing"
                            for skill in jobs[selected_job]
                        ]
                    })

                    st.dataframe(
                        skills_data,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.subheader("📚 Recommended Learning Roadmap")

                    roadmap = make_roadmap(missing)

                    if roadmap:
                        st.dataframe(
                            pd.DataFrame(roadmap),
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.success(
                            "No missing skills. Great job!"
                        )

                    st.divider()

                    st.subheader("🤖 ATS Resume Analysis")

                    ats_result = run_ats_check(
                        uploaded.getvalue()
                    )

                    render_ats_report(ats_result)

                except Exception as e:
                    st.error(
                        f"An error occurred during analysis: {e}"
                    )


# -----------------------------
# AI Mock Interview Page
# -----------------------------

elif page == "AI Mock Interview":

    show_interview_page()
