import streamlit as st
import pandas as pd
import re
from urllib.parse import quote_plus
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

                    st.subheader("📚 Learning Plan for Your Missing Skills")

                    show_learning_plan(missing, selected_job)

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
