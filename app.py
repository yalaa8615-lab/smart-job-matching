        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Start Mock Interview",
            use_container_width=True
        ):
            st.session_state["next_page"] = "AI Mock Interview"
            st.rerun()

    st.markdown("---")
    st.subheader("How Hire Path Works")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("""
        <div class="service-card">
            <h3>01. Upload</h3>
            <p>Upload your CV in PDF format.</p>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="service-card">
            <h3>02. Analyze</h3>
            <p>Check your skills, ATS score, and job matching.</p>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="service-card">
            <h3>03. Improve</h3>
            <p>Discover missing skills and improve your CV.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="footer">Hire Path | Smart Job Matching Platform</div>',
        unsafe_allow_html=True
    )


elif page == "CV Analysis":

    uploaded = st.file_uploader("Upload your CV (PDF)", type=["pdf"])

    if st.button("Analyze My CV"):
        if uploaded is None:
            st.warning("Please choose a PDF file first")
        else:
            with st.spinner("Analyzing your CV..."):
                model = load_model()
                reader = PdfReader(uploaded)
                cv_text = ""
                for page in reader.pages:
                    cv_text += page.extract_text() or ""

                cv_vec = model.encode([cv_text])
                results = []
                for job in jobs:
                    job_vec = model.encode([job["requirements"]])
                    ai_sim = round(float(cosine_similarity(cv_vec, job_vec)[0][0]) * 100, 1)
                    matched, missing = analyze_gaps(cv_text, job["requirements"])
                    total = len(matched) + len(missing)
                    skills_match = round(len(matched) / total * 100, 1) if total else 0
                    results.append({
                        "job": job["work"],
                        "skills_match": skills_match,
                        "ai_sim": ai_sim,
                        "matched": matched,
                        "missing": missing,
                        "roadmap": make_roadmap(job["work"], missing),
                    })

                results.sort(key=lambda r: (r["skills_match"], r["ai_sim"]), reverse=True)

                st.success("CV analysis completed!")

                best = results[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Best Match", best["job"])
                c2.metric("Skills Match", f"{best['skills_match']}%")
                c3.metric("AI Similarity", f"{best['ai_sim']}%")

                st.subheader("Job Matching Results")
                table = pd.DataFrame([{
                    "Job": r["job"],
                    "Skills Match": r["skills_match"],
                    "AI Similarity": r["ai_sim"],
                    "Matched Skills": ", ".join(r["matched"]) or "None",
                    "Missing Skills": ", ".join(r["missing"]) or "None",
                } for r in results])

                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Skills Match": st.column_config.ProgressColumn(
                            "Skills Match", min_value=0, max_value=100, format="%.0f%%"
                        ),
                        "AI Similarity": st.column_config.ProgressColumn(
                            "AI Similarity", min_value=0, max_value=100, format="%.0f%%"
                        ),
                    },
                )

                st.subheader("Your Learning Roadmap")
                for r in results[:5]:
                    with st.expander(f"{r['job']} — {r['skills_match']}%"):
                        for step in r["roadmap"]:
                            st.write(step)
                st.divider()
                st.header("📋 ATS CV Analysis")
                try:
                    render_ats_report(run_ats_check(uploaded.getvalue()))
                except Exception:
                    st.warning("ATS check couldn't be completed for this file.")


# ==============================
# PAGE 2: AI MOCK INTERVIEW
# ==============================

elif page == "AI Mock Interview":
