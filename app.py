import streamlit

from resume_check.screen import load_page_model, screen_files
from resume_check.text import clean

MAX_FILES = 20

load_cached_page_model = streamlit.cache_resource(load_page_model, show_spinner=False)

streamlit.set_page_config(page_title="Resume Check", layout="wide")
streamlit.title("Resume Check")
streamlit.warning("This is a demo. Do not use it to decide who gets a job.")

uploads = streamlit.file_uploader(f"Resumes (PDF or DOCX, at most {MAX_FILES} files)", accept_multiple_files=True)
job = streamlit.text_area("Job description", height=200)

if streamlit.button("Compare resumes", type="primary"):
    if not uploads:
        streamlit.error("Please upload at least one resume.")
    elif len(uploads) > MAX_FILES:
        streamlit.error(f"Please upload at most {MAX_FILES} files. You uploaded {len(uploads)}.")
    elif not clean(job):
        streamlit.error("Please paste a job description.")
    else:
        with streamlit.spinner("Reading the resumes. The first time, this also trains the model."):
            page_model = load_cached_page_model()
            table, problems = screen_files([(file.name, file.getvalue()) for file in uploads], job, page_model)
        for problem in problems:
            streamlit.error(problem)
        if not table.empty:
            streamlit.dataframe(table, hide_index=True)
            streamlit.caption(
                "Similarity is the TF-IDF cosine similarity between the resume and the job description. "
                "The model score says how strongly the model prefers a category. It is not a chance of success."
            )
            csv = table.to_csv(index=False).encode("utf-8")
            streamlit.download_button("Download as CSV", csv, "resume_check.csv", "text/csv", on_click="ignore")
