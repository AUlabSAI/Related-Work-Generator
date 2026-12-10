"""Small Streamlit client for the run API."""
from __future__ import annotations

import os
import time

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Related Work Generator", page_icon="📚")
st.title("Related Work Generator")
st.write("Search scholarly sources and collect relevant papers with validated BibTeX.")

api_url = st.sidebar.text_input("API URL", os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
api_token = st.sidebar.text_input("API token", os.getenv("API_TOKEN", ""), type="password")
headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}

with st.form("start_run"):
    topic = st.text_area("Research topic", placeholder="e.g. Retrieval augmented generation for legal question answering")
    submitted = st.form_submit_button("Start paper search", type="primary")

if submitted:
    try:
        response = requests.post(f"{api_url}/runs", json={"topic": topic}, headers=headers, timeout=20)
        response.raise_for_status()
        st.session_state["run_id"] = response.json()["id"]
    except requests.RequestException as exc:
        st.error(f"Could not start run: {exc}")

run_id = st.session_state.get("run_id")
if run_id:
    try:
        response = requests.get(f"{api_url}/runs/{run_id}", headers=headers, timeout=20)
        response.raise_for_status()
        run = response.json()
        st.subheader(f"Run {run_id[:8]}")
        st.write(f"**Status:** {run['status'].capitalize()}")
        if run["status"] in {"queued", "running"}:
            st.info("Searching and ranking papers…")
            time.sleep(3)
            st.rerun()
        elif run["status"] == "failed":
            st.error(run.get("error") or "Run failed")
        elif run["status"] == "succeeded":
            st.success("Run completed")
            metrics = (run.get("result") or {}).get("metrics") or {}
            cols = st.columns(3)
            cols[0].metric("Papers passing relevance", metrics.get("papers_after_gate", "—"))
            cols[1].metric("BibTeX entries", metrics.get("bibtex_entries_retrieved", "—"))
            cols[2].metric("Runtime", f"{metrics.get('runtime_seconds', '—')} s")
            for filename in run.get("files", []):
                try:
                    file_response = requests.get(
                        f"{api_url}/runs/{run_id}/files/{filename}", headers=headers, timeout=30)
                    file_response.raise_for_status()
                    st.download_button(
                        f"Download {filename}", data=file_response.content,
                        file_name=filename, key=f"download-{filename}")
                except requests.RequestException as exc:
                    st.warning(f"Could not load {filename}: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not retrieve run status: {exc}")
