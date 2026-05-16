# Deploying to Hugging Face Spaces (Gradio)

Steps to create a live demo on Hugging Face Spaces using this repository:

1. Create a new Git repository (or use this one) and commit the project files, including `app.py`, `requirements.txt`, `best_model.pkl`, and `tfidf_vectorizer.pkl`.

2. On Hugging Face, create a new Space: choose "Gradio" as the SDK and public or private.

3. Clone the newly created Space repo locally and push the project files to it, for example:

```bash
# from your project folder
git init
git add .
git commit -m "Add Gradio app and model"
gh repo create --private # or use `git remote add` to the Spaces repo
git remote add origin https://huggingface.co/spaces/USERNAME/REPO_NAME
git push origin main
```

4. The Space will automatically install dependencies from `requirements.txt` and start the Gradio app. The live URL will be `https://huggingface.co/spaces/USERNAME/REPO_NAME`.

Notes:
- Do NOT commit large files if your Space has size limits. If `best_model.pkl` is large, consider using the Hugging Face Hub to host model artifacts and download them at runtime.
- If you want me to prepare the repository for pushing (or push for you), provide the Space repo URL or grant access.
