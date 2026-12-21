# business-case-studies

## Daily AI/ML case studies

This repository can generate one AI/ML/GenAI interview case study each day.
The scheduled GitHub Actions workflow uses Gemini 3.5 Flash-Lite's free API
tier and opens a pull request so the generated content can be reviewed before
it is merged.

### One-time setup

1. Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey).
   Gemini's free tier has usage limits that can change. Google states that
   content submitted on the free tier may be used to improve its products, so
   do not include private or sensitive information in prompts.
2. In this repository, open **Settings → Secrets and variables → Actions**.
3. Create a repository secret named `GEMINI_API_KEY` and paste the key there.
   Never add the key to a source file or commit it.
4. Under **Settings → Actions → General**, allow GitHub Actions to create pull
   requests.
5. Ensure Actions is enabled for the repository. The workflow runs daily at
   9:00 AM India Standard Time and can also be started manually from the
   **Actions** tab.

Each run adds a dated Markdown case study under `case-studies/` and opens a PR.
Review factual claims and the proposed solution before merging; scenarios and
metrics are intended as interview practice, not verified real-world results.