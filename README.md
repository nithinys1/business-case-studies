# business-case-studies

## Daily AI/ML case studies

This repository can generate five AI/ML/GenAI interview case studies and
illustrative Python demos each day. The scheduled GitHub Actions workflow uses
Gemini 3.5 Flash-Lite's free API tier, validates the Markdown and Python syntax,
then opens a pull request and requests auto-merge.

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
5. Under **Settings → General → Pull Requests**, enable **Allow auto-merge**.
6. Ensure Actions is enabled for the repository. The workflow runs at 9:00 AM,
   12:00 PM, 3:00 PM, 6:00 PM, and 9:00 PM India Standard Time. It can also be
   started manually from the **Actions** tab by choosing a run slot.

Each run is organized by topic, then date and India-time slot:

```text
case-studies/<topic-slug>/<YYYY-MM-DD-slot>/
├── README.md
└── code/
    ├── README.md
    └── main.py
```

Topics rotate across classical ML, NLP, GenAI/RAG, LLM evaluation and safety,
hybrid systems, AI science, and production ML/AI.

Each guide explains the scenario and root cause, how to frame the problem,
architecture and implementation choices, why techniques fit versus
alternatives, worked examples, evaluation metrics, production risks, and
interview follow-ups. Generated Python uses synthetic data and the standard
library; it is syntax-checked but never executed by the workflow.

The PR and files are identified as AI-generated. Review technical claims and
code before relying on them. Gemini free-tier limits apply, and GitHub may wait
to auto-merge if repository branch-protection checks are required.

## Weekly email reminder for the portfolio

The separate `Weekly AI portfolio reminder` workflow sends one email each
Monday at 9:00 AM India Standard Time. It includes a recent paper from arXiv's
AI/ML categories as a research lead, a short abstract excerpt, a source link,
and prompts for turning the topic into a manually researched case study in
[ai-engineering-case-studies](https://github.com/nithinys1/ai-engineering-case-studies).
This is a research hint, not a verified production incident. The workflow does
not generate content or push changes.

### One-time email setup

The workflow sends mail through Gmail SMTP. In your GitHub account, create
these repository secrets under **Settings → Secrets and variables → Actions**:

1. `REMINDER_TO_EMAIL`: the address where you want to receive the reminder.
2. `REMINDER_GMAIL_USERNAME`: the Gmail account used to send the reminder.
3. `REMINDER_GMAIL_APP_PASSWORD`: an app password for that sender account, not
   your normal Google password. Google requires 2-Step Verification for app
   passwords, and the option may be unavailable for some account types.

Do not put email addresses or mail credentials in workflow files or commit
them. After adding the secrets, run `Weekly AI portfolio reminder` once manually
from the **Actions** tab to verify delivery. If it fails, check that the Gmail
account permits app passwords and that all three secrets are set correctly.

After each daily case-study pull request is merged, the publishing workflow
uses the same secrets to send a separate email. Its subject contains the
topic; the message includes the full case-study guide, demo README, Python
source, and direct links in a colorful HTML layout with a matching plain-text
fallback. The generator has five daily slots, so this can send up to five
long case-study emails per day in addition to the weekly reminder.
The publishing job waits up to 10 minutes for auto-merge; if it is still
pending after that, no publication email is sent by that run.