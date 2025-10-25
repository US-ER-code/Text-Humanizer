# Text Humanizer + Evaluator

## Overview
This Streamlit application transforms AI-generated text into more natural, human-like writing using Nebius AI Studio models. It also evaluates the rewritten text with semantic similarity, readability, and fluency metrics so you can quickly verify that meaning is preserved while improving tone and flow.

## Features
- **Humanize AI-generated text**: Rewrites content with varied sentence structure, natural rhythm, and mild imperfections.
- **Nebius AI integration**: Uses the Nebius AI Studio `openai/gpt-oss-120b` model through the OpenAI-compatible API.
- **Quality evaluation**: Computes semantic similarity (cosine similarity and BERTScore), readability (Flesch Reading Ease, Flesch-Kincaid Grade, Gunning Fog), and fluency (GPT-2 perplexity).
- **Streamlit UI**: Simple browser-based interface with sidebar configuration and rich result display.

## Prerequisites
- **Python 3.9 or newer**: Ensure it is installed and available on your PATH.
- **Nebius AI Studio account**: Sign in with Google or GitHub to access the API and free credits.
- **Nebius API key**: Required to authenticate every request made by the application.

## Installation
1. Clone or download this repository to your machine.
2. (Recommended) Create and activate a virtual environment:
   ```powershell
   # From the project root
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
   ```bash
   # macOS / Linux alternative
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Obtaining a Nebius AI API Key
1. Go to [Nebius AI Studio](https://studio.nebius.com/).
2. Click **Sign in** and authenticate with your Google or GitHub account.
3. In the top navigation, open **API Keys** (or **Account → API Keys**).
4. Select **Create API Key** and provide a descriptive name (e.g., `text-humanizer`).
5. Copy the generated key and store it securely. You will need it each time you run the application.

> **Tip:** Nebius provides a complimentary credit (currently $1) to new users. Monitor usage within the Nebius console to avoid interruptions.

## Running the Application
1. Ensure your virtual environment is active (if you created one).
2. Start the Streamlit app from the project root:
   ```powershell
   streamlit run humanizer_eval.py
   ```
3. Streamlit will open a local URL (usually `http://localhost:8501/`). If it does not open automatically, copy the provided URL into your browser.

## Using the App
1. Enter your **Nebius API Key** in the sidebar.
2. Paste the AI-generated text you want to humanize into the main text area.
3. Click **Humanize Text** and wait for the success message.
4. Review the rewritten text in both rich display and code block formats. You can copy it directly from either section.
5. (Optional) Click **Evaluate Performance** to compare the original and humanized versions:
   - **Semantic Similarity**: Confirms the meaning is preserved.
   - **Readability**: Shows how easy the text is to read.
   - **Fluency (Perplexity)**: Indicates how naturally the text flows.

## Troubleshooting
- **Missing or invalid API key**: Double-check that you copied the entire key from Nebius AI Studio and that it has not been revoked.
- **Module import errors**: Verify that you installed dependencies with the same interpreter you use to run Streamlit (activating the virtual environment usually resolves this).
- **Slow evaluation**: The GPT-2 perplexity calculation can be resource-intensive on long texts; allow extra time or shorten the input.

## Additional Notes
- The API base URL is already configured in `humanizer_eval.py` to `https://api.studio.nebius.com/v1/`—no extra setup required.
- Consider storing your API key in an environment variable or password manager for convenience and security.
- Customize prompts, metrics, and UI elements inside `humanizer_eval.py` to adapt the tool to your workflow.
