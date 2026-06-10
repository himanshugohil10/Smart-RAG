# myRAG

`myRAG` is a Streamlit application for asking questions about uploaded PDF
documents. It combines dense vector search, BM25 keyword search, cross-encoder
reranking, and Groq-based answer generation.

The app includes role-based access controls for three document levels:

- **Executive** users can query, upload, and delete documents at every level.
- **Employee** users can query, upload, and delete employee and user documents.
- **User** users can query user-level documents only.

## Requirements

- Python 3.10 or newer
- A [Groq API key](https://console.groq.com/keys)
- Internet access on the first run to download the embedding and reranking models

## Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project directory:

   ```env
   GROQ_API_KEY=your_groq_api_key
   ```

4. Start the application:

   ```powershell
   streamlit run main.py
   ```

Open the local URL shown by Streamlit, sign in, upload one or more PDFs, select
the document levels to search, and ask a question.

## User Configuration

Users are loaded from `users.json` when that file exists. Each user must have a
password and one of the roles `EXECUTIVE`, `EMPLOYEE`, or `USER`:

```json
{
  "username": {
    "password": "replace-with-a-secure-password",
    "role": "USER"
  }
}
```

`users.json` and `.env` are ignored by Git because they may contain credentials.
The current authentication implementation stores passwords as plain text and is
intended for local development only.

## How It Works

1. Uploaded PDFs are split into text chunks.
2. Dense vector search and BM25 retrieve candidate chunks.
3. A cross-encoder reranks the candidates.
4. Groq generates an answer from the highest-ranked permitted chunks.

Uploaded documents are stored in memory and are cleared whenever the Streamlit
server restarts.
