# Careerly AI — Job Search & Career Assistant

An AI-powered career assistance platform that brings job discovery, resume analysis, job matching, company research, and career guidance into one application.

Careerly AI currently uses Streamlit, Python, Google's Gemini API, JSearch (RapidAPI), SQLite, and ChromaDB.

> **Project status:** The current application is a Streamlit-based prototype. A migration towards a modular FastAPI backend, Next.js frontend, and PostgreSQL database is planned. These components are not yet implemented.

**Live Demo:** https://job-search-ai-agent.streamlit.app/

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Application Architecture](#application-architecture)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [Environment Configuration](#environment-configuration)
- [Application Modules](#application-modules)
- [Database Design](#database-design)
- [AI and RAG Pipeline](#ai-and-rag-pipeline)
- [Testing](#testing)
- [Data Storage and Privacy](#data-storage-and-privacy)
- [Known Limitations](#known-limitations)
- [Development Roadmap](#development-roadmap)
- [License](#license)

---

## Overview

Job searching involves multiple disconnected activities: discovering relevant opportunities, understanding job requirements, improving resumes, researching employers, and tracking applications.

Careerly AI aims to bring these activities together through an integrated career assistance application.

The platform combines external job listings with AI-assisted resume analysis and a document-based career assistant.

The primary goals are:

- Simplify job discovery and filtering.
- Help candidates understand their resume alignment with job descriptions.
- Identify potential skill gaps.
- Provide actionable resume improvement suggestions.
- Offer career guidance using retrieved reference documents.
- Organize saved opportunities and application progress.

---

## Features

### 1. Job Discovery

Search for job opportunities using the JSearch API through RapidAPI.

Features include:

- Keyword-based job searching.
- Location and company filtering.
- Employment type filtering.
- Remote-work identification.
- Experience-related filtering.
- Salary-based filtering.
- Sorting job results.
- Direct links to original job listings.
- Saving opportunities to the application tracker.

The application also contains predefined demonstration listings as an API-failure fallback. These are not verified live vacancies.

### 2. Resume Analysis

Upload a text-based PDF resume for AI-assisted analysis.

The application supports:

- PDF text extraction.
- General resume feedback.
- ATS-oriented keyword analysis.
- Strength identification.
- Missing skill identification.
- Improvement recommendations.

The analysis is generated using Gemini and should be treated as guidance rather than a guaranteed ATS evaluation.

### 3. Resume-to-Job Matching

Evaluate a resume against an individual job description.

The application combines:

- Technical skill extraction.
- Skill overlap calculations.
- Text similarity.
- Gemini-generated evaluation.

The matching utility uses a weighted scoring approach:

| Component | Weight |
|---|---:|
| Technical skill overlap | 40% |
| Text similarity | 30% |
| Gemini evaluation | 30% |

The resulting score is a heuristic compatibility estimate, not a score produced by an actual recruitment ATS.

### 4. Tailored Resume Generation

Generate a job-specific resume draft using the candidate's extracted resume text and the target job description.

The application provides:

- AI-generated resume content.
- Tailored resume preview.
- PDF export.

Generated content should be reviewed for factual accuracy before being used in an application.

### 5. AI Career Coach

A Gemini-powered conversational career assistant using Retrieval-Augmented Generation (RAG).

It can use:

- Career reference documents.
- Interview preparation material.
- Extracted resume text when available.

The assistant retrieves relevant document chunks and incorporates them into the response context.

### 6. Company Research

Generate company research reports using:

- Company information found in current job search results.
- Gemini-generated company insights.
- Career and interview preparation recommendations.

The AI-generated information is not independently verified by a dedicated company intelligence API.

### 7. Application Tracker

Save and manage job opportunities through a local SQLite database.

Supported application statuses:

- Saved
- Applied
- Interview
- Rejected
- Offer

The tracker supports:

- Saving opportunities.
- Updating application status.
- Deleting tracked opportunities.
- Viewing application progress.
- Exporting job and application reports.

### 8. PDF Export

Generate PDF reports for:

- Job search results.
- Application tracking information.
- Tailored resumes.

Unicode font support is an identified improvement area.

---

## Application Architecture

The current application follows a modular Python architecture.

```mermaid
flowchart TD
    A[Streamlit Application] --> B[Home Dashboard]
    A --> C[Job Search]
    A --> D[Resume Studio]
    A --> E[AI Career Coach]
    A --> F[Application Tracker]
    A --> G[Company Research]
    A --> H[User Profile]

    C --> I[JSearch API]
    C --> J[Job Filtering and Matching]

    D --> K[PDF Text Extraction]
    D --> L[Gemini Resume Analysis]
    D --> M[Resume Tailoring]

    E --> N[RAG Pipeline]
    N --> O[Document Chunking]
    O --> P[Gemini Embeddings]
    P --> Q[ChromaDB]
    N --> R[Gemini Response Generation]

    F --> S[SQLite Database]
    H --> S

    G --> T[Job Listing Information]
    G --> U[Gemini Company Insights]

    J --> V[PDF Export]
    M --> V
    F --> V
```

### Project Structure

```text
job-search-ai-agent/
│
├── app.py
│
├── src/
│   ├── __init__.py
│   ├── ai.py
│   ├── chatbot.py
│   ├── company.py
│   ├── company_lookup.py
│   ├── database.py
│   ├── export.py
│   ├── jobs.py
│   ├── pdf_reader.py
│   ├── rag.py
│   ├── saved_jobs.py
│   ├── ui.py
│   └── utils.py
│
├── documents/
│   ├── career_guide.pdf
│   ├── interview_guide.pdf
│   └── README.md
│
├── tests/
│   ├── test_database.py
│   └── test_utils.py
│
├── docs/
│   ├── architecture.md
│   └── viva.md
│
├── .devcontainer/
│   └── devcontainer.json
│
├── .env.example
├── .gitignore
├── requirements.txt
├── run_tests.py
└── README.md
```

Runtime-generated directories and files such as `chroma_db/`, `uploads/`, and `jobs_tracker.db` are created locally and are not part of the source repository.

---

## Technology Stack

| Category | Technology |
|---|---|
| Application UI | Streamlit |
| Programming Language | Python |
| Generative AI | Google Gemini |
| AI Python SDK | google-generativeai |
| Job Search API | JSearch through RapidAPI |
| Relational Database | SQLite |
| Vector Database | ChromaDB |
| Embeddings | Gemini Embeddings |
| PDF Text Extraction | PyPDF2 |
| PDF Generation | FPDF2 |
| HTTP Requests | Requests |
| Environment Configuration | python-dotenv |
| Testing | pytest |

---

## Getting Started

### Prerequisites

Install the following:

- Python 3.11 or later recommended.
- Git.
- Google Gemini API key.
- RapidAPI key with access to JSearch.

### 1. Clone the repository

```bash
git clone https://github.com/Itssonia7/job-search-ai-agent.git

cd job-search-ai-agent
```

### 2. Create a virtual environment

Linux/macOS:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

Windows:

```powershell
python -m venv .venv

.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local environment configuration file:

```bash
cp .env.example .env
```

Add your actual API credentials to `.env`.

Alternatively, create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your_gemini_api_key"

RAPIDAPI_KEY = "your_rapidapi_key"

RAPIDAPI_HOST = "jsearch.p.rapidapi.com"
```

Never commit `.env` or `.streamlit/secrets.toml`.

### 5. Run the application

```bash
streamlit run app.py
```

The application should be available at:

```text
http://localhost:8501
```

---

## Environment Configuration

The application currently expects these configuration variables:

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google Gemini API credential |
| `RAPIDAPI_KEY` | RapidAPI authentication credential |
| `RAPIDAPI_HOST` | JSearch API host |

A template is provided in `.env.example`.

Obtain credentials from:

- [Google AI Studio](https://aistudio.google.com/)
- [RapidAPI JSearch](https://rapidapi.com/letscrape-66751536852/api/jsearch)

Do not place real credentials in source files, documentation, commits, screenshots, or issue reports.

---

## Application Modules

### `app.py`

Main Streamlit entry point.

Responsible for:

- Page configuration.
- Navigation.
- Dashboard rendering.
- Connecting application modules.
- Managing Streamlit session state.

### `src/jobs.py`

Handles:

- JSearch API requests.
- Job result retrieval.
- API response handling.
- Demonstration listing fallback.

### `src/ai.py`

Contains Gemini-powered functionality for:

- Job analysis.
- Resume analysis.
- Resume-to-job evaluation.
- Tailored resume generation.

### `src/rag.py`

Implements:

- Document loading.
- Text chunking.
- Embedding generation.
- ChromaDB integration.
- In-memory retrieval fallback.
- Resume document processing.
- Context retrieval.

### `src/chatbot.py`

Combines retrieved context, resume information, and Gemini response generation to provide career guidance.

### `src/database.py`

Provides SQLite operations for:

- Saving opportunities.
- Retrieving applications.
- Updating application status.
- Deleting applications.
- Reading and updating the user profile.

### `src/company.py`

Provides company information derived from job listings and Gemini-generated company insights.

### `src/pdf_reader.py`

Extracts text from uploaded PDF documents.

### `src/export.py`

Generates PDF reports and tailored resume documents.

### `src/utils.py`

Contains reusable utilities for:

- Salary formatting.
- Technical skill extraction.
- Text similarity.
- Hybrid matching scores.
- Notice-period compatibility checks.

---

## Database Design

### SQLite

The application uses a local SQLite database:

```text
jobs_tracker.db
```

It currently contains two tables.

#### 1. Applications

Stores saved job opportunities and application progress.

| Column | Purpose |
|---|---|
| `job_id` | Primary key |
| `job_title` | Job designation |
| `employer_name` | Company |
| `job_city` | Location |
| `job_apply_link` | Application URL |
| `status` | Application stage |
| `date_added` | Creation timestamp |
| `date_updated` | Last update timestamp |
| `job_description` | Stored job description |

#### 2. User Profile

Stores career preferences and candidate information.

| Column | Purpose |
|---|---|
| `id` | Profile identifier |
| `name` | Candidate name |
| `email` | Email |
| `phone` | Phone number |
| `preferred_role` | Target role |
| `preferred_location` | Preferred location |
| `remote_preference` | Work preference |
| `experience_level` | Experience category |
| `notice_period` | Availability |
| `skills` | Candidate skills |
| `preferred_salary` | Salary expectation |
| `education` | Education details |

**Current limitation:** The profile implementation is restricted to a single profile record (`id = 1`). Authentication and multi-user isolation have not yet been implemented.

### ChromaDB

The vector database is stored locally in:

```text
chroma_db/
```

The current collection is:

```text
career_assistant
```

It stores embedded document chunks and associated metadata for retrieval.

---

## AI and RAG Pipeline

Careerly AI uses Retrieval-Augmented Generation to provide context-aware career guidance.

The current pipeline is:

```text
Reference PDFs / Uploaded Resume
              |
              v
        PDF Text Extraction
              |
              v
        Text Chunking
              |
              v
      Gemini Embedding API
              |
              v
           ChromaDB
              |
              v
        User Question
              |
              v
       Query Embedding
              |
              v
       Context Retrieval
              |
              v
       Gemini Generation
              |
              v
          AI Response
```

### Document Chunking

The current implementation uses approximately:

- Chunk size: 1,000 characters.
- Overlap: Approximately 20% of the current chunk.

### Embedding Models

The code currently attempts:

1. `gemini-embedding-001`
2. `text-embedding-004` as a fallback.

### Retrieval

The application requests up to five relevant document chunks for a question.

### Reference Documents

The `documents/` directory contains career and interview preparation guides.

Additional suitable text-based PDF reference documents can be added to this directory.

---

## Testing

The repository contains automated tests for utility functions and database operations.

Install pytest:

```bash
pip install pytest
```

Run the test suite:

```bash
python -m pytest -v
```

Run the utility tests separately:

```bash
python -m pytest tests/test_utils.py -v
```

Run the database tests separately:

```bash
python -m pytest tests/test_database.py -v
```

The test suite is being expanded. Comprehensive API integration, AI service, RAG, and end-to-end workflow tests are not yet available.

---

## Data Storage and Privacy

The current application is designed as a single-user prototype.

It uses local storage for application and AI-related data:

| Data | Storage |
|---|---|
| Saved applications | SQLite |
| User profile | SQLite |
| Reference document embeddings | ChromaDB |
| Uploaded resume files | Local `uploads/` directory |
| Resume text and session state | Streamlit session state and RAG processing |

### Important Security Considerations

- Never commit API credentials.
- Never commit private resumes or personal documents.
- Local database and vector-store files must remain excluded from Git.
- The current implementation does not provide authentication or user-specific data isolation.
- Do not use the current public deployment for multiple users' confidential resume or application information.

These limitations are part of the planned architecture and security improvements.

---

## Known Limitations

The current implementation has several limitations that are being addressed:

1. **Single-user database model:** User profiles and application records are not isolated by authenticated user accounts.
2. **Local persistence:** SQLite and ChromaDB use local filesystem storage.
3. **Job search integration:** Only JSearch is currently integrated.
4. **Demonstration fallback:** Predefined job listings may be returned when the external API fails.
5. **Company research:** Dedicated company intelligence APIs are not integrated.
6. **PDF parsing:** Image-only and scanned PDF documents are not supported through OCR.
7. **RAG ingestion:** Document deduplication and lifecycle management require improvement.
8. **Resume matching:** Matching scores are estimates and require further evaluation.
9. **Production architecture:** The current application has not yet been migrated to a separate frontend and backend.

---

## Development Roadmap

Careerly AI is being developed towards a more modular, production-oriented architecture.

Planned improvements include:

### Backend Modernization

- FastAPI backend.
- REST API architecture.
- PostgreSQL database.
- SQLAlchemy ORM.
- Alembic database migrations.
- Redis caching.
- Authentication and authorization.
- Improved API error handling.

### Frontend Modernization

- Next.js.
- React.
- TypeScript.
- Tailwind CSS.
- Reusable component architecture.
- Responsive dashboard.
- API-driven frontend workflows.

### AI Improvements

- Gemini SDK modernization.
- Improved resume matching.
- More reliable RAG ingestion and retrieval.
- Resume privacy and data isolation.
- Mock interview workflows.
- LinkedIn profile optimization.
- Improved company research.

### Engineering and Open Source

- Expanded automated test coverage.
- GitHub Actions CI.
- Docker-based development environment.
- API documentation.
- Architecture documentation.
- Contribution guidelines.
- Security documentation.

These are planned improvements, not claims about currently available functionality.

---

## License

A project license has not yet been added.

A suitable open-source license will be selected and included before accepting external contributions.
