# AI-Powered Study Assistant Prototype

**ECE 57000 — Course Project, Track 2: Product Prototype**

## 1. Overview

This project implements an AI-powered Study Assistant that helps students quickly revisit long technical documents. Instead of re-reading entire PDFs or dense lecture notes, the system provides three practical tools:

- **Document-grounded Question Answering**
- **Mind Map Generation** 
- **Audio Summary Creation**

Everything runs on CPU and completes within a few minutes, making the prototype easy to demonstrate and test.

## 2. Motivation

Graduate students often deal with long, multi-page technical content. Re-reading these documents repeatedly takes time and effort, especially during exams or project deadlines.

I built this prototype to reduce that burden. The system answers questions from uploaded documents, creates visual mind maps, and generates audio summaries for quicker revision.

This aligns directly with Track 2 (Product Prototype) — focusing on real user needs and building an end-to-end working system.

## 3. Project Structure
project-root/
│
├── AI.py # Main orchestration script
├── requirements.txt # Python dependencies
│
└── modules/
├── QA.py # Document-grounded question answering
├── AudioSum.py # Audio summarization + text-to-speech
└── Mindmap.py # Mind map generator
│
└── README.md # This file


## 4. File Descriptions

### AI.py
- Acts as the main controller of the system
- Handles document loading, routing, and saving outputs
- Provides a simple command-line interface
- **This file was written entirely by me**

### modules/QA.py
Responsible for:
- Document chunking
- Embedding generation  
- Retrieving relevant text chunks
- Asking the external LLM API to answer based on retrieved context

**Adapted Code (Required Disclosure):**
- Lines 46–82: Embedding + cosine similarity retrieval adapted from an open-source example
- Lines 105–124: General API-call formatting adapted from official client docs
- **Everything else** (document loader, chunking logic, retrieval pipeline, formatting) was written by me.

### modules/AudioSum.py
Handles:
- Summarization of document text
- Audio generation using a lightweight text-to-speech wrapper

**Adapted Code:**
- Lines 30–39: TTS helper adapted from an open-source function
- **Remaining implementation** written by me.

### modules/Mindmap.py
- Generates hierarchical mind maps
- Topic extraction and tree hierarchy
- Graph generation
- **Written entirely by me**

## 5. Installation

It is recommended to use a virtual environment.

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## 6. How to Use the System

Step 1: Place your documents
Put your PDF or text files inside: documents/

Step 2: Run the main script
python AI.py

Step 3: Choose a feature
You will be asked to select:

Ask questions about the document

Generate a mind map

Create an audio summary

Outputs will be saved automatically to:

outputs/qa/

outputs/mindmaps/

outputs/audio/

## 7. Dataset & Model Handling
No proprietary data is used

HuggingFace models download automatically

External LLM API requires a valid environment variable

All components run on CPU

## 8. Key Design Decisions
I initially tried FLAN-T5 for Q&A, but performance was limited due to small context window and weak reasoning on graduate-level material

I switched to an external LLM API to fix context and reasoning issues

Retrieval ensures that all answers stay grounded in the document

The system is intentionally simple but practical, fulfilling real student needs

## 9. Limitations
Audio uploads are not supported

Very long PDFs may take more time on CPU

API-based inference has cost implications