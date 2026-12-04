# Interview IQ 🎙️🤖  
_3rd Place Winner – MadHacks 2025_

**Interview IQ** is an AI-powered real-time interview preparation platform that provides instant, personalized feedback across technical, behavioral, and system design interviews. Built for job seekers, students, and professionals looking to refine their communication, body language, and technical articulation.

---

## 🔥 Features

- 🎥 **Live Video Analysis**  
  Tracks facial expressions, eye contact, and posture using OpenCV.

- 🧠 **AI-Powered Response Scoring**  
  Evaluates answers for relevance, structure, and fluency via Google Gemini Pro.

- 🎙️ **Speech Analysis**  
  Detects filler words, speaking pace, tone, and clarity.

- 📊 **Performance Dashboard**  
  Visual feedback and session comparisons to track improvement over time.

- 🔁 **Multiple Interview Modes**  
  Supports behavioral, technical, and system design scenarios.

---

## 🛠️ Tech Stack

| Frontend       | Backend      | AI & Analysis      | DevOps & Database      |
|----------------|--------------|--------------------|-------------------------|
| React.js       | Flask (Python) | OpenCV, Gemini Pro | MongoDB, Render, GitHub |
| Tailwind CSS   | REST APIs     | NLP, Facial Tracking |                       |




## Running the tests

```bash
cd ai-interviewer/backend
pip install -r requirements.txt pytest
python -m pytest tests
```

No MongoDB, camera or Gemini calls are needed. The database runs on its file fallback inside a temp directory, and the
Gemini model is a stub. `evaluation_module` loads the `all-MiniLM-L6-v2` sentence model at import. Its tests run offline
when that model is already cached, and are skipped otherwise.

**Covered:** `evaluation_module` (Jaccard, fuzzy, TF-IDF, readability, ROUGE, semantic similarity, tip bands, behavioural
metrics), `question_generator` (response cleaning, five-question cap, fallbacks, type aliases), `database/db_manager`
(file-fallback CRUD) and `interview_manager` (answer scoring, overall score, full session lifecycle, zero-answer sessions,
unknown sessions).

**Known bugs, pinned as strict `xfail`:**
- `_get_default_questions("technical")` and `("system_design")` return the behavioural questions (missing map keys).
- `_calculate_clarity` counts the empty piece after the final period as a sentence.
- `_calculate_relevance` divides by zero for an empty question.
- `calculate_behavioral_metrics([])` divides by zero.
- Session ids are second-resolution timestamps, so two sessions in the same second collide.

**Not covered:** `behavior_analysis.py` / `behavior_detector.py` (camera and MediaPipe), `speech_processor.py`, the Gemini calls
themselves, and `app.py` routes.

**Security:** a Gemini API key is hardcoded in `evaluation_module.py` and in `question_generator.py` as the fallback.
Rotate it and load it from the environment only.
