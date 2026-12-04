# Interview IQ
_3rd Place Winner – MadHacks 2025_

Interview practice in the browser. A Flask backend asks Gemini for five questions, runs MediaPipe face, pose and hand tracking on webcam frames while the answers come in, and sends each answer back to Gemini for feedback that is shown in a chat box and read aloud. It covers technical, behavioral and system design interviews.

Built for job seekers, students and professionals who want to work on their communication, body language and technical articulation.

![Overview: the browser page sends webcam frames and answers to the Flask routes, which call BehaviorAnalyzer, the Gemini API and the speech functions, keep sessions in memory and write frame records to MongoDB or a file](docs/figures/overview.svg)

*Figure 1 - the page's JavaScript talks only to the Flask routes in `app.py`, and the routes call the analyzers, Gemini, the speech functions and the database. Speech uses the microphone and speakers of the machine running Flask, not the browser's.*

## Setup & Run
```
cd ai-interviewer/backend
pip install -r requirements.txt
pip install sentence-transformers rouge-score
python app.py
```
The page is on `http://localhost:5004`

- the second `pip` line is not from `requirements.txt` - `modules/evaluation_module.py` imports `sentence_transformers` and `rouge_score`, and `app.py` imports that module at start. The repo does not list or pin them, so these are the usual pip names for those two imports
- the Gemini key is a string literal in the code, not an env var - `genai.configure(api_key=...)` in `app.py` and `API_KEY` in `modules/evaluation_module.py`. Put your own key in both before running
- MongoDB is optional - `BehaviorDatabase` tries `mongodb://localhost:27017/` for up to 5 seconds at start, then falls back to `frame_data_<session_id>.json` files in the working directory
- start-up does all the loading - `app.py` builds the three MediaPipe models, loads the `all-MiniLM-L6-v2` sentence-transformers model and tries MongoDB before the server starts listening

The commands come from `requirements.txt`, the imports and the `__main__` block of `app.py`. They were not re-run for this write-up.

## How It Works

`python app.py` starts one Flask app that serves the page and every JSON route. A session is four kinds of request:

1. `POST /api/start_session` - the page sends the interview type (`Technical`, `Behavioral` or `System Design`). The server asks `gemini-pro` for 5 questions, splits the reply into lines, stores the session in the `sessions` dict under a timestamp id (`%Y%m%d_%H%M%S`), reads the first question aloud with `pyttsx3` and returns the id and the questions.
2. `POST /api/analyze_frame` - about every 33 ms (`1000 / 30` in `video-processor.js`) the page draws the `<video>` element to a canvas, encodes it as JPEG (quality 0.8) and posts it. The reply is the metrics dict, which fills the live panel under the video.
3. `POST /api/evaluate_answer` - each answer typed into the chat box is sent with the index of the question on screen. Gemini writes feedback on it, the server reads the feedback aloud and returns it to the chat. The mic button fills the chat box through `GET /get_message` first: the server records from its own microphone and transcribes with `recognize_google()`.
4. `POST /api/end_session` - the page sends the chat history and the timer value. Gemini writes an analysis of the answers, and the review card shows it with an overall score and four behaviour numbers (fixed values right now, see Issues & Special Notes).

The Previous and Next buttons only change which question is on screen. Only the first question is read aloud.

`app.py` has two more routes that the page does not call: `POST /api/speech_to_text` (same as `/get_message`, but returns `text` instead of `message`) and `POST /api/print_summary`.

### One frame

![One frame: the browser page posts a JPEG to /api/analyze_frame, the three analyzers inside BehaviorAnalyzer each return their fields, and the merged metrics go back to the browser, into the in-memory sessions dict and through BehaviorDatabase to MongoDB or a fallback file](docs/figures/how-it-works.svg)

*Figure 2 - one frame's path. Each analyzer adds its own fields to one metrics dict, and that dict goes back to the browser, into the session's in-memory list and to `BehaviorDatabase`.*

The route decodes the base64 JPEG with `cv2.imdecode` and hands the BGR frame to `BehaviorAnalyzer.analyze_frame()`. The reply has four fields:

| Field | Comes from | Values |
|---|---|---|
| `smile_intensity` | `FacialAnalyzer` - FaceMesh, 1 face | 0.0 to 1.0 |
| `posture` | `PostureAnalyzer` - Pose | `Upright Posture`, `Slumped Posture`, `Unknown` |
| `slumped_time` | `PostureAnalyzer` | seconds |
| `fidget_status` | `HandAnalyzer` - Hands | `Fidgeting Detected`, `No Fidgeting`, `No Hands Detected` |

- smile - the first frame with a face is kept as the neutral baseline (that frame scores 0.0). Later frames compare five mouth measurements with it, weighted 0.35 mouth width, 0.25 corner elevation, 0.15 mouth height, 0.15 teeth visibility, 0.1 smile-line depth. The result is mixed with the mean of up to 3 recent values (0.8 / 0.2), put through `tanh` and clipped to 0..1
- posture - slumped when the vertical gap between the nose and the shoulder midpoint is under 0.25 in landmark units (`0.1` + `0.15` in `_analyze_posture()`), upright otherwise. `slumped_time` adds up the time between consecutive slumped frames
- fidgeting - the wrist (landmark 0) of the first detected hand moving more than 0.1 between two consecutive detections, counted at most once per second (`fidget_cooldown = 1.0`)

### What is stored

- `sessions` dict in `app.py` - interview type, questions, start time and every frame's metrics, keyed by session id. In memory only
- MongoDB `interview_db.behavior_data` - one record per frame from `BehaviorDatabase.save_frame_data()`: `timestamp`, `smile_intensity`, `eye_contact`, `arms_status`, `fidget_status`, `slumped_time`. The record has no session id and no `posture`, and `eye_contact` and `arms_status` are `Unknown` on this path (the analyzer does not report them)
- `frame_data_<session_id>.json` - the same record as one JSON line per frame, written when MongoDB is not reachable or an insert fails

## What's In The Repo

All the code is under `ai-interviewer/`. Paths below are relative to it.

- `backend/app.py` - the Flask app: all 8 routes, the `sessions` dict and the Gemini calls
- `backend/modules/behavior_analysis.py` - `FacialAnalyzer`, `PostureAnalyzer`, `HandAnalyzer` and `BehaviorAnalyzer`, plus a standalone OpenCV webcam loop (`main()`) with its own drawing and session classes
- `backend/modules/behavior_database.py` - `BehaviorDatabase`, MongoDB with a JSON lines file fallback
- `backend/modules/speech_processor.py` - `text()` (microphone -> text) and `speech()` (text -> speakers)
- `backend/modules/evaluation_module.py` - text similarity scores (TF-IDF cosine, Jaccard, fuzzy ratio, sentence embeddings, ROUGE-1 and ROUGE-L, Flesch reading ease) and feedback builders. `app.py` imports it, and only `/api/print_summary` calls into it
- `frontend/templates/index.html` - the single page, three stages: pick a type, interview, review
- `frontend/static/js/app.js` - creates `VideoProcessor` and `InterviewManager`, then binds the page's buttons on `DOMContentLoaded`
- `frontend/static/js/interview.js` - session flow, question navigation, chat, timer and the review card
- `frontend/static/js/video-processor.js` - canvas capture and the 30 fps POST loop
- `frontend/static/css/styles.css` - styles
- `backend/requirements.txt` - 13 pinned packages
- `backend/data/metrics/20250222_220734_metrics.jsonl` - 47 recorded frame records (see Example)

`backend/` also has modules that `app.py` does not import: `modules/interview_manager.py`, `modules/question_generator.py`, `database/db_manager.py`, `modules/behavior_detector.py`, `modules/main.py` and `config.py`. In that order they hold a session manager class with rule-based answer scores, a question generator with 15 fallback questions, a second MongoDB wrapper, a detector that also reports eye contact and crossed arms, a webcam loop that drives that detector, and a `Config` class that reads 14 settings from the environment.

## Example

`ai-interviewer/backend/data/metrics/20250222_220734_metrics.jsonl` holds 47 frame records from one session, 29 seconds from first to last. One line of it, wrapped here:

```
{"smile_intensity": 0.4193920048031787,
 "eye_contact": "Maintaining Eye Contact",
 "posture": "Slumped Posture",
 "arms_status": "Arms Crossed",
 "fidget_status": "No Hands Detected",
 "slumped_time": 0.0,
 "timestamp": "2025-02-22T22:08:01.018316",
 "session_id": "20250222_220734"}
```

These records carry the six fields `BehaviorDetector` reports, so `eye_contact` and `arms_status` are filled in. The records the Flask app writes have the fields listed under What is stored.

## Optimizations Worth Doing Next (not done here)

No code was changed in this pass. The costs that matter are in how the pieces are wired, and changing any of them changes behaviour.

- `frontend/static/js/video-processor.js` `startProcessing()` - `setInterval` calls `processFrame()` every 33 ms and does not wait for the previous `fetch` to come back. Each frame runs three MediaPipe models on the server, so whenever that takes longer than 33 ms the requests overlap and the live panel can fall behind the camera. Skipping a tick while a request is in flight (one boolean) would drop frames instead of queueing them. Not done because it changes how many frames are analysed and stored
- `backend/app.py` `start_session()` and `evaluate_answer()` - both call `text_to_speech()` before returning, and `speech()` blocks in `engine.runAndWait()` until the whole text is spoken (`start_session()` then sleeps 1 more second). The questions and the feedback reach the browser only after the audio is done. Speaking from a worker thread, or in the browser, would take the audio out of the response time. Not done because it changes ordering and timing, and `pyttsx3` in a thread needs testing
- `backend/app.py` `analyze_frame()` - every frame's metrics dict is appended to `sessions[session_id]['metrics']`, nothing reads the list and sessions are not removed, so memory grows by one dict per frame for as long as the server runs. Four running counters per session (frames, upright frames, smile sum, fidget count) would be O(1) memory and would let `end_session()` report measured numbers. Not done because it changes what the review card shows
- `backend/modules/evaluation_module.py` - `SentenceTransformer('all-MiniLM-L6-v2')` is built at import and `app.py` imports the module at start, but no route reaches `semantic_similarity()`. Building it on first use would take the model out of start-up. Not done because a load error would then show up on the first call and not at start
- `frontend/static/js/video-processor.js` `captureFrame()` - the canvas takes the camera's full `videoWidth` x `videoHeight` and the JPEG travels as a base64 string inside JSON (4/3 the size of the bytes). Drawing to a smaller canvas, or posting the JPEG as a binary body, would cut the upload and the decode work per frame. Not done because a smaller frame changes what the models see, and a binary body changes the request format of the route
- `backend/modules/behavior_analysis.py` `BehaviorAnalyzer.analyze_frame()` - each of the three analyzers converts the frame from BGR to RGB itself, so every frame is converted 3 times. Converting once and passing the RGB frame down saves 2 full-frame conversions per frame. Not done because it changes what `analyze_frame(frame)` accepts in the three analyzer classes, and the saving is probably small next to the three model runs (not measured)

## Issues & Special Notes

- the review numbers are fixed values - `end_session()` uses `smile_intensity` 0.75, eye contact 85.0, posture 90.0 and 2 fidgets, so the overall score `0.75 * 25 + 85.0 * 0.35 + 90.0 * 0.4` comes out as 84.5 for every session. The per-frame metrics collected during the session are not used for the review yet
- needs a Gemini API key, set in the code (see Setup & Run) - `config.py` and `modules/question_generator.py` read `GEMINI_API_KEY` from the environment, but the app imports neither
- speech is server-side - the microphone and speakers are those of the machine running Flask, so the browser has to be on that machine. Recording and speaking both block the request they run in
- one `BehaviorAnalyzer` serves every session - the smile baseline is the first face seen after the server starts and stays until a restart, and `slumped_time` keeps counting across sessions
- the live panel's Eye Contact line has no data - `/api/analyze_frame` returns no `eye_contact`. Eye contact and crossed arms are only computed in `modules/behavior_detector.py`, which the app does not use
- `gemini-pro` is the model name in every Gemini call (`app.py` lines 34 and 198). Whether the API still serves that name was not checked

## Requirements

- Python 3 (the repo does not say which version) with the 13 pinned packages in `ai-interviewer/backend/requirements.txt` - `flask`, `flask-cors`, `opencv-python`, `numpy`, `pymongo`, `google-generativeai`, `SpeechRecognition`, `pyttsx3`, `python-dotenv`, `mediapipe`, `scikit-learn`, `textstat`, `fuzzywuzzy`. Whether these exact pins still install together was not checked
- `sentence-transformers` and `rouge-score` - imported by `evaluation_module.py`, not in `requirements.txt`
- a Gemini API key
- a webcam for the browser, plus a microphone and speakers on the machine running Flask
- MongoDB on `localhost:27017` - optional
- internet access - Gemini, Google speech recognition, and the Inter font CSS that `index.html` loads from cdnjs
- no build step for the frontend - Flask serves the HTML, CSS and ES modules as they are

Right now the live loop runs through `app.py`: questions, per-frame metrics, feedback per answer and speech. The review numbers at the end of a session are fixed values for now, and `backend/` holds more modules than the app uses.
