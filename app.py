from flask import Flask, request, jsonify
import requests
import google.generativeai as genai
from PyPDF2 import PdfReader
from io import BytesIO
import os
import json

app = Flask(__name__)

# Gemini initialization
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyAjKpYgP_jEV7mMrTAp5-16RHfq5JCl4Rk")
genai.configure(api_key=GEMINI_API_KEY)

# Try models in order (free tier compatible)
GEMINI_MODELS = ["gemini-2.0-flash", "gemini-1.5-flash"]
model = None
for model_name in GEMINI_MODELS:
    try:
        model = genai.GenerativeModel(model_name)
        break
    except Exception:
        continue

if model is None:
    model = genai.GenerativeModel("gemini-1.5-flash")

# Zoho Recruit API credentials
ZOHO_CLIENT_ID = os.environ.get("ZOHO_CLIENT_ID", "1000.5O70A013UCVOKBYDUL6WW1RF5IMCCJ")
ZOHO_CLIENT_SECRET = os.environ.get("ZOHO_CLIENT_SECRET", "182ec8f6e5ebbc8a7926128ba68e2ec2de07ace096")
ZOHO_REFRESH_TOKEN = os.environ.get("ZOHO_REFRESH_TOKEN", "1000.62fe79ab595fec68eefa995012ca606a.47ad9fd6f1064c06b1e61a5340ea3a4d")
ZOHO_RECRUIT_API_URL = os.environ.get("ZOHO_RECRUIT_API_URL", "https://recruit.zoho.com/recruit/v2")
ZOHO_ACCESS_TOKEN = None


def get_zoho_access_token():
    """Get a new access token using refresh token"""
    global ZOHO_ACCESS_TOKEN
    
    url = "https://accounts.zoho.com/oauth/v2/token"
    params = {
        "refresh_token": ZOHO_REFRESH_TOKEN,
        "client_id": ZOHO_CLIENT_ID,
        "client_secret": ZOHO_CLIENT_SECRET,
        "grant_type": "refresh_token"
    }
    
    response = requests.post(url, params=params)
    response.raise_for_status()
    data = response.json()
    
    ZOHO_ACCESS_TOKEN = data.get("access_token")
    return ZOHO_ACCESS_TOKEN


def fetch_jobs_from_zoho():
    """Fetch all job openings from Zoho Recruit"""
    global ZOHO_ACCESS_TOKEN
    
    if not ZOHO_ACCESS_TOKEN:
        get_zoho_access_token()
    
    url = f"{ZOHO_RECRUIT_API_URL}/Job_Openings"
    headers = {
        "Authorization": f"Zoho-oauthtoken {ZOHO_ACCESS_TOKEN}"
    }
    
    response = requests.get(url, headers=headers)
    
    if response.status_code == 401:
        get_zoho_access_token()
        headers["Authorization"] = f"Zoho-oauthtoken {ZOHO_ACCESS_TOKEN}"
        response = requests.get(url, headers=headers)
    
    response.raise_for_status()
    data = response.json()
    
    jobs = data.get("data", [])
    
    formatted_jobs = []
    for job in jobs:
        formatted_jobs.append({
            "jid": job.get("id"),
            "title": job.get("Job_Opening_Name") or job.get("Posting_Title"),
            "department": job.get("Department"),
            "city": job.get("City"),
            "state": job.get("State"),
            "country": job.get("Country"),
            "experience": job.get("Work_Experience"),
            "skills": job.get("Required_Skills", ""),
            "job_type": job.get("Job_Type"),
            "industry": job.get("Industry"),
            "salary": job.get("Salary"),
            "description": job.get("Job_Description", "")
        })
    
    return formatted_jobs


def extract_pdf_text(pdf_bytes):
    """Extract text from PDF bytes"""
    pdf_file = BytesIO(pdf_bytes)
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


@app.route("/", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({"status": "ok", "message": "ATS Resume Analyzer API is running"})


@app.route("/jobs", methods=["GET"])
def get_jobs():
    """Endpoint to fetch all jobs from Zoho Recruit"""
    try:
        jobs = fetch_jobs_from_zoho()
        return jsonify({
            "success": True,
            "count": len(jobs),
            "jobs": jobs
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/analyze-resume", methods=["POST"])
def analyze_resume():
    """Analyze resume by uploading PDF file directly"""
    try:
        if 'resume' not in request.files:
            return jsonify({"error": "No resume file uploaded. Send PDF as 'resume' field."}), 400
        
        file = request.files['resume']
        
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"error": "Only PDF files are allowed"}), 400
        
        # Fetch jobs from Zoho Recruit
        jobs = fetch_jobs_from_zoho()
        
        if not jobs:
            return jsonify({"error": "No jobs found in Zoho Recruit"}), 400
        
        # Read PDF bytes
        pdf_bytes = file.read()
        
        # Extract text
        resume_text = extract_pdf_text(pdf_bytes)
        
        if not resume_text or len(resume_text.strip()) < 50:
            return jsonify({"error": "Could not extract text from PDF or PDF is too short"}), 400
        
        # Gemini Prompt
        prompt = f"""
You are an expert ATS (Applicant Tracking System) evaluation engine. Analyze the resume with precision and provide a detailed, consistent assessment.

=== SCORING RUBRICS ===

1. KEYWORD RELEVANCE (max 25 points):
   - 20-25 points: 80%+ keywords from job descriptions found; strong industry-specific terminology
   - 15-19 points: 60-79% keyword match; moderate industry terms
   - 10-14 points: 40-59% keyword match; basic terminology only
   - 5-9 points: 20-39% keyword match; few relevant terms
   - 0-4 points: <20% keyword match; missing critical keywords

2. SKILLS MATCH (max 25 points):
   - 20-25 points: 80%+ required skills present; strong technical AND soft skills
   - 15-19 points: 60-79% skills match; good technical OR soft skills
   - 10-14 points: 40-59% skills match; basic skill coverage
   - 5-9 points: 20-39% skills match; significant gaps
   - 0-4 points: <20% skills match; critical skills missing

3. EXPERIENCE (max 20 points):
   - 16-20 points: Meets/exceeds required experience; clear progression; highly relevant roles
   - 12-15 points: Meets most experience requirements; some relevant roles
   - 8-11 points: Partially meets requirements; mixed relevance
   - 4-7 points: Below requirements; limited relevant experience
   - 0-3 points: Significantly under-qualified; no relevant experience

4. FORMATTING (max 15 points):
   - 12-15 points: Clean, ATS-friendly; clear sections; standard fonts; no tables/images
   - 9-11 points: Mostly clean; minor formatting issues
   - 6-8 points: Some formatting problems; may cause parsing issues
   - 3-5 points: Poor formatting; likely parsing errors
   - 0-2 points: Severely problematic; unreadable by ATS

5. ACCURACY & COMPLETENESS (max 15 points):
   - 12-15 points: All sections complete (contact, education, work history with dates, skills)
   - 9-11 points: Most sections complete; 1 minor field missing
   - 6-8 points: Some sections incomplete; 2-3 fields missing
   - 3-5 points: Multiple sections incomplete; key information missing
   - 0-2 points: Severely incomplete; cannot evaluate properly
   
   IMPORTANT: If any field is missing (email, phone, education dates, job dates, etc.), 
   note it specifically and deduct points accordingly.

=== EVALUATION INSTRUCTIONS ===

1. Read the entire resume text carefully.
2. Apply each scoring rubric precisely - use the point ranges above.
3. Calculate total ATS score by summing all 5 category scores.
4. Write a 2-line summary: Line 1 = top 2 strengths, Line 2 = top 2 weaknesses.
5. Match resume against each job: calculate fit percentage based on skills overlap, experience match, and keyword alignment.

=== RESUME TEXT ===
{resume_text}

=== JOB LIST ===
{jobs}

=== OUTPUT FORMAT ===
Respond in valid JSON ONLY (no markdown, no extra text):

{{
  "ats_summary": "STRENGTHS: [strength1], [strength2]. WEAKNESSES: [weakness1], [weakness2].",
  "ats_score": <sum_of_all_category_scores>,
  "keyword_relevance_score": <0-25>,
  "skills_match_score": <0-25>,
  "experience_score": <0-20>,
  "formatting_score": <0-15>,
  "accuracy_score": <0-15>,
  "missing_fields": ["field1", "field2"],
  "recommended_jobs": [
    {{
      "jid": "exact_job_id_from_list",
      "title": "exact_job_title_from_list",
      "match_score": <50-100>,
      "matched_skills": ["skill1", "skill2", "skill3"],
      "missing_skills": ["skill1", "skill2"],
      "reason": "1-sentence specific reason for match"
    }}
  ]
}}

=== RULES ===
- Only include jobs with match_score >= 50
- Sort jobs by match_score descending (highest first)
- Return maximum 3 jobs
- Use exact jid and title from the job list
- Be specific in reasons - mention actual skills/experience
- If resume has missing fields, list them in "missing_fields" array
"""
        
        # Gemini call
        gem_resp = model.generate_content(prompt)
        ai_text = gem_resp.text
        
        # Clean the response
        ai_text = ai_text.strip()
        if ai_text.startswith("```json"):
            ai_text = ai_text[7:]
        if ai_text.startswith("```"):
            ai_text = ai_text[3:]
        if ai_text.endswith("```"):
            ai_text = ai_text[:-3]
        ai_text = ai_text.strip()
        
        # Parse JSON response
        try:
            result = json.loads(ai_text)
        except json.JSONDecodeError:
            return jsonify({
                "error": "AI returned invalid JSON",
                "raw": ai_text
            }), 500
        
        # Final response
        return jsonify({
            "ats_summary": result.get("ats_summary"),
            "ats_score": result.get("ats_score"),
            "score_breakdown": {
                "keyword_relevance": result.get("keyword_relevance_score"),
                "skills_match": result.get("skills_match_score"),
                "experience": result.get("experience_score"),
                "formatting": result.get("formatting_score"),
                "accuracy": result.get("accuracy_score")
            },
            "missing_fields": result.get("missing_fields", []),
            "recommended_jobs": result.get("recommended_jobs", [])[:3]
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port)
