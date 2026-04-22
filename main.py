from fastapi import FastAPI
from pydantic import BaseModel
import nltk
import math
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# 1. Initialize the App and AI
app = FastAPI(title="AI Screenplay API")
llm = OllamaLLM(model="phi3")

# Ensure NLTK data is ready
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# 2. Define what data the frontend will send us
class StoryRequest(BaseModel):
    text: str

# 3. Create the API Endpoint
@app.post("/process-story")
async def process_story(request: StoryRequest):
    raw_story = request.text
    
    # --- MODULE 1: PACING & STRUCTURE (Instant) ---
    words = [w for w in nltk.word_tokenize(raw_story) if w.isalnum()]
    sentences = nltk.sent_tokenize(raw_story)
    
    word_count = len(words)
    sentence_count = len(sentences)
    avg_wps = word_count / sentence_count if sentence_count > 0 else 0
    
    if avg_wps < 10:
        pacing = "Fast (Action/Punchy)"
    elif avg_wps <= 15:
        pacing = "Medium (Balanced)"
    else:
        pacing = "Slow (Descriptive)"
        
    act_1 = math.ceil(word_count * 0.25)
    act_2 = math.ceil(word_count * 0.50)
    act_3 = word_count - (act_1 + act_2)

    genre_template = """
    Determine the primary genre of this story. Choose ONLY ONE from: Thriller, Romance, Comedy, Drama, Sci-Fi, Horror.
    Output nothing but the genre name.
    Story: {story}
    Genre:
    """
    genre_prompt = PromptTemplate(template=genre_template, input_variables=["story"])
    genre_chain = genre_prompt | llm
    genre_result = genre_chain.invoke({"story": raw_story}).strip()

    script_template = """
    Convert the following story into strict Fountain screenplay format.
    Output ONLY the Fountain formatted text.
    Scene headings MUST start with INT. or EXT.
    Character names speaking must be in ALL CAPS.
    
    Story:
    {story}
    
    Fountain Output:
    """
    script_prompt = PromptTemplate(template=script_template, input_variables=["story"])
    script_chain = script_prompt | llm
    fountain_script = script_chain.invoke({"story": raw_story}).strip()

    return {
        "status": "success",
        "analysis": {
            "genre": genre_result,
            "pacing": pacing,
            "words": word_count,
            "acts": {"act1": act_1, "act2": act_2, "act3": act_3}
        },
        "screenplay": fountain_script
    }