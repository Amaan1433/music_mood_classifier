#!/usr/bin/env python3
"""FastAPI backend with combined Genre + Mood classification pipeline.

Endpoints:
- GET / - Root endpoint
- GET /health - Health check
- GET /model-info - Get loaded model information
- POST /predict - Predict genre + mood from audio file upload
- GET /docs - Auto-generated API documentation (Swagger UI)
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from pathlib import Path
from pydantic import BaseModel
from typing import Dict, List, Tuple
import sys
sys.path.insert(0, str(Path(__file__).parent))
from combined_classifier import CombinedClassifier

app = FastAPI(
    title="Music Genre + Mood Classification API",
    description="Two-stage classification: Genre → Mood → Descriptive Statement",
    version="2.0.0"
)

# Load combined classifier
GENRE_MODEL_PATH = Path('models/best_audio_genre_model_prod.joblib')
MOOD_MODEL_PATH = Path('artifacts/best_model.pkl')

print('Initializing combined classifier...')
classifier = CombinedClassifier(GENRE_MODEL_PATH, MOOD_MODEL_PATH)
print('✓ Combined classifier ready!\n')


# Response models
class HealthResponse(BaseModel):
    status: str
    pipeline: str
    models_loaded: bool


class ModelInfoResponse(BaseModel):
    pipeline: str
    genre_model: str
    mood_model: str
    genre_classes: List[str]
    mood_classes: List[str]
    feature_count: Dict[str, int]


class ClassificationResult(BaseModel):
    prediction: str
    confidence: float
    top_3: List[Tuple[str, float]]
    all_probabilities: Dict[str, float]


class PredictionResponse(BaseModel):
    genre: ClassificationResult
    mood: ClassificationResult
    statement: str
    file: str


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Music Genre + Mood Classification API",
        "version": "2.0.0",
        "pipeline": "Audio → Genre → Mood → Statement",
        "docs": "/docs",
        "endpoints": {
            "health": "/health",
            "model_info": "/model-info",
            "predict": "/predict"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Health check endpoint."""
    return {
        'status': 'healthy',
        'pipeline': 'Genre → Mood → Statement',
        'models_loaded': True
    }


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
async def get_model_info():
    """Get information about the loaded models."""
    return {
        'pipeline': 'Two-stage classification: Genre → Mood → Statement',
        'genre_model': type(classifier.genre_model).__name__,
        'mood_model': type(classifier.mood_model).__name__,
        'genre_classes': classifier.genre_encoder.classes_.tolist(),
        'mood_classes': classifier.mood_encoder.classes_.tolist(),
        'feature_count': {
            'genre': len(classifier.genre_features),
            'mood': len(classifier.mood_features)
        }
    }


@app.post("/predict", tags=["Prediction"])
async def predict(file: UploadFile = File(...)):
    """Predict genre and mood from uploaded audio file.
    
    Args:
        file: Audio file (WAV, MP3, etc.)
        
    Returns:
        Genre prediction, mood prediction, and descriptive statement
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    # Save temporarily
    temp_path = Path('/tmp') / file.filename
    
    try:
        # Save uploaded file
        with open(temp_path, 'wb') as f:
            content = await file.read()
            f.write(content)
        
        # Predict using combined classifier
        result = classifier.predict(str(temp_path))
        
        # Cleanup
        temp_path.unlink()
        
        return result
        
    except Exception as e:
        # Cleanup on error
        if temp_path.exists():
            temp_path.unlink()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    import uvicorn
    print('='*80)
    print('FastAPI Combined Classifier Server')
    print('='*80)
    print('\nPipeline: Audio → Genre Classification → Mood Classification → Statement')
    print('\nEndpoints:')
    print('  GET  / - Root endpoint')
    print('  GET  /health - Health check')
    print('  GET  /model-info - Model information')
    print('  POST /predict - Predict genre + mood from audio file')
    print('  GET  /docs - Interactive API documentation (Swagger UI)')
    print('  GET  /redoc - Alternative API documentation (ReDoc)')
    print('\nExample usage:')
    print('  curl -X POST -F "file=@audio.wav" http://localhost:8000/predict')
    print('\n' + '='*80 + '\n')
    uvicorn.run(app, host='0.0.0.0', port=8000)
