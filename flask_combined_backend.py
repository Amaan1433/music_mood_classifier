#!/usr/bin/env python3
"""Flask backend with combined Genre + Mood classification pipeline.

Endpoints:
- GET /health - Health check
- GET /model-info - Get loaded model information
- POST /predict - Predict genre + mood from audio file upload
"""
from flask import Flask, request, jsonify
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from combined_classifier import CombinedClassifier

app = Flask(__name__)

# Load combined classifier
GENRE_MODEL_PATH = Path('models/best_audio_genre_model_prod.joblib')
MOOD_MODEL_PATH = Path('artifacts/best_model.pkl')

print('Initializing combined classifier...')
classifier = CombinedClassifier(GENRE_MODEL_PATH, MOOD_MODEL_PATH)
print('✓ Combined classifier ready!\n')


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'pipeline': 'Genre → Mood → Statement',
        'models_loaded': True
    })


@app.route('/model-info', methods=['GET'])
def get_model_info():
    """Get information about the loaded models."""
    return jsonify({
        'pipeline': 'Two-stage classification: Genre → Mood → Statement',
        'genre_model': type(classifier.genre_model).__name__,
        'mood_model': type(classifier.mood_model).__name__,
        'genre_classes': classifier.genre_encoder.classes_.tolist(),
        'mood_classes': classifier.mood_encoder.classes_.tolist(),
        'feature_count': {
            'genre': len(classifier.genre_features),
            'mood': len(classifier.mood_features)
        }
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Predict genre and mood from uploaded audio file.
    
    Expects: multipart/form-data with 'file' field containing audio file
    Returns: JSON with genre, mood predictions and descriptive statement
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400
    
    # Save temporarily
    temp_path = Path('/tmp') / file.filename
    file.save(temp_path)
    
    try:
        # Predict using combined classifier
        result = classifier.predict(str(temp_path))
        
        # Cleanup
        temp_path.unlink()
        
        return jsonify(result)
        
    except Exception as e:
        # Cleanup on error
        if temp_path.exists():
            temp_path.unlink()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print('='*80)
    print('Flask Combined Classifier Server')
    print('='*80)
    print('\nPipeline: Audio → Genre Classification → Mood Classification → Statement')
    print('\nEndpoints:')
    print('  GET  /health - Health check')
    print('  GET  /model-info - Model information')
    print('  POST /predict - Predict genre + mood from audio file')
    print('\nExample usage:')
    print('  curl -X POST -F "file=@audio.wav" http://localhost:5000/predict')
    print('\n' + '='*80 + '\n')
    app.run(host='0.0.0.0', port=5000, debug=True)
