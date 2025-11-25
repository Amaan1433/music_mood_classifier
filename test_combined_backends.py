#!/usr/bin/env python3
"""Test script for combined Genre + Mood classification backends."""
import requests
import sys
from pathlib import Path


def test_combined_flask(port=5000):
    """Test Flask combined backend."""
    base_url = f'http://localhost:{port}'
    print(f'\n{"="*80}')
    print('TESTING FLASK COMBINED BACKEND (Genre → Mood → Statement)')
    print(f'{"="*80}\n')
    
    try:
        # Health check
        print('1. Health Check:')
        resp = requests.get(f'{base_url}/health', timeout=5)
        print(f'   Status: {resp.status_code}')
        health = resp.json()
        print(f'   Pipeline: {health["pipeline"]}')
        print(f'   Models loaded: {health["models_loaded"]}')
        
        # Model info
        print('\n2. Model Info:')
        resp = requests.get(f'{base_url}/model-info', timeout=5)
        print(f'   Status: {resp.status_code}')
        info = resp.json()
        print(f'   Pipeline: {info["pipeline"]}')
        print(f'   Genre Model: {info["genre_model"]}')
        print(f'   Mood Model: {info["mood_model"]}')
        print(f'   Genre Classes: {", ".join(info["genre_classes"])}')
        print(f'   Mood Classes: {", ".join(info["mood_classes"])}')
        
        # Prediction
        print('\n3. Combined Prediction:')
        audio_file = 'Data/genres_original/blues/blues.00000.wav'
        if Path(audio_file).exists():
            with open(audio_file, 'rb') as f:
                files = {'file': (audio_file, f, 'audio/wav')}
                resp = requests.post(f'{base_url}/predict', files=files, timeout=30)
            print(f'   Status: {resp.status_code}')
            result = resp.json()
            
            print(f'\n   📁 File: {result["file"]}')
            print(f'\n   🎵 GENRE:')
            print(f'      Prediction: {result["genre"]["prediction"]}')
            print(f'      Confidence: {result["genre"]["confidence"]:.1%}')
            print(f'      Top 3: {", ".join([f"{g} ({p:.1%})" for g, p in result["genre"]["top_3"]])}')
            
            print(f'\n   😊 MOOD:')
            print(f'      Prediction: {result["mood"]["prediction"]}')
            print(f'      Confidence: {result["mood"]["confidence"]:.1%}')
            print(f'      Top 3: {", ".join([f"{m} ({p:.1%})" for m, p in result["mood"]["top_3"]])}')
            
            print(f'\n   💬 STATEMENT:')
            print(f'      "{result["statement"]}"')
        else:
            print(f'   Audio file not found: {audio_file}')
        
        print('\n✅ Flask combined backend is working correctly!')
        return True
        
    except requests.exceptions.ConnectionError:
        print(f'❌ Cannot connect to Flask backend at {base_url}')
        print('   Make sure Flask is running with: python flask_combined_backend.py')
        return False
    except Exception as e:
        print(f'❌ Error: {e}')
        return False


def test_combined_fastapi(port=8000):
    """Test FastAPI combined backend."""
    base_url = f'http://localhost:{port}'
    print(f'\n{"="*80}')
    print('TESTING FASTAPI COMBINED BACKEND (Genre → Mood → Statement)')
    print(f'{"="*80}\n')
    
    try:
        # Root endpoint
        print('1. Root:')
        resp = requests.get(f'{base_url}/', timeout=5)
        print(f'   Status: {resp.status_code}')
        root = resp.json()
        print(f'   Message: {root["message"]}')
        print(f'   Pipeline: {root["pipeline"]}')
        
        # Health check
        print('\n2. Health Check:')
        resp = requests.get(f'{base_url}/health', timeout=5)
        print(f'   Status: {resp.status_code}')
        health = resp.json()
        print(f'   Pipeline: {health["pipeline"]}')
        print(f'   Models loaded: {health["models_loaded"]}')
        
        # Model info
        print('\n3. Model Info:')
        resp = requests.get(f'{base_url}/model-info', timeout=5)
        print(f'   Status: {resp.status_code}')
        info = resp.json()
        print(f'   Pipeline: {info["pipeline"]}')
        print(f'   Genre Model: {info["genre_model"]}')
        print(f'   Mood Model: {info["mood_model"]}')
        
        # Prediction
        print('\n4. Combined Prediction:')
        audio_file = 'Data/genres_original/jazz/jazz.00000.wav'
        if Path(audio_file).exists():
            with open(audio_file, 'rb') as f:
                files = {'file': (audio_file, f, 'audio/wav')}
                resp = requests.post(f'{base_url}/predict', files=files, timeout=30)
            print(f'   Status: {resp.status_code}')
            result = resp.json()
            
            print(f'\n   📁 File: {result["file"]}')
            print(f'\n   🎵 GENRE:')
            print(f'      Prediction: {result["genre"]["prediction"]}')
            print(f'      Confidence: {result["genre"]["confidence"]:.1%}')
            print(f'      Top 3: {", ".join([f"{g} ({p:.1%})" for g, p in result["genre"]["top_3"]])}')
            
            print(f'\n   😊 MOOD:')
            print(f'      Prediction: {result["mood"]["prediction"]}')
            print(f'      Confidence: {result["mood"]["confidence"]:.1%}')
            print(f'      Top 3: {", ".join([f"{m} ({p:.1%})" for m, p in result["mood"]["top_3"]])}')
            
            print(f'\n   💬 STATEMENT:')
            print(f'      "{result["statement"]}"')
        else:
            print(f'   Audio file not found: {audio_file}')
        
        print(f'\n✅ FastAPI combined backend is working correctly!')
        print(f'📚 API docs available at: {base_url}/docs')
        return True
        
    except requests.exceptions.ConnectionError:
        print(f'❌ Cannot connect to FastAPI backend at {base_url}')
        print('   Make sure FastAPI is running with: python fastapi_combined_backend.py')
        return False
    except Exception as e:
        print(f'❌ Error: {e}')
        return False


if __name__ == '__main__':
    if len(sys.argv) > 1:
        if sys.argv[1] == 'flask':
            test_combined_flask()
        elif sys.argv[1] == 'fastapi':
            test_combined_fastapi()
        else:
            print('Usage: python test_combined_backends.py [flask|fastapi]')
    else:
        # Test both
        flask_ok = test_combined_flask()
        fastapi_ok = test_combined_fastapi()
        
        print(f'\n{"="*80}')
        print('SUMMARY')
        print(f'{"="*80}')
        print(f'Flask Combined:   {"✅ OK" if flask_ok else "❌ Not running"}')
        print(f'FastAPI Combined: {"✅ OK" if fastapi_ok else "❌ Not running"}')
        print(f'{"="*80}\n')
