#!/usr/bin/env python3
"""Combined Genre + Mood Classification Pipeline.

This module provides a two-stage classification:
1. First classify the audio genre
2. Then classify the mood
3. Generate a descriptive statement

Usage:
    python combined_classifier.py --file audio.wav
    python combined_classifier.py --file audio.wav --json-out result.json
"""
import argparse
from pathlib import Path
import joblib
import numpy as np
from feature_extractor import extract_features
import json


class CombinedClassifier:
    """Two-stage classifier: Genre → Mood → Statement."""
    
    def __init__(self, genre_model_path, mood_model_path):
        """Load both models."""
        print('Loading models...')
        
        # Load genre model
        self.genre_data = joblib.load(genre_model_path)
        self.genre_model = self.genre_data['model']
        self.genre_scaler = self.genre_data['scaler']
        self.genre_encoder = self.genre_data['label_encoder']
        self.genre_features = self.genre_data['feature_names']
        print(f'✓ Genre model loaded: {type(self.genre_model).__name__}')
        
        # Load mood model
        self.mood_data = joblib.load(mood_model_path)
        self.mood_model = self.mood_data['model']
        self.mood_scaler = self.mood_data['scaler']
        self.mood_encoder = self.mood_data['label_encoder']
        self.mood_features = self.mood_data['feature_names']
        print(f'✓ Mood model loaded: {type(self.mood_model).__name__}')
        
        # Statement templates
        self.templates = {
            ('blues', 'sad'): "This is a melancholic Blues track that evokes feelings of sadness and introspection.",
            ('blues', 'romantic'): "A soulful Blues piece with romantic undertones and emotional depth.",
            ('blues', 'dramatic'): "An intense Blues track with dramatic emotional expression.",
            ('blues', 'happy'): "An upbeat Blues tune with a surprisingly cheerful vibe.",
            ('blues', 'aggressive'): "A powerful Blues track with aggressive energy and intensity.",
            
            ('classical', 'dramatic'): "A dramatic Classical composition with powerful orchestral movements.",
            ('classical', 'romantic'): "A beautiful Romantic Classical piece filled with emotional depth and elegance.",
            ('classical', 'sad'): "A somber Classical work that conveys deep melancholy and reflection.",
            ('classical', 'happy'): "An uplifting Classical composition with bright and joyful themes.",
            ('classical', 'aggressive'): "An intense Classical piece with bold and forceful dynamics.",
            
            ('country', 'happy'): "A cheerful Country song with upbeat rhythms and feel-good vibes.",
            ('country', 'romantic'): "A tender Country ballad expressing love and heartfelt emotions.",
            ('country', 'sad'): "A melancholic Country track telling a story of loss and longing.",
            ('country', 'dramatic'): "A dramatic Country song with emotional storytelling and intensity.",
            ('country', 'aggressive'): "A high-energy Country-rock track with aggressive guitar riffs.",
            
            ('disco', 'happy'): "An energetic Disco track guaranteed to get you dancing with its upbeat groove!",
            ('disco', 'romantic'): "A smooth Disco tune perfect for romantic moments on the dance floor.",
            ('disco', 'aggressive'): "A powerful Disco anthem with driving beats and intense energy.",
            ('disco', 'dramatic'): "A dramatic Disco track with theatrical flair and bold production.",
            ('disco', 'sad'): "A melancholic Disco piece that blends sadness with danceable rhythms.",
            
            ('hiphop', 'aggressive'): "An aggressive Hip-Hop track with hard-hitting beats and intense delivery.",
            ('hiphop', 'happy'): "An upbeat Hip-Hop song with positive vibes and catchy hooks.",
            ('hiphop', 'dramatic'): "A dramatic Hip-Hop track with powerful storytelling and emotional impact.",
            ('hiphop', 'sad'): "A reflective Hip-Hop piece expressing pain, struggle, and introspection.",
            ('hiphop', 'romantic'): "A smooth Hip-Hop love song with romantic lyrics and mellow beats.",
            
            ('jazz', 'romantic'): "A smooth Jazz piece perfect for intimate moments with sophisticated harmonies.",
            ('jazz', 'happy'): "An upbeat Jazz tune with playful improvisation and joyful energy.",
            ('jazz', 'dramatic'): "A dramatic Jazz composition with complex arrangements and emotional depth.",
            ('jazz', 'sad'): "A melancholic Jazz ballad that speaks to the soul with blue notes and longing.",
            ('jazz', 'aggressive'): "An intense Jazz track with aggressive rhythms and powerful solos.",
            
            ('metal', 'aggressive'): "A brutal Metal track with crushing riffs, thunderous drums, and raw aggression!",
            ('metal', 'dramatic'): "An epic Metal composition with dramatic orchestration and powerful dynamics.",
            ('metal', 'sad'): "A melancholic Metal ballad exploring themes of loss and despair.",
            ('metal', 'happy'): "An unexpectedly upbeat Metal track with energetic and positive vibes.",
            ('metal', 'romantic'): "A Metal power ballad with romantic themes and emotional guitar solos.",
            
            ('pop', 'happy'): "An infectious Pop song with catchy melodies and feel-good energy!",
            ('pop', 'romantic'): "A sweet Pop love song with heartfelt lyrics and beautiful production.",
            ('pop', 'sad'): "A melancholic Pop ballad about heartbreak and emotional vulnerability.",
            ('pop', 'dramatic'): "A dramatic Pop anthem with powerful vocals and theatrical production.",
            ('pop', 'aggressive'): "An edgy Pop track with aggressive beats and bold attitude.",
            
            ('reggae', 'happy'): "A laid-back Reggae tune with positive vibes and infectious rhythms.",
            ('reggae', 'romantic'): "A smooth Reggae love song with sweet melodies and warm harmonies.",
            ('reggae', 'sad'): "A melancholic Reggae track expressing sorrow with soulful vocals.",
            ('reggae', 'dramatic'): "A powerful Reggae song with dramatic themes and intense emotion.",
            ('reggae', 'aggressive'): "A hard-hitting Reggae track with aggressive energy and militant vibes.",
            
            ('rock', 'aggressive'): "A high-energy Rock track with aggressive guitar riffs and powerful drums!",
            ('rock', 'happy'): "An upbeat Rock anthem with energetic riffs and feel-good vibes.",
            ('rock', 'dramatic'): "A dramatic Rock ballad with emotional intensity and powerful crescendos.",
            ('rock', 'sad'): "A melancholic Rock song exploring themes of pain and introspection.",
            ('rock', 'romantic'): "A Rock power ballad with romantic themes and soaring guitar solos.",
        }
        
        # Generic fallback template
        self.generic_template = "This is a {genre} track with a {mood} emotional tone."
    
    def predict(self, audio_file):
        """Perform two-stage prediction."""
        print(f'\nAnalyzing: {audio_file}')
        
        # Extract features
        print('Extracting audio features...')
        features = extract_features(audio_file)
        
        # Stage 1: Genre Classification
        print('\n[Stage 1] Classifying genre...')
        genre_X = np.array([[features.get(f, 0.0) for f in self.genre_features]])
        genre_X_scaled = self.genre_scaler.transform(genre_X)
        genre_pred = self.genre_model.predict(genre_X_scaled)[0]
        genre_probs = self.genre_model.predict_proba(genre_X_scaled)[0]
        genre_label = self.genre_encoder.inverse_transform([genre_pred])[0]
        genre_confidence = float(genre_probs[genre_pred])
        
        # Get top 3 genres
        top_genre_indices = np.argsort(genre_probs)[-3:][::-1]
        top_genres = [
            (self.genre_encoder.inverse_transform([i])[0], float(genre_probs[i]))
            for i in top_genre_indices
        ]
        
        print(f'   Genre: {genre_label} (confidence: {genre_confidence:.2%})')
        print(f'   Top 3: {", ".join([f"{g} ({p:.2%})" for g, p in top_genres])}')
        
        # Stage 2: Mood Classification
        print('\n[Stage 2] Classifying mood...')
        mood_X = np.array([[features.get(f, 0.0) for f in self.mood_features]])
        mood_X_scaled = self.mood_scaler.transform(mood_X)
        mood_pred = self.mood_model.predict(mood_X_scaled)[0]
        mood_probs = self.mood_model.predict_proba(mood_X_scaled)[0]
        mood_label = self.mood_encoder.inverse_transform([mood_pred])[0]
        mood_confidence = float(mood_probs[mood_pred])
        
        # Get top 3 moods
        top_mood_indices = np.argsort(mood_probs)[-3:][::-1]
        top_moods = [
            (self.mood_encoder.inverse_transform([i])[0], float(mood_probs[i]))
            for i in top_mood_indices
        ]
        
        print(f'   Mood: {mood_label} (confidence: {mood_confidence:.2%})')
        print(f'   Top 3: {", ".join([f"{m} ({p:.2%})" for m, p in top_moods])}')
        
        # Stage 3: Generate Statement
        statement = self.generate_statement(genre_label, mood_label)
        
        return {
            'genre': {
                'prediction': genre_label,
                'confidence': genre_confidence,
                'top_3': top_genres,
                'all_probabilities': {
                    self.genre_encoder.inverse_transform([i])[0]: float(genre_probs[i])
                    for i in range(len(genre_probs))
                }
            },
            'mood': {
                'prediction': mood_label,
                'confidence': mood_confidence,
                'top_3': top_moods,
                'all_probabilities': {
                    self.mood_encoder.inverse_transform([i])[0]: float(mood_probs[i])
                    for i in range(len(mood_probs))
                }
            },
            'statement': statement,
            'file': str(audio_file)
        }
    
    def generate_statement(self, genre, mood):
        """Generate descriptive statement based on genre and mood."""
        key = (genre.lower(), mood.lower())
        statement = self.templates.get(key, self.generic_template.format(genre=genre, mood=mood))
        return statement


def main():
    parser = argparse.ArgumentParser(
        description='Combined Genre + Mood Classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python combined_classifier.py --file audio.wav
  python combined_classifier.py --file audio.wav --json-out result.json
  python combined_classifier.py --file audio.wav --genre-model models/custom_genre.joblib
        """
    )
    parser.add_argument('--file', required=True, help='Audio file to analyze')
    parser.add_argument('--genre-model', default='models/best_audio_genre_model_prod.joblib',
                       help='Path to genre model (default: models/best_audio_genre_model_prod.joblib)')
    parser.add_argument('--mood-model', default='artifacts/best_model.pkl',
                       help='Path to mood model (default: artifacts/best_model.pkl)')
    parser.add_argument('--json-out', help='Save result to JSON file')
    
    args = parser.parse_args()
    
    # Check files exist
    audio_file = Path(args.file)
    if not audio_file.exists():
        print(f'Error: Audio file not found: {audio_file}')
        return 1
    
    genre_model = Path(args.genre_model)
    if not genre_model.exists():
        print(f'Error: Genre model not found: {genre_model}')
        return 1
    
    mood_model = Path(args.mood_model)
    if not mood_model.exists():
        print(f'Error: Mood model not found: {mood_model}')
        return 1
    
    # Create classifier
    classifier = CombinedClassifier(genre_model, mood_model)
    
    # Predict
    result = classifier.predict(audio_file)
    
    # Print final statement
    print('\n' + '='*80)
    print('FINAL RESULT')
    print('='*80)
    print(f'\n📁 File: {result["file"]}')
    print(f'\n🎵 Genre: {result["genre"]["prediction"]} ({result["genre"]["confidence"]:.1%} confidence)')
    print(f'😊 Mood: {result["mood"]["prediction"]} ({result["mood"]["confidence"]:.1%} confidence)')
    print(f'\n💬 Description:')
    print(f'   "{result["statement"]}"')
    print('\n' + '='*80 + '\n')
    
    # Save JSON if requested
    if args.json_out:
        output_path = Path(args.json_out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'✓ Results saved to: {output_path}\n')
    
    return 0


if __name__ == '__main__':
    exit(main())
