"""app.py
Flask web application for sentiment analysis
"""

from flask import Flask, render_template, request, jsonify
from sentiment_analyzer import SentimentAnalyzer
import os

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Initialize sentiment analyzer
analyzer = SentimentAnalyzer()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze sentiment of submitted text"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        method = data.get('method', 'combined')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Perform analysis
        if method == 'vader':
            result = analyzer.analyze_vader(text)
        elif method == 'textblob':
            result = analyzer.analyze_textblob(text)
        else:
            result = analyzer.analyze_combined(text)
        
        return jsonify({
            'success': True,
            'result': result,
            'text_length': len(text),
            'word_count': len(text.split())
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/batch-analyze', methods=['POST'])
def batch_analyze():
    """Analyze multiple texts"""
    try:
        data = request.get_json()
        texts = data.get('texts', [])
        method = data.get('method', 'combined')
        
        if not texts:
            return jsonify({'error': 'No texts provided'}), 400
        
        results = analyzer.analyze_batch(texts, method)
        stats = analyzer.get_statistics(results)
        
        return jsonify({
            'success': True,
            'results': results,
            'statistics': stats
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)