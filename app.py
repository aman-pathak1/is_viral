from flask import Flask, render_template, request
import joblib
import pandas as pd

# Load trained model (pipeline)
model_path = 'is_viral_model.pkl'
with open(model_path, 'rb') as file:
    model = joblib.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # -------- Numerical Inputs --------
    views = int(request.form['views'])
    likes = int(request.form['likes'])
    comments = int(request.form['comments'])
    shares = int(request.form['shares'])
    engagement_rate = float(request.form['engagement_rate'])
    sentiment_score = float(request.form['sentiment_score'])

    # -------- Categorical / Text Inputs --------
    platform = request.form['platform']
    content_type = request.form['content_type']
    topic = request.form['topic']
    language = request.form['language']
    region = request.form['region']
    post_datetime = request.form['post_datetime']
    hashtags = request.form['hashtags']

    # -------- Create DataFrame (important!) --------
    columns = ['platform', 'content_type', 'topic', 'language', 'region',
               'post_datetime', 'hashtags', 'views', 'likes', 'comments',
               'shares', 'engagement_rate', 'sentiment_score']

    input_df = pd.DataFrame([[platform, content_type, topic, language, region,
                              post_datetime, hashtags, views, likes, comments,
                              shares, engagement_rate, sentiment_score]],
                            columns=columns)

    # -------- Prediction --------
    prediction = model.predict(input_df)[0]

    result = "🔥 Viral Post" if prediction == 1 else "❌ Not Viral"

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
