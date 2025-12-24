from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import re
import nltk
import numpy as np
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)
CORS(app)

model = pickle.load(open('spam_model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf_vec.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

def to_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN
    
def preprocess_text(emails):
    lemmatizer = WordNetLemmatizer()
    stopWords = set(stopwords.words('english'))
    datasets = []
    for email in emails:
        data = email.lower()
        data = re.sub(r'\s+', ' ', data) # remove extra spaces
        words = nltk.word_tokenize(data)
        words = [word for word in words if len(word) > 2]  #
        words = [word for word in words if word not in stopWords]
        pos_tags = nltk.pos_tag(words)
        words = [lemmatizer.lemmatize(word, to_wordnet_pos(tag)) for word, tag in pos_tags]
        senten = ' '.join(words)
        datasets.append(senten) 
    return datasets
#endregion

#region hand-crafted features
def extract_features(email):    
    features = []
    features.append(len(re.findall(r'http[s]?://\S+', email))) # number of links
    features.append(len(re.findall(r"http[s]?://\d+\.\d+\.\d+\.\d+", email))) # number of IP addresses
    features.append(len(re.findall(r'\$\d+', email))) # number of monetary amounts
    suspicious_pattern = r'urgent|immediate|verify|confirm|limited|winner|won|claim|reward|reward|refund|update|reset|download|free|lottery|offer|money|cash'
    count = len(re.findall(suspicious_pattern, email.lower()))
    features.append(count * 5)
    features.append(len(email)) # email length
    features.append(len(re.findall(r'[A-Z]{2,}', email))) # number of uppercase words
    features.append(len(re.findall(r'[!+]', email))) # number of ! 
    features.append(len(re.findall(r'\d+', email))) # count of numbers
    features.append(len(re.findall(r'[^\w\s@.]', email))) # count of special characters

    return features 
#endregion

#region feature matrix construction
def get_feature_matrix(emails, X):  
    featureMatrix = []
    for i, email in enumerate(emails):
        features = extract_features(email)
        features.extend(X[i].tolist())
        featureMatrix.append(features)
    # print("Feature matrix shape:", len(featureMatrix), "x", len(featureMatrix[0]))
    return featureMatrix

def get_handcrafted_matrix(emails):
    features = [extract_features(email) for email in emails]
    return csr_matrix(np.array(features))
#endregion

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    email_text = data.get('email', '')
    
    if not email_text:
        return jsonify({'error': 'No email text provided'}), 400

    email_list = [email_text]
    clean = preprocess_text(email_list)
    vec = tfidf.transform(clean)
    hand = get_handcrafted_matrix(email_list)
    
    hand_scaled = scaler.transform(hand)
    
    features = hstack([vec, hand_scaled])
    prediction = model.predict(features)[0]
    
    return jsonify({
        'prediction': str(prediction)
    })

if __name__ == '__main__':
    app.run(port=5000) # JS will call http://localhost:5000/predict