import pandas as pd
import re
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
from scipy.sparse import hstack, csr_matrix
import pickle

# nltk.download('all')
dataset = pd.read_csv('../spam_and_ham_classification.csv')
labels = dataset['label'].values
emails = dataset['text'].values

#region text preprocessing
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

emails_train, emails_test, y_train, y_test = train_test_split(emails, labels, test_size=0.2, random_state=42)

X_train_clean = preprocess_text(emails_train)
tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=3000, min_df=3, max_df=0.8)
X_train_tfidf = tfidf.fit_transform(X_train_clean)

X_train_hand = get_handcrafted_matrix(emails_train)
scaler = MaxAbsScaler()
X_train_hand_scaled = scaler.fit_transform(X_train_hand)

train_features = hstack([X_train_tfidf, X_train_hand_scaled])

model = LogisticRegression(max_iter=1000, class_weight={'ham': 1, 'spam': 3})
model.fit(train_features, y_train)

pickle.dump(model, open('spam_model.pkl', 'wb'))
pickle.dump(tfidf, open('tfidf_vec.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))
print("Done")

