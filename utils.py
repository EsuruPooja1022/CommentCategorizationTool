import re
import string
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """
    Clean and preprocess text:
    - Convert to lowercase
    - Remove punctuation
    - Tokenize
    - Remove stopwords
    - Lemmatize words
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    tokens = nltk.word_tokenize(text)
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Reply templates for each category
reply_templates = {
    "Praise": "Thank you for your kind words! 😊",
    "Support": "We appreciate your support! 💪",
    "Constructive Criticism": "Thanks for your feedback. We'll work to improve. 👍",
    "Hate/Threat": "We do not tolerate hate speech. Please follow community guidelines.",
    "Emotional": "We understand your feelings. Thank you for sharing.",
    "Spam": "This looks like spam and has been flagged.",
    "Question/Suggestion": "Thanks for your question/suggestion. We’ll review it."
}

def get_suggested_reply(category):
    """
    Return a suggested reply based on the category.
    If category not found, return default message.
    """
    return reply_templates.get(category, "Thank you for your comment!")

def plot_category_distribution(df):
    """
    Plot distribution of comment categories, ensuring all 7 categories are shown
    even if some have zero counts.
    """
    plt.figure(figsize=(10,5))
    categories = ["Praise", "Support", "Constructive Criticism", "Hate/Threat",
                  "Emotional", "Spam", "Question/Suggestion"]
    counts = df['category'].value_counts().reindex(categories, fill_value=0)
    sns.barplot(x=counts.index, y=counts.values, palette="Set2")
    plt.xticks(rotation=45)
    plt.ylabel("Count")
    plt.title("Comment Category Distribution")
    plt.tight_layout()
    plt.show()
    return plt
