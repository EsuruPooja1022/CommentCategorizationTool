# Comment Categorization & Reply Assistant Tool

## Project Overview
Analyze and categorize user comments into categories such as Praise, Support, Constructive Criticism, Hate/Threat, Emotional, Spam, and Question/Suggestion. The tool also suggests reply templates for each category using a Streamlit app. This helps brands or content creators respond efficiently and empathetically to user feedback.

---

## Features
- Categorizes user comments into 7+ categories:
  - Praise
  - Support
  - Constructive Criticism
  - Hate/Threat
  - Emotional
  - Spam
  - Question/Suggestion
- Suggests reply templates for each category
- Streamlit app for easy interaction
- Visualizes category distribution using charts

---

## Installation
1. Clone the repository:
git clone https://github.com/EsuruPooja1022/CommentCategorizationTool.git

2. Navigate to the project folder:
cd CommentCategorizationTool

3. Install required packages:
pip install -r requirements.txt

4. Download NLTK resources:
- import nltk
- nltk.download('stopwords')
- nltk.download('punkt')
- nltk.download('wordnet')

---

## Usage
Run the Streamlit app:
streamlit run app.py

## Example workflow:
- Enter a comment in the text area.
- Click Predict.
- The comment will be classified into a category.
- A suggested reply will appear below.
  
---

## Sample Output
Input Comment: "Great work! Loved the animation."
Category: Praise
Suggested Reply: "Thank you! We're glad you enjoyed it!"

<img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/8c430e60-cb50-4fe0-9b93-8213bcf21baa" />
<img width="1460" height="721" alt="image" src="https://github.com/user-attachments/assets/0c84172d-5758-4d38-92ee-f78eadbcadf2" />

---

## Project Structure
- app.py – Streamlit application
- model.py – Model training/loading
- utils.py – Helper functions
- dataset.csv – Sample dataset
- logreg_model.pkl – Pre-trained model
- tfidf_vectorizer.pkl – Pre-trained TF-IDF vectorizer
- requirements.txt – Python dependencies
- README.md – Project documentation

---

## Technologies Used
- Python
- Streamlit
- scikit-learn (Logistic Regression)
- NLTK (text preprocessing)
- Matplotlib / Seaborn (visualizations)

---
