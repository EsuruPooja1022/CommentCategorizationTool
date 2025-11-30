import streamlit as st
from model import load_model, predict_category
from utils import preprocess_text, get_suggested_reply, plot_category_distribution
import pandas as pd

st.set_page_config(page_title="Comment Categorization & Reply Assistant", layout="wide")
st.title("💬 Comment Categorization & Reply Assistant Tool")

# Load model
model, vectorizer = load_model()

# Initialize session state to store user-entered comments
if 'user_comments' not in st.session_state:
    st.session_state['user_comments'] = []

# User input
comment = st.text_area("Enter a comment:", "")

if st.button("Predict"):
    if comment.strip() == "":
        st.warning("Please enter a comment.")
    else:
        # Preprocess comment
        cleaned_comment = preprocess_text(comment)
        
        # Predict category
        category = predict_category(cleaned_comment, model, vectorizer)
        st.success(f"Predicted Category: **{category}**")
        
        # Suggested reply
        st.info(f"Suggested Reply: {get_suggested_reply(category)}")
        
        # Save comment and category to session state
        st.session_state['user_comments'].append({'comment': comment, 'category': category})

# Show dynamic category distribution chart
if st.checkbox("Show category distribution chart"):
    if st.session_state['user_comments']:
        df_user = pd.DataFrame(st.session_state['user_comments'])
        st.pyplot(plot_category_distribution(df_user))
    else:
        st.info("No comments yet to display chart.")
