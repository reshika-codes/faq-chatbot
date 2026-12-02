import re
import streamlit as st
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------
# STEP 1: NLP PREPROCESSING
# --------------------------------

stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)

aliases = {
    "clg": "college",
    "coll": "college",
    "hostels": "hostel",
    "placements": "placement",
    "courses": "course"
}

def preprocess(text):
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    processed_words = []

    for word in words:
        word = aliases.get(word, word)
        if word not in stop_words:
            processed_words.append(stemmer.stem(word))

    return " ".join(processed_words)


# --------------------------------
# STEP 2: FAQ DATASET
# --------------------------------

faqs = [
    {
        "question": "What courses are available?",
        "answer": "Our college offers CSE, AIDS, ECE, EEE and other courses."
    },
    {
        "question": "What is the college timing?",
        "answer": "College timings are from 8:30 AM to 3:30 PM."
    },
    {
        "question": "What is the admission process?",
        "answer": "Students can apply through the official admission process."
    },
    {
        "question": "Is hostel facility available?",
        "answer": "Please check the official college website for hostel details."
    },
    {
        "question": "What is the fee structure?",
        "answer": "The fee structure depends on the selected course."
    },
    {
        "question": "Are placement opportunities available?",
        "answer": "Yes, placement opportunities are provided to students."
    },
    {
        "question": "What is the placement percentage?",
        "answer": "Please refer to the official placement report for the latest percentage."
    },
    {
        "question": "Is this a co-ed college?",
        "answer": "Please check the official college website for confirmation."
    },
    {
        "question": "Where is the college located?",
        "answer": "Please check the official college website for the address."
    },
    {
        "question": "Is transportation available?",
        "answer": "Please contact the college office for transportation details."
    },
    {
        "question": "How can I contact the college?",
        "answer": "You can find the contact details on the official college website."
    },
    {
        "question": "Are scholarships available?",
        "answer": "Please contact the college office for scholarship information."
    }
]


# --------------------------------
# STEP 3: TF-IDF VECTORIZATION
# --------------------------------

questions = [faq["question"] for faq in faqs]

vectorizer = TfidfVectorizer(
    preprocessor=preprocess,
    tokenizer=str.split,
    token_pattern=None,
    lowercase=False
)

faq_vectors = vectorizer.fit_transform(questions)


# --------------------------------
# STEP 4: MATCH USER QUESTION
# --------------------------------

def get_answer(user_question):
    user_vector = vectorizer.transform([user_question])

    if user_vector.nnz == 0:
        return (
            "Sorry, I couldn't find an answer to your question. "
            "Please try asking something related to our FAQs."
        )

    similarity = cosine_similarity(user_vector, faq_vectors)
    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score < 0.35:
        return (
            "Sorry, I couldn't find an answer to your question. "
            "Please try asking something related to our FAQs."
        )

    return faqs[best_match]["answer"]


# --------------------------------
# STEP 5: STREAMLIT WEB CHAT UI
# --------------------------------

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="💬",
    layout="centered"
)

st.title("💬 FAQ CHATBOT")
st.caption("Ask your questions and get instant answers.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to the FAQ Chatbot. "
                "Ask me anything related to the FAQs."
            )
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Type your question here...")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )

    answer = get_answer(user_question)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    st.rerun()

if st.button("Clear Chat"):
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to the FAQ Chatbot. "
                "Ask me anything related to the FAQs."
            )
        }
    ]
    st.rerun()

with st.expander("View available FAQ topics"):
    for faq in faqs:
        st.write("• " + faq["question"])
