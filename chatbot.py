import tkinter as tk
from tkinter import scrolledtext
import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# --------------------------------
# STEP 1: NLP PREPROCESSING
# --------------------------------

stemmer = PorterStemmer()

stop_words = set(ENGLISH_STOP_WORDS)

# Recognize common short forms
aliases = {
    "clg": "college",
    "coll": "college",
    "hostels": "hostel",
    "placements": "placement",
    "courses": "course"
}

def preprocess(text):

    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())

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

    # Check whether the question has meaningful words
    if user_vector.nnz == 0:
        return (
            "Sorry, I couldn't find an answer to your question. "
            "Please try asking something related to our FAQs."
        )

    similarity = cosine_similarity(
        user_vector, faq_vectors
    )

    best_match = similarity.argmax()
    score = similarity[0][best_match]

    # Reject unrelated questions
    if score < 0.35:
        return (
            "Sorry, I couldn't find an answer to your question. "
            "Please try asking something related to our FAQs."
        )

    return faqs[best_match]["answer"]


# --------------------------------
# STEP 5: SEND MESSAGE
# --------------------------------

def send_message(event=None):

    user_question = entry.get().strip()

    if not user_question:
        return

    chat_area.config(state=tk.NORMAL)

    chat_area.insert(
        tk.END,
        "You: " + user_question + "\n",
        "user"
    )

    answer = get_answer(user_question)

    chat_area.insert(
        tk.END,
        "Bot: " + answer + "\n\n",
        "bot"
    )

    chat_area.config(state=tk.DISABLED)

    chat_area.see(tk.END)

    entry.delete(0, tk.END)


# --------------------------------
# STEP 6: CLEAR CHAT
# --------------------------------

def clear_chat():

    chat_area.config(state=tk.NORMAL)

    chat_area.delete("1.0", tk.END)

    chat_area.insert(
        tk.END,
        "Bot: Hello! Welcome to the FAQ Chatbot.\n"
        "Ask me anything related to the FAQs.\n\n",
        "bot"
    )

    chat_area.config(state=tk.DISABLED)


# --------------------------------
# STEP 7: CREATE GUI
# --------------------------------

root = tk.Tk()

root.title("FAQ Chatbot")

root.geometry("650x550")

root.configure(bg="#EAF0F6")

root.resizable(False, False)


# Heading

title = tk.Label(
    root,
    text="FAQ CHATBOT",
    font=("Arial", 22, "bold"),
    bg="#1E3A5F",
    fg="white",
    pady=15
)

title.pack(fill=tk.X)


subtitle = tk.Label(
    root,
    text="Ask your questions and get instant answers",
    font=("Arial", 11),
    bg="#EAF0F6",
    fg="#34495E"
)

subtitle.pack(pady=8)


# Chat area

chat_area = scrolledtext.ScrolledText(
    root,
    width=65,
    height=20,
    font=("Arial", 11),
    wrap=tk.WORD,
    bg="white",
    fg="#222222"
)

chat_area.pack(padx=15, pady=10)


chat_area.tag_config(
    "user",
    foreground="#1565C0",
    font=("Arial", 11, "bold")
)

chat_area.tag_config(
    "bot",
    foreground="#16803C",
    font=("Arial", 11)
)


# Welcome message

chat_area.insert(
    tk.END,
    "Bot: Hello! Welcome to the FAQ Chatbot.\n"
    "Ask me anything related to the FAQs.\n\n",
    "bot"
)

chat_area.config(state=tk.DISABLED)


# Input section

input_frame = tk.Frame(
    root,
    bg="#EAF0F6"
)

input_frame.pack(pady=10)


entry = tk.Entry(
    input_frame,
    width=42,
    font=("Arial", 12),
    bd=2
)

entry.pack(side=tk.LEFT, padx=5, ipady=6)


send_button = tk.Button(
    input_frame,
    text="Send",
    font=("Arial", 11, "bold"),
    bg="#1E88E5",
    fg="white",
    width=10,
    command=send_message
)

send_button.pack(side=tk.LEFT, padx=5)


# Clear button

clear_button = tk.Button(
    root,
    text="Clear Chat",
    font=("Arial", 10),
    bg="#F0AD4E",
    fg="white",
    command=clear_chat
)

clear_button.pack(pady=3)


# Exit button

exit_button = tk.Button(
    root,
    text="Exit",
    font=("Arial", 10),
    bg="#D9534F",
    fg="white",
    width=10,
    command=root.destroy
)

exit_button.pack(pady=5)


# Enter key support

entry.bind("<Return>", send_message)


# Run chatbot

root.mainloop()