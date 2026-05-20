import requests
import streamlit as st


st.set_page_config(
    page_title="Resume Chatbot",
    layout="centered",
)

st.title("🤖 Resume Chatbot")


if "messages" not in st.session_state:
    st.session_state.messages = []


# show old messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# enter-to-send input
prompt = st.chat_input(
    "Ask about resume..."
)


if prompt:

    # user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # backend request
    response = requests.post(
        "http://127.0.0.1:8000/chat",
        json={
            "question": prompt,
        },
    )

    answer = response.json()["answer"]

    # bot message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )

    with st.chat_message("assistant"):
        st.markdown(answer)